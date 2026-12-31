"""Step 9: the one test on real metal. The protocol is fixed in README.md ("Real-metal test").

python real_test.py --simulated    rehearsal on normal CTs with simulated metal written into the voxels
python real_test.py --freeze       checksums of the 24 models and of the code -> real_test_frozen.json
python real_test.py --run          THE test: only once, only after both files in annotations/ are locked

Order of --run: images and labels, then all predictions, then all scores. After a crash the same command
goes on, but only if nothing was changed. Scores exist only at the end; then the run is closed for ever.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from drr import N_PIX, camera, load_ct, project, sacrum_view, shift_view, uncut_pixels
from evaluate import CONF, MATCH_IOU, match, predict, score
from label_objects import PATIENTS, TYPES, find_objects, load_hu, load_objects
from make_dataset import STYLES as STYLE_NAMES, cover_ct_ends
from mark_real import checksum, load_locked
from scene import MAX_SHIFT, make_label, render_scene, training_view
from screw import Screw, path_image, pelvic_screw

ANGLES = np.arange(-82.5, 90, 15)   # 12 views, middle of 12 equal parts of -90..90 degrees
SEED = 2026                         # random sideways offset of the views
STYLES = ("raw", "processed", "max", "average")
MODELS = [f"{s}_{m}_seed{k}" for s in STYLES for m in ("baseline", "contrast") for k in range(3)]
PRIMARY = ("processed", "contrast")
SEPARATE = ("0002", "0009")         # cut CT edges, black border
FALSE = ("on a marked screw", *TYPES, "no metal")
MIN_COVER = 0.3                     # part of the predicted head-tip line that must lie on an object
CODE = ("real_test.py", "label_objects.py", "mark_real.py", "evaluate.py", "scene.py", "screw.py", "drr.py", "suggest_screw.py",
        "make_dataset.py")
FROZEN = Path("real_test_frozen.json")
MEASURES = ("screws", "recall", "head error median [mm]", "head error 90% [mm]", "tip error median [mm]",
            "tip error 90% [mm]", "angle targets", "angle error median [deg]", "angle error 90% [deg]",
            "angle below 5 deg", "both points at one end", "head/tip swapped", "mAP50", "mAP50-95")


# Images and labels (no model)
def as_screw(s, kind="pelvic"):
    """Marked points -> screw. Diameters are the standard ones of screw.py; they only shape the box."""
    head, tip = np.array(s["head_mm"], float), np.array(s["tip_mm"], float)
    length = float(np.linalg.norm(tip - head))
    axis = tuple((tip - head) / length)
    if kind == "pelvic":
        return pelvic_screw(tuple(head), axis, length)
    return Screw(tuple(head), axis, length, 3.5, 4.5, head_d=7.0, head_len=3.0)


def prepare(patient, ct_path, mask_path, marked, entry, out):
    """Write the 12 x 4 images and return the 12 scenes with labels of one patient."""
    hu, spacing = load_hu(ct_path)
    index, number, objects = find_objects(hu, spacing, marked)
    if [o["voxels"] for o in objects] != [o["voxels"] for o in entry["objects"]]:
        raise RuntimeError(f"{patient}: the metal objects differ from the named ones")
    kind_of = np.array([0] + [1 + TYPES.index(o["type"]) for o in entry["objects"]])
    kind, shape = kind_of[number], hu.shape
    del hu
    mu, spacing = load_ct(ct_path)
    view = sacrum_view(mask_path, strict=False)
    screws, extra = [as_screw(s) for s in marked], [as_screw(s, "extra") for s in entry["extra_screws"]]
    middle, ends = (np.array(shape) - 1) / 2, []
    for k in (0, shape[2] - 1):             # as in make_dataset.py: body at both CT ends
        ij = np.argwhere(mu[::12, ::12, k].cpu().numpy() > 0.014) * 12
        ends.append(((np.c_[ij, np.full(len(ij), k)] - middle) * spacing, k > 0))
    views, images_of = [], []
    for a, angle in enumerate(map(float, ANGLES)):
        rng = np.random.default_rng([SEED, int(patient), a])
        shifted = (training_view(view, screws, angle, rng) if screws else
                   shift_view(view, view["isocentre"], angle, rng.uniform(-MAX_SHIFT, MAX_SHIFT)))
        visible = uncut_pixels(shifted, shape, spacing, angle)
        cover_ct_ends(ends, shifted, angle, visible)
        views.append((angle, shifted, visible))
        images_of.append(render_scene(mu, spacing, [], angle, shifted, visible)[0])
    del mu
    covers = np.zeros((len(ANGLES), 1 + len(TYPES), N_PIX, N_PIX), bool)     # where each type is seen
    for t in range(1, len(TYPES) + 1):
        if (kind == t).any():
            volume = torch.zeros(shape, device="cuda")
            volume[tuple(torch.from_numpy(index[kind == t].T).cuda())] = 1
            for a, (angle, shifted, visible) in enumerate(views):
                covers[a, t] = (project(volume, spacing, angle, **shifted)[1] > 0.3) & visible
            del volume
    scenes = []
    for a, (angle, shifted, visible) in enumerate(views):
        name, items = f"{patient}_{a:02d}", []
        source, _, _, _, rays = camera(angle, **shifted)
        for i, s in enumerate(screws + extra):
            path, is_target = path_image(s, source, rays, angle, shifted), i < len(screws)
            x = make_label(s, path, angle, shifted, visible)
            if is_target:
                covers[a, 0] |= x["mask"]
            if x["box"] is None:
                continue
            items.append({"kind": "pelvic" if is_target else "extra", "number": i + 1, "box": [int(v) for v in x["box"]],
                          "head": x["head"].tolist(), "head_visible": x["head_visible"], "tip": x["tip"].tolist(),
                          "tip_visible": x["tip_visible"], "use_angle": x["use_angle"],
                          "ignore": bool(x["ignore"] or not is_target)})
        for style, image in images_of[a].items():
            cv2.imwrite(str(out / "images" / f"{name}_{STYLE_NAMES[style]}.png"), image)
        scenes.append({"scene": name, "patient": patient, "angle_deg": angle, "black": float((~visible).mean()),
                       "screws": items, "rod_boxes": []})
    np.savez_compressed(out / "images" / f"{patient}_covers.npz", covers=covers)
    torch.cuda.empty_cache()
    return scenes


# False detections
def false_types(scene, covers, p):
    """Count false detections by what lies under the predicted head-tip line (largest part wins)."""
    count = dict.fromkeys(FALSE, 0)
    boxes = [np.add(s["box"], [0, 0, 1, 1]) for s in scene["screws"]]
    sure = p["score"] >= CONF
    m = match(p["box"][sure], [b for b, s in zip(boxes, scene["screws"]) if not s["ignore"]],
              [b for b, s in zip(boxes, scene["screws"]) if s["ignore"]], MATCH_IOU)
    for points in p["points"][sure][m == -1]:
        line = points[0] + np.linspace(0, 1, 50)[:, None] * (points[1] - points[0])
        col, row = np.clip(np.rint(line), 0, N_PIX - 1).astype(int).T
        share = covers[:, row, col].mean(1)
        count[FALSE[share.argmax()] if share.max() >= MIN_COVER else "no metal"] += 1
    return count


def groups(patients, with_screws):
    """Rows of the report: every patient, then the summaries. 0002 and 0009 are never mixed in."""
    rest = [p for p in patients if p not in SEPARATE]
    return {**{p: [p] for p in patients},
            "with screws, without 0002/0009": [p for p in rest if p in with_screws],
            "without screws": [p for p in rest if p not in with_screws]}


def report(scenes, covers, predictions, with_screws, out):
    """predictions[model][style] -> one CSV row per model, tested style and patient group."""
    patients, rows = sorted({s["patient"] for s in scenes}), []
    for name, by_style in predictions.items():
        trained, method, seed = name.split("_")
        for style, found in by_style.items():
            types = [false_types(s, c, p) for s, c, p in zip(scenes, covers, found)]
            for group, members in groups(patients, with_screws).items():
                use = [i for i, s in enumerate(scenes) if s["patient"] in members]
                if not use:
                    continue
                r = score([scenes[i] for i in use], [found[i] for i in use])["pelvic"]
                count = {t: sum(types[i][t] for i in use) for t in FALSE}
                assert sum(count.values()) == round(r["false per image"] * len(use))
                r["recall"] = r["recall"] if r["screws"] else np.nan          # nothing to find: not 0 %
                r["angle below 5 deg"] = r["angle below 5 deg"] if r["angle targets"] else np.nan
                rows.append({"trained on": trained, "method": method, "seed": seed[4:], "tested on": style, "group": group,
                             "images": len(use), **{k: r[k] for k in MEASURES},
                             "false detections": sum(count.values()), **{f"false: {t}": n for t, n in count.items()}})
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0])
        table.writeheader()
        table.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)
    lines = [f"PRIMARY MODEL {' + '.join(PRIMARY)}, mean of the seeds. Errors: median / worst 10 % (90th percentile). "
             "False detections: number per image.",
             f"{'tested on':10s}{'patients':>32s}{'images':>7s}{'screws':>7s}{'recall':>7s} | {'head mm':>12s}{'tip mm':>12s}"
             f"{'angle deg':>12s}{'<5 deg':>7s}{'one end':>8s}{'swapped':>8s} | " + "".join(f"{t:>19s}" for t in FALSE)]
    for style in STYLES:
        for group in groups(patients, with_screws):
            some = [r for r in rows if (r["trained on"], r["method"]) == PRIMARY and r["tested on"] == style and r["group"] == group]
            if not some:
                continue

            def g(key):
                v = np.array([r[key] for r in some], float)
                return np.nan if np.isnan(v).all() else np.nanmean(v)
            pair = lambda c, u: f"{g(f'{c} error median [{u}]'):5.1f} /{g(f'{c} error 90% [{u}]'):5.1f}"
            lines.append(f"{style:10s}{group:>32s}{some[0]['images']:7d}{some[0]['screws']:7d}{g('recall'):7.2f} | {pair('head', 'mm')}"
                         f"{pair('tip', 'mm')}{pair('angle', 'deg')}{g('angle below 5 deg'):7.2f}{g('both points at one end'):8.2f}"
                         f"{g('head/tip swapped'):8.2f} | " + "".join(f"{g(f'false: {t}') / some[0]['images']:19.2f}" for t in FALSE))
    (out / "primary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rows


# The run
def pipeline(patients, ct_path, mask_path, marked, objects, models, out, state):
    """Images and labels, then all predictions, then all scores. Finished parts are reused."""
    from ultralytics import YOLO
    finished, started = out / "finished.json", out / "started.json"
    if finished.exists():
        raise SystemExit("This test was already done. It is not repeated.")
    for folder in ("images", "scenes", "predictions"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    if not started.exists():
        started.write_text(json.dumps(state, indent=1), encoding="utf-8")
    elif json.loads(started.read_text(encoding="utf-8")) != state:
        raise SystemExit("Models, code or annotations were changed after the test was started. Stopped.")
    scenes, covers = [], []
    for p in patients:
        file = out / "scenes" / f"{p}.json"
        if not file.exists():
            new = prepare(p, ct_path(p), mask_path(p), [s for s in marked if s["patient"] == p], objects[p], out)
            file.write_text(json.dumps(new), encoding="utf-8")
        scenes += json.loads(file.read_text(encoding="utf-8"))
        covers += list(np.load(out / "images" / f"{p}_covers.npz")["covers"])
    print("images and labels ready:", len(scenes), "views", flush=True)
    predictions = {}
    for name in models:
        file = out / "predictions" / f"{name}.npz"
        if not file.exists():
            model, data = YOLO(f"runs/{name}/weights/last.pt"), {}
            for style in STYLES:
                for i, p in enumerate(predict(model, [out / "images" / f"{s['scene']}_{style}.png" for s in scenes])):
                    data |= {f"{style}|{i}|{k}": v for k, v in p.items()}
            np.savez(file.with_suffix(".tmp.npz"), **data)
            file.with_suffix(".tmp.npz").replace(file)
        z = np.load(file)
        predictions[name] = {style: [{k: z[f"{style}|{i}|{k}"] for k in ("box", "score", "points")}
                                     for i in range(len(scenes))] for style in STYLES}
    print("predictions ready:", len(predictions), "models", flush=True)
    rows = report(scenes, covers, predictions, {s["patient"] for s in marked}, out)
    finished.write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    return scenes, covers, predictions, rows


def fingerprints():
    return {"models": {m: checksum(f"runs/{m}/weights/last.pt") for m in MODELS}, "code": {c: checksum(c) for c in CODE}}


def freeze():
    if Path("results/real_test/started.json").exists():
        sys.exit("The real test was already started.")
    FROZEN.write_text(json.dumps({"frozen": time.strftime("%Y-%m-%d %H:%M:%S"), **fingerprints()}, indent=1), encoding="utf-8")
    print("frozen:", FROZEN)


def run():
    marked, objects = load_locked(), load_objects()         # both fail if not locked or changed
    if not FROZEN.exists():
        sys.exit("Freeze the models and the code first: --freeze")
    frozen, now = json.loads(FROZEN.read_text(encoding="utf-8")), fingerprints()
    changed = [k for part in ("models", "code") for k in now[part] if frozen[part].get(k) != now[part][k]]
    if changed:
        sys.exit(f"Changed after freezing: {', '.join(changed)}")
    from label_objects import FILE as OBJECT_FILE
    from mark_real import FILE as SCREW_FILE
    state = {**now, "screws": checksum(SCREW_FILE), "objects": checksum(OBJECT_FILE)}
    root = "data/ct/CTPelvic1K_dataset7_"
    pipeline(PATIENTS, lambda p: f"{root}data/dataset7_CLINIC_metal_{p}_data.nii.gz",
             lambda p: f"{root}mask/CLINIC_metal_{p}_mask_4label.nii.gz", marked, objects, MODELS, Path("results/real_test"), state)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    choice = a.add_mutually_exclusive_group(required=True)
    for option in ("simulated", "freeze", "run"):
        choice.add_argument(f"--{option}", action="store_true")
    a = a.parse_args()
    if a.simulated:
        from test_real_test import rehearsal
        rehearsal()
    elif a.freeze:
        freeze()
    else:
        run()
