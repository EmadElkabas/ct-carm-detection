"""Step 5: build the dataset from normal CTs (dataset6) with simulated screws.

Run: python make_dataset.py            whole dataset (repeatable: fixed seeds)
     python make_dataset.py --trial 2  two patients per split into dataset_trial/
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import snapshot_download

from drr import (HALF_FIELD, N_PIX, load_ct, random_border, sacrum_view, shift_view,
                 uncut_pixels)
from placement import Bones, place, too_close
from scene import MAX_SHIFT, render_scene, training_view
from screw import Screw, project_point

SEED = 2026
SCENES = {"train": 1200, "val": 130, "test": 260}
PATIENTS = {"val": 13, "test": 13}   # all others: train
# These CTs were used to choose the image windows, so they may only be training patients
SEEN_BEFORE = ["0001", "0012", "0034", "0045", "0056", "0078", "0089", "0100"]
# Bone shapes almost identical to another scan (overlap 0.89-0.98, others below 0.88):
EXCLUDED = {"0002": "same person as metal 0001", "0004": "same person as metal 0000",
            "0023": "same person as metal 0004", "0058": "same person as metal 0005",
            "0098": "same person as metal 0007", "0090": "same person as 0038"}
STYLES = {"line integral (unprocessed)": "raw", "line integral (processed)": "processed",
          "maximum intensity": "max", "average intensity": "average"}

EMPTY = 0.15                        # scenes without screws
RODS = 0.30                         # scenes with 1-3 plain rods (distractors)
PELVIC = 0.90                       # of the scenes with screws
ONE_SIDE = 0.50                     # of the pelvic scenes, left and right equally often
PAIR = 0.25                         # of the pelvic scenes: two parallel screws on one side
METAL_MU = (0.08, 0.34)             # 1/mm: CT value capped at 3071 HU ... titanium at 60 keV
BLUR_MM = (0.0, 1.2)                # Gaussian sigma
ATTEMPTS = 5                        # per scene and patient
ANGLES = (-90.0, 90.0)              # 0 = front, +-90 = side


def ct_path(root, p):
    return root / f"CTPelvic1K_dataset6_data/dataset6_CLINIC_{p}_data.nii.gz"


def mask_path(root, p):
    return root / f"CTPelvic1K_dataset6_Anonymized_mask/dataset6_CLINIC_{p}_mask_4label.nii.gz"


def split_patients(patients):
    """Random split by patient; SEEN_BEFORE goes to training."""
    rest = [p for p in patients if p not in SEEN_BEFORE]
    rest = list(np.random.default_rng(SEED).permutation(rest))
    n_val, n_test = PATIENTS["val"], PATIENTS["test"]
    return {"val": sorted(rest[:n_val]), "test": sorted(rest[n_val:n_val + n_test]),
            "train": sorted(rest[n_val + n_test:] + [p for p in patients if p in SEEN_BEFORE])}


def recipes(n, rng):
    """Exact mix of n scenes in random order: list of screws to place, as (kind, side, paired)."""
    def exact(share, size):
        return rng.permutation(np.arange(size) < round(share * size))

    screws = [[] for _ in range(n)]
    filled = np.flatnonzero(~exact(EMPTY, n))
    is_pelvic = exact(PELVIC, len(filled))
    pelvic = filled[is_pelvic]
    one_side, pair = exact(ONE_SIDE, len(pelvic)), exact(PAIR, len(pelvic))
    first_side = np.where(exact(0.5, len(pelvic)), 1, -1)
    single = np.flatnonzero(one_side)
    first_side[single] = np.where(exact(0.5, len(single)), 1, -1)
    for i, one, two, side in zip(pelvic, one_side, pair, first_side):
        screws[i].append(("pelvic", int(side), False))
        if two:
            screws[i].append(("pelvic", int(side), True))
        if not one:
            screws[i].append(("pelvic", int(-side), False))
    for i in filled:                # pedicle screws: none 40 %, one 30 %, both sides 30 %
        r = rng.random()
        if r > 0.4 or not screws[i]:
            sides = [-1, 1] if r > 0.7 else [int(rng.choice([-1, 1]))]
            screws[i] += [("pedicle", s, False) for s in sides]
    return [{"screws": s, "rods": int(k) * int(rng.integers(1, 4))} for s, k in zip(screws, exact(RODS, n))]


def random_rod(view, others, rng):
    """Smooth rod without head near the sacrum that touches no screw."""
    for _ in range(100):
        axis, length, d = rng.normal(size=3), rng.uniform(40, 200), rng.uniform(3, 8)
        axis /= np.linalg.norm(axis)
        middle = view["isocentre"] + rng.uniform(-1, 1, 3) * [80, 60, 70]
        rod = Screw(tuple(middle - axis * length / 2), tuple(axis), length, d, d, head_d=d, head_len=0)
        if not any(too_close(rod, o) for o in others):
            return rod
    return None


def cover_ct_ends(end_points, view, angle, visible):
    """Blacken rows in which the body reaches the upper or lower CT end. Returns the number."""
    before = visible.any(1).sum()
    for points, top in end_points:
        if len(points) == 0:
            continue
        pixels = project_point(points, angle, **view)
        hit = (np.abs(pixels - (N_PIX - 1) / 2) <= N_PIX / 2).all(1)
        if hit.any():
            if top:
                visible[:int(pixels[hit, 1].max()) + 3] = False
            else:
                visible[max(int(pixels[hit, 1].min()) - 2, 0):] = False
    return int(before - visible.any(1).sum())


def one_patient(job):
    """Create the scenes of one patient; returns labels, placement log and impossible scenes."""
    root, out, split, patient, todo, round_ = job
    part = out / "parts" / f"{split}_{patient}_{round_}.json"       # finished earlier: reuse
    if part.exists():
        return json.loads(part.read_text(encoding="utf-8"))
    mu, spacing = load_ct(ct_path(root, patient))
    path = mask_path(root, patient)
    view, bones = sacrum_view(path), Bones(path)
    z_view = view["isocentre"][2] + 0.9 * HALF_FIELD
    middle = (np.array(mu.shape) - 1) / 2
    end_points = []
    for k in (0, mu.shape[2] - 1):          # body at both CT ends, every 12th voxel
        ij = np.argwhere(mu[::12, ::12, k].cpu().numpy() > 0.014) * 12
        end_points.append(((np.c_[ij, np.full(len(ij), k)] - middle) * spacing, k > 0))

    scenes, log, failed = [], [], []
    for number, recipe in todo:
        rng = np.random.default_rng([SEED, number, list(SCENES).index(split), round_])
        for _ in range(ATTEMPTS):           # all planned screws must fit, otherwise start again
            screws, kinds, complete = [], [], True
            for kind, side, paired in recipe["screws"]:
                s, _ = place(bones, kind, side, rng, screws, z_view if kind == "pedicle" else np.inf,
                             screws[-1] if paired else None)
                log.append((split, patient, "parallel pelvic" if paired else kind, s is not None))
                if s is None:
                    complete = False
                    break
                screws.append(s)
                kinds.append((kind, side, paired))
            if complete:
                break
        if not complete:                    # another patient of the same split takes this scene
            failed.append((number, recipe))
            continue
        rods = []
        for _ in range(recipe["rods"]):
            rod = random_rod(view, screws + rods, rng)
            if rod:
                rods.append(rod)
        angle = float(rng.uniform(*ANGLES))
        if screws:
            shifted = training_view(view, screws, angle, rng)
        else:
            shifted = shift_view(view, view["isocentre"], angle, rng.uniform(-MAX_SHIFT, MAX_SHIFT))
        visible = uncut_pixels(shifted, mu.shape, spacing, angle)
        extra_rows = cover_ct_ends(end_points, shifted, angle, visible)
        visible &= random_border(rng)
        metal_mu, blur = float(rng.uniform(*METAL_MU)), float(rng.uniform(*BLUR_MM))
        images, labels, rod_labels = render_scene(mu, spacing, screws, angle, shifted, visible, rods, metal_mu, blur)

        name = f"{split}_{number:04d}"
        for style, image in images.items():
            cv2.imwrite(str(out / "images" / split / f"{name}_{STYLES[style]}.png"), image)
        mask = np.zeros((N_PIX, N_PIX), np.uint8)
        items = []
        for s, (kind, side, paired), x in zip(screws, kinds, labels):
            if x["box"] is None:
                continue
            mask |= x["mask"].astype(np.uint8) << len(items)
            items.append({"kind": kind, "side": "left" if side < 0 else "right", "parallel_pair": paired,
                          "box": [int(v) for v in x["box"]], "mask_bit": len(items),
                          "head": x["head"].round(2).tolist(), "head_visible": x["head_visible"],
                          "tip": x["tip"].round(2).tolist(), "tip_visible": x["tip_visible"],
                          "length_px": round(x["length_px"], 2), "use_angle": x["use_angle"],
                          "ignore": x["ignore"], "head_mm": np.round(s.entry, 2).tolist(),
                          "tip_mm": s.tip.round(2).tolist(), "washer": s.washer_d > 0, "hollow": s.cannula_d > 0})
        cv2.imwrite(str(out / "masks" / split / f"{name}.png"), mask)
        scenes.append({"scene": name, "patient": patient, "angle_deg": round(angle, 2),
                       "isocentre_mm": shifted["isocentre"].round(2).tolist(), "metal_mu": round(metal_mu, 4),
                       "blur_mm": round(blur, 3), "border": bool((~visible).any()), "extra_rows": extra_rows,
                       "wanted_screws": len(recipe["screws"]), "screws": items,
                       "rod_boxes": [[int(v) for v in x["box"]] for x in rod_labels if x["box"]]})
    print(f"done: {split} {patient}, {len(scenes)} scenes", flush=True)
    result = [split, patient, scenes, log, failed]
    part.write_text(json.dumps(result), encoding="utf-8")
    return result


def usable(path):
    try:
        sacrum_view(path)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--trial", type=int, default=0)
    args.add_argument("--workers", type=int, default=3)
    args = args.parse_args()
    root = Path(snapshot_download("MedOtter/CTPelvic1K", repo_type="dataset", local_dir="data/ct",
                                  allow_patterns="CTPelvic1K_dataset6_*/*"))
    every = sorted(p.name.split("_")[2] for p in (root / "CTPelvic1K_dataset6_data").glob("*.nii.gz"))
    with mp.Pool(8) as pool:
        fits = pool.map(usable, [mask_path(root, p) for p in every])
    split = split_patients([p for p, ok in zip(every, fits) if ok and p not in EXCLUDED])
    out = Path("dataset_trial" if args.trial else "dataset")
    (out / "parts").mkdir(parents=True, exist_ok=True)     # delete it to start from zero
    jobs = []
    for name, patients in split.items():
        for folder in ("images", "masks"):
            (out / folder / name).mkdir(parents=True, exist_ok=True)
        todo = list(enumerate(recipes(SCENES[name], np.random.default_rng([SEED, len(name)]))))
        used = patients[:args.trial] if args.trial else patients
        jobs += [(root, out, name, p, todo[i::len(patients)], 0) for i, p in enumerate(used)]
    print({k: len(v) for k, v in split.items()}, "patients;", sum(len(j[4]) for j in jobs), "scenes")
    results, moved = [], {name: 0 for name in split}
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=8) as pool:
        for round_ in range(1, 10):
            new = pool.map(one_patient, jobs, chunksize=1)
            results += new
            jobs, rng = [], np.random.default_rng([SEED, round_])
            for name in split:              # move impossible scenes to patients without failures
                failed = [f for r in new if r[0] == name for f in r[4]]
                moved[name] += len(failed)
                easy = sorted({r[1] for r in results if r[0] == name} - {r[1] for r in results if r[0] == name and r[4]})
                easy = easy or sorted({r[1] for r in results if r[0] == name})
                chosen = rng.permutation(easy)[:max(1, len(failed) // 4)]
                jobs += [(root, out, name, str(p), failed[i::len(chosen)], round_)
                         for i, p in enumerate(chosen) if failed[i::len(chosen)]]
            if not jobs:
                break
    for name in split:
        scenes = sorted((s for r in results if r[0] == name for s in r[2]), key=lambda s: s["scene"])
        (out / f"{name}.json").write_text(json.dumps({"split": name, "patients": split[name], "scenes": scenes}), encoding="utf-8")
    log = [x for r in results for x in r[3]]
    (out / "placement_log.json").write_text(json.dumps({"tries": log, "moved": moved}), encoding="utf-8")
    print("moved to another patient:", moved, "| never possible:", sum(len(j[4]) for j in jobs))
