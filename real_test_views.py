"""Shared by the two secondary results of the real-metal test (real_test_free.py, real_test_washer.py).

Works only with the files saved by real_test.py: labels and raw predictions. No model is run.

python real_test_views.py --freeze     checksums of the secondary scripts, once, before the real test starts
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import real_test
from drr import camera, load_ct, sacrum_view, shift_view, uncut_pixels
from make_dataset import cover_ct_ends
from mark_real import checksum, load_locked
from scene import MAX_SHIFT, make_label, training_view
from screw import path_image

CODE = ("real_test_views.py", "real_test_free.py", "real_test_washer.py")
FROZEN, SOURCE = Path("real_test_secondary_frozen.json"), Path("results/real_test")
ROOT = "data/ct/CTPelvic1K_dataset7_"
PRIMARY_MODELS = [m for m in real_test.MODELS if tuple(m.split("_")[:2]) == real_test.PRIMARY]


def load_scenes(source, patients):
    """Saved labels and metal covers, in the order used by real_test.py."""
    scenes, covers = [], []
    for p in patients:
        scenes += json.loads((source / "scenes" / f"{p}.json").read_text(encoding="utf-8"))
        covers += list(np.load(source / "images" / f"{p}_covers.npz")["covers"])
    return scenes, covers


def load_predictions(source, model, n_scenes):
    """Raw predictions of one model: {style: [{"box", "score", "points"} per scene]}."""
    z = np.load(source / "predictions" / f"{model}.npz")
    if len(z.files) != len(real_test.STYLES) * n_scenes * 3:
        raise RuntimeError(f"{model}: predictions and scenes do not belong together")
    return {style: [{k: z[f"{style}|{i}|{k}"] for k in ("box", "score", "points")} for i in range(n_scenes)]
            for style in real_test.STYLES}


def relabel(patient, ct_path, mask_path, marked, extra, saved, change=lambda number, screw: screw):
    """Label every screw again in the 12 views, after `change(number, screw)`.

    The unchanged screws must first give exactly the saved labels, otherwise it stops.
    Returns per scene {number: {"box", "area"}}; numbers as in the saved scenes.
    """
    mu, spacing = load_ct(ct_path)
    shape = tuple(mu.shape)
    middle, ends = (np.array(shape) - 1) / 2, []
    for k in (0, shape[2] - 1):
        ij = np.argwhere(mu[::12, ::12, k].cpu().numpy() > 0.014) * 12
        ends.append(((np.c_[ij, np.full(len(ij), k)] - middle) * spacing, k > 0))
    del mu
    view, result = sacrum_view(mask_path, strict=False), []
    targets = [real_test.as_screw(s) for s in marked]
    screws = targets + [real_test.as_screw(s, "extra") for s in extra]
    for a, scene in enumerate(saved):
        angle, rng = scene["angle_deg"], np.random.default_rng([real_test.SEED, int(patient), a])
        shifted = (training_view(view, targets, angle, rng) if targets else
                   shift_view(view, view["isocentre"], angle, rng.uniform(-MAX_SHIFT, MAX_SHIFT)))
        visible = uncut_pixels(shifted, shape, spacing, angle)
        cover_ct_ends(ends, shifted, angle, visible)
        source, _, _, _, rays = camera(angle, **shifted)

        def label(s):
            return make_label(s, path_image(s, source, rays, angle, shifted), angle, shifted, visible)
        old, new = {x["number"]: x for x in scene["screws"]}, {}
        for number, s in enumerate(screws, 1):
            x = label(s)
            if (x["box"] is None) != (number not in old):
                raise RuntimeError(f"{scene['scene']} screw {number}: view not repeated exactly")
            if x["box"] is None:
                continue
            if [int(v) for v in x["box"]] != old[number]["box"] or not np.allclose(x["head"], old[number]["head"]):
                raise RuntimeError(f"{scene['scene']} screw {number}: view not repeated exactly")
            changed = change(number, s)
            y = x if changed is s else label(changed)
            new[number] = {"box": [int(v) for v in y["box"]], "area": int(x["mask"].sum())}
        result.append(new)
    return result


def freeze():
    if FROZEN.exists() or (SOURCE / "started.json").exists():
        sys.exit("Already frozen, or the real test was already started.")
    FROZEN.write_text(json.dumps({"frozen": time.strftime("%Y-%m-%d %H:%M:%S"), "code": {c: checksum(c) for c in CODE}}, indent=1),
                      encoding="utf-8")
    print("frozen:", FROZEN)


def open_real(out):
    """All checks before a secondary result: finished main test, nothing changed, not done before."""
    if not FROZEN.exists():
        sys.exit("Freeze the secondary scripts first: python real_test_views.py --freeze")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["code"]
    changed = [c for c in CODE if frozen.get(c) != checksum(c)]
    if changed:
        sys.exit(f"Changed after freezing: {', '.join(changed)}")
    if not (SOURCE / "finished.json").exists():
        sys.exit("The main test (real_test.py --run) must be finished first.")
    if out.exists():
        sys.exit(f"{out} exists: this result was already made.")
    from label_objects import FILE as OBJECT_FILE
    from mark_real import FILE as SCREW_FILE
    state = {**real_test.fingerprints(), "screws": checksum(SCREW_FILE), "objects": checksum(OBJECT_FILE)}
    if json.loads((SOURCE / "started.json").read_text(encoding="utf-8")) != state:
        sys.exit("Models, code or annotations differ from those of the main test.")
    return load_locked(), real_test.load_objects()


def real_paths(patient):
    return f"{ROOT}data/dataset7_CLINIC_metal_{patient}_data.nii.gz", f"{ROOT}mask/CLINIC_metal_{patient}_mask_4label.nii.gz"


if __name__ == "__main__":
    if sys.argv[1:] != ["--freeze"]:
        sys.exit(__doc__)
    freeze()
