"""Step 9, secondary test: Mask R-CNN on exactly the same real images as YOLO (protocol: README.md).

python real_test_maskrcnn.py --simulated       check with the pilot model on the simulated rehearsal images
python real_test_maskrcnn.py --freeze          checksums of the setup (code), before any real result
python real_test_maskrcnn.py --freeze-models   checksums of the 4 last checkpoints, once, after the training
python real_test_maskrcnn.py --run             only once, after real_test.py --run is finished

A mask cannot tell head from tip: no head error, tip error or swaps.
"""
import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import real_test
from mark_real import checksum
from maskrcnn import NO_HEAD_TIP, build, predict

MODELS = {f"{s}_maskrcnn_seed0": Path(f"runs/maskrcnn_{s}_baseline_seed0/last.pt") for s in real_test.STYLES}
CODE = ("maskrcnn.py", "real_test_maskrcnn.py", *real_test.CODE)
SETUP, WEIGHTS = Path("real_test_maskrcnn_setup.json"), Path("real_test_maskrcnn_models.json")
YOLO_OUT, OUT = Path("results/real_test"), Path("results/real_test_maskrcnn")
SHOWN = ("recall", "angle error median [deg]", "angle error 90% [deg]", "angle below 5 deg", "both points at one end", "false detections")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def check_code():
    if not SETUP.exists():
        sys.exit("Freeze the setup first: --freeze")
    frozen = json.loads(SETUP.read_text(encoding="utf-8"))["code"]
    changed = [c for c in CODE if frozen.get(c) != checksum(c)]
    if changed:
        sys.exit(f"Changed after freezing: {', '.join(changed)}")


def freeze():
    if SETUP.exists() or (YOLO_OUT / "started.json").exists():
        sys.exit("Already frozen, or the real test was already started.")
    SETUP.write_text(json.dumps({"frozen": now(), "code": {c: checksum(c) for c in CODE}}, indent=1), encoding="utf-8")
    print("frozen:", SETUP)


def freeze_models():
    check_code()
    if WEIGHTS.exists():
        sys.exit("The models are already frozen.")
    missing = [m for m, p in MODELS.items() if not (p.parent / "minutes.txt").exists()]
    if missing:
        sys.exit(f"Not trained yet: {', '.join(missing)}")
    WEIGHTS.write_text(json.dumps({"frozen": now(), "yolo real test already started": (YOLO_OUT / "started.json").exists(),
                                   "models": {m: checksum(p) for m, p in MODELS.items()}}, indent=1), encoding="utf-8")
    print("frozen:", WEIGHTS)


def pipeline(source, models, out):
    """Use images and labels of the YOLO test in `source`; all predictions first, then all scores."""
    if (out / "finished.json").exists():
        raise SystemExit("This test was already done. It is not repeated.")
    out.mkdir(parents=True, exist_ok=True)
    scenes, covers = [], []
    for file in sorted((source / "scenes").glob("*.json")):
        scenes += json.loads(file.read_text(encoding="utf-8"))
        covers += list(np.load(source / "images" / f"{file.stem}_covers.npz")["covers"])

    def load(_, scene, style):
        return cv2.imread(str(source / "images" / f"{scene['scene']}_{style}.png"), cv2.IMREAD_GRAYSCALE)

    predictions = {}
    for name, weights in models.items():
        model = build(pretrained=False)
        model.load_state_dict(torch.load(weights, weights_only=True))
        predictions[name] = {style: predict(model, None, scenes, style, load) for style in real_test.STYLES}
        # Raw predictions, saved before any score: same file format as real_test.py (i = number of the scene)
        (out / "predictions").mkdir(exist_ok=True)
        np.savez(out / "predictions" / f"{name}.npz", **{f"{style}|{i}|{k}": v for style, found in predictions[name].items()
                                                         for i, p in enumerate(found) for k, v in p.items()})
        del model
    patients = {s["patient"] for s in scenes if any(x["kind"] == "pelvic" for x in s["screws"])}
    with contextlib.redirect_stdout(io.StringIO()):         # its text is about the YOLO model
        rows = real_test.report(scenes, covers, predictions, patients, out)
    (out / "primary.txt").unlink()              # belongs to the YOLO test only
    for r in rows:
        r.update(dict.fromkeys(NO_HEAD_TIP, ""))
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0])
        table.writeheader()
        table.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)
    print("\nSECONDARY TEST, Mask R-CNN\n" + f"{'trained on':11s}{'tested on':11s}{'group':>32s}{'screws':>7s}"
          + "".join(f"{k:>26s}" for k in SHOWN))
    for r in rows:
        print(f"{r['trained on']:11s}{r['tested on']:11s}{r['group']:>32s}{r['screws']:7d}" + "".join(f"{r[k]:26.2f}" for k in SHOWN))
    (out / "finished.json").write_text(json.dumps({"finished": now()}), encoding="utf-8")
    return rows


def run():
    check_code()
    if not (YOLO_OUT / "finished.json").exists():
        sys.exit("The YOLO real-metal test (primary) must be finished first.")
    if not WEIGHTS.exists():
        sys.exit("Freeze the models first: --freeze-models")
    frozen = json.loads(WEIGHTS.read_text(encoding="utf-8"))["models"]
    changed = [m for m, p in MODELS.items() if frozen[m] != checksum(p)]
    if changed:
        sys.exit(f"Changed after freezing: {', '.join(changed)}")
    pipeline(YOLO_OUT, MODELS, OUT)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    choice = a.add_mutually_exclusive_group(required=True)
    for option in ("simulated", "freeze", "freeze-models", "run"):
        choice.add_argument(f"--{option}", action="store_true")
    a = a.parse_args()
    if a.simulated:
        out = Path("results/real_test_simulated/maskrcnn")
        (out / "finished.json").unlink(missing_ok=True)
        real_test.SEPARATE = ("9002",)
        pipeline(Path("results/real_test_simulated"), {"processed_maskrcnn_seed0": Path("runs/maskrcnn_pilot/last.pt")}, out)
        print("passed: simulated check")
    elif a.freeze:
        freeze()
    elif a.freeze_models:
        freeze_models()
    else:
        run()
