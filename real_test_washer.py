"""Secondary result 2 of the real-metal test: same predictions, label boxes with the washer (plan: README.md).

python real_test_washer.py --run     once, after real_test.py --run is finished. No model is run.

Only the boxes of the screws with a washer change. Points, targets, thresholds and all other labels stay the same.
Both results are always shown side by side; the main result is the one without washer.
"""
import contextlib
import copy
import csv
import io
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import real_test
from real_test_views import SOURCE, load_predictions, load_scenes, open_real, real_paths, relabel

WASHER = {"0002": (1,), "0008": (1, 2), "0012": (1,)}               # seen in the CT; numbers of the locked screws
EXTRA_D, THICKNESS = 5.0, 1.5       # as in training (screw.py): head diameter + 5 mm, 1.5 mm thick, under the head
OUT = Path("results/real_test_washer")
SHOWN = (("recall", "recall"), ("false / image", "false detections"), ("on marked screw", "false: on a marked screw"),
         ("<5 deg", "angle below 5 deg"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"))


def with_washer(numbers):
    return lambda n, s: replace(s, washer_d=s.head_d + EXTRA_D, washer_len=THICKNESS) if n in numbers else s


def new_scenes(scenes, washer, labels):
    """Copy of the scenes with the new boxes. labels[patient]: per view {number: {"box"}}."""
    scenes = copy.deepcopy(scenes)
    for scene in scenes:
        for s in scene["screws"]:
            if s["number"] in washer.get(scene["patient"], ()):
                s["box"] = labels[scene["patient"]][int(scene["scene"][-2:])][s["number"]]["box"]
    return scenes


def result(source, patients, washer, labels, with_screws, models, out):
    scenes, covers = load_scenes(source, patients)
    predictions = {m: load_predictions(source, m, len(scenes)) for m in models}
    tables = {}
    for name, use in (("without_washer", scenes), ("with_washer", new_scenes(scenes, washer, labels))):
        (out / name).mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()):
            tables[name] = real_test.report(use, covers, predictions, with_screws, out / name)
    main = (source / "table.csv").read_text(encoding="utf-8").splitlines()
    again = (out / "without_washer" / "table.csv").read_text(encoding="utf-8").splitlines()
    if main[0] != again[0] or not set(again) <= set(main):
        raise RuntimeError("The main result is not repeated exactly from the saved predictions.")
    both = [{**{k: a[k] for k in ("trained on", "method", "seed", "tested on", "group", "images", "screws")},
             **{f"{k}, {w}": r[k] for _, k in SHOWN for w, r in (("no washer", a), ("washer", b))}}
            for a, b in zip(*tables.values()) if a["screws"]]
    with open(out / "side_by_side.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, both[0])
        table.writeheader()
        table.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in both)
    lines = ["SECONDARY RESULT 2: label boxes without washer (MAIN RESULT) | with washer. " + " + ".join(real_test.PRIMARY)
             + ", mean of the seeds.",
             f"{'tested on':10s}{'patients':>32s}{'screws':>7s}" + "".join(f"{t:>18s}" for t, _ in SHOWN)]
    for style in real_test.STYLES:
        for group in dict.fromkeys(r["group"] for r in both):
            some = [r for r in both if (r["trained on"], r["method"]) == real_test.PRIMARY and r["tested on"] == style
                    and r["group"] == group]
            if not some:
                continue
            text = f"{style:10s}{group:>32s}{some[0]['screws']:7d}"
            for _, k in SHOWN:
                part = some[0]["images"] if k.startswith("false") else 1
                a, b = [np.mean([r[f"{k}, {w}"] for r in some]) / part for w in ("no washer", "washer")]
                text += f"{f'{a:.2f} | {b:.2f}':>18s}"
            lines.append(text)
    (out / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return tables


def run():
    marked, objects = open_real(OUT)
    labels = {}
    for p, numbers in WASHER.items():
        saved, _ = load_scenes(SOURCE, [p])
        labels[p] = relabel(p, *real_paths(p), [s for s in marked if s["patient"] == p], objects[p]["extra_screws"], saved,
                            with_washer(numbers))
    result(SOURCE, real_test.PATIENTS, WASHER, labels, {s["patient"] for s in marked}, real_test.MODELS, OUT)


if __name__ == "__main__":
    if sys.argv[1:] != ["--run"]:
        sys.exit(__doc__)
    run()
