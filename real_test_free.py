"""Secondary result 1 of the real-metal test: recall on the free extra screws (plan: README.md).

python real_test_free.py --run     once, after real_test.py --run is finished. No model is run.
"""
import csv
import sys
from pathlib import Path

import numpy as np

import real_test
from evaluate import CONF, MATCH_IOU, match
from real_test_views import PRIMARY_MODELS, SOURCE, load_predictions, load_scenes, open_real, real_paths, relabel
from scene import MIN_AREA_PX

FREE = {"0003": (8, 9, 10, 11), "0006": (21,), "0007": (1, 2)}      # numbers of the extra screws, from 1
OUT = Path("results/real_test_free")


def found_in(scene, prediction, wanted):
    """Which screws of `wanted` (numbers in the scene) are found. Locked screws are matched as well."""
    use = [s for s in scene["screws"] if not s["ignore"] or s["number"] in wanted]
    boxes = [np.add(s["box"], [0, 0, 1, 1]) for s in use]
    m = match(prediction["box"][prediction["score"] >= CONF], boxes, [], MATCH_IOU)
    return {s["number"] for i, s in enumerate(use) if s["number"] in wanted and (m == i).any()}


def result(source, patients, free, n_marked, areas, models, out):
    """areas[patient]: per view {number: {"area"}}. One row per model, style and screw."""
    scenes, _ = load_scenes(source, patients)
    rows = []
    for model in models:
        predictions = load_predictions(source, model, len(scenes))
        for style in real_test.STYLES:
            views, hits = {}, {}
            for i, scene in enumerate(scenes):
                p = scene["patient"]
                if p not in free:
                    continue
                area = areas[p][int(scene["scene"][-2:])]
                numbers = {n_marked[p] + n for n in free[p]}
                wanted = {n for n in numbers if n in area and area[n]["area"] >= MIN_AREA_PX}
                found = found_in(scene, predictions[style][i], wanted)
                for n in numbers:
                    key = (p, n - n_marked[p])
                    views[key] = views.get(key, 0) + (n in wanted)
                    hits[key] = hits.get(key, 0) + (n in found)
            for p, n in sorted(views):
                rows.append({"model": model, "tested on": style, "patient": p, "extra screw": n,
                             "views": views[p, n], "found": hits[p, n]})
    out.mkdir(parents=True)
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0])
        table.writeheader()
        table.writerows(rows)
    keys = sorted({(r["patient"], r["extra screw"]) for r in rows})
    lines = ["SECONDARY RESULT 1: recall on free extra screws. " + " + ".join(real_test.PRIMARY) + ", mean of the seeds.",
             f"{'patient':>8s}{'screw':>6s}{'views':>6s}" + "".join(f"{s:>11s}" for s in real_test.STYLES)]
    for name, some in [*((f"{p:>8s}{n:6d}", [(p, n)]) for p, n in keys), (f"{'all':>8s}{'':6s}", keys)]:
        cells, count = [], 0
        for style in real_test.STYLES:
            use = [r for r in rows if r["tested on"] == style and (r["patient"], r["extra screw"]) in some]
            count = sum(r["views"] for r in use) // len(models)
            cells.append(sum(r["found"] for r in use) / max(sum(r["views"] for r in use), 1) if count else np.nan)
        lines.append(f"{name}{count:6d}" + "".join(f"{c:11.2f}" for c in cells))
    (out / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rows


def run():
    marked, objects = open_real(OUT)
    areas, n_marked = {}, {p: sum(s["patient"] == p for s in marked) for p in FREE}
    for p in FREE:
        saved, _ = load_scenes(SOURCE, [p])
        areas[p] = relabel(p, *real_paths(p), [s for s in marked if s["patient"] == p], objects[p]["extra_screws"], saved)
    result(SOURCE, real_test.PATIENTS, FREE, n_marked, areas, PRIMARY_MODELS, OUT)


if __name__ == "__main__":
    if sys.argv[1:] != ["--run"]:
        sys.exit(__doc__)
    run()
