"""4 best and 6 worst examples of the primary model on the real screws -> progress/11_real_results.png

Rule, written before any real result was seen. One example = one locked screw in one image (view, style) with one of the
3 seeds. Only screws with head and tip visible and at least 48 px long, so that both points can be compared.
Found (confidence >= 0.25, IoU >= 0.5): score = mean of head and tip error in mm, smaller is better.
Missed: worse than every found one; of these, the longest visible screw is the worst, because it should be the easiest.
At most one example per screw, in the best and in the worst group. Nothing is picked by hand.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

import real_test
from evaluate import CONF, MATCH_IOU, MM_PER_PX, iou, match
from real_test_views import PRIMARY_MODELS, load_predictions, load_scenes


def examples(source, patients):
    scenes, _ = load_scenes(source, patients)
    rows = []
    for model in PRIMARY_MODELS:
        predictions = load_predictions(source, model, len(scenes))
        for style in real_test.STYLES:
            for scene, p in zip(scenes, predictions[style]):
                targets = [s for s in scene["screws"] if not s["ignore"]]
                boxes = [np.add(s["box"], [0, 0, 1, 1]) for s in targets]
                neutral = [np.add(s["box"], [0, 0, 1, 1]) for s in scene["screws"] if s["ignore"]]
                sure = p["score"] >= CONF
                m = match(p["box"][sure], boxes, neutral, MATCH_IOU)
                for k, s in enumerate(targets):
                    if not s["use_angle"]:              # both points visible and at least 48 px
                        continue
                    true, hit = np.array([s["head"], s["tip"]]), np.flatnonzero(m == k)
                    row = {"model": model, "style": style, "scene": scene, "screw": s, "box": boxes[k], "true": true,
                           "length": float(np.linalg.norm(true[1] - true[0])), "error": np.inf, "all": p["points"][sure]}
                    if len(hit):
                        i = hit[0]
                        e = np.linalg.norm(p["points"][sure][i] - true, axis=1) * MM_PER_PX
                        row |= {"points": p["points"][sure][i], "head": e[0], "tip": e[1], "error": e.mean(),
                                "conf": p["score"][sure][i]}
                    elif sure.any():
                        row["overlap"] = float(iou(p["box"][sure], [boxes[k]]).max())
                    rows.append(row)
    return rows


def pick(rows, n, worst):
    order = sorted(rows, key=lambda r: (-r["error"], -r["length"]) if worst else (r["error"], r["length"]))
    out, seen = [], set()
    for r in order:
        key = (r["scene"]["patient"], r["screw"]["number"])
        if key not in seen and (worst or np.isfinite(r["error"])):
            seen.add(key)
            out.append(r)
    return out[:n]


def draw(ax, r, source, title):
    image = cv2.imread(str(source / "images" / f"{r['scene']['scene']}_{r['style']}.png"), cv2.IMREAD_GRAYSCALE)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    t = r["true"]
    ax.plot(*t.T, color="#39e639", lw=1.2)
    ax.plot(*t[0], "o", mfc="none", mec="#39e639", ms=13, mew=2.2)
    ax.plot(*t[1], "x", color="#39e639", ms=11, mew=2.2)
    if "points" in r:
        q = r["points"]
        ax.plot(*q.T, color="#ff9d1c", lw=1.2, ls="--")
        ax.plot(*q[0], "o", mfc="none", mec="#ff9d1c", ms=8, mew=2.2)
        ax.plot(*q[1], "x", color="#ff9d1c", ms=7, mew=2.2)
        text = f"head {r['head']:.1f} mm, tip {r['tip']:.1f} mm, confidence {r['conf']:.2f}"
    else:
        for q in r["all"]:
            ax.plot(*q.T, color="#ff4040", lw=1.5, ls=":")
        text = f"MISSED ({len(r['all'])} other detections, best box overlap {r.get('overlap', 0):.2f})"
    ax.set_title(f"{title}: patient {r['scene']['patient']}, {r['style']}, {r['scene']['angle_deg']:.1f} deg, "
                 f"{r['model'][-5:]}\n{text}", fontsize=10)
    ax.set_xlim(0, 511), ax.set_ylim(511, 0), ax.axis("off")


def figure(source, patients, out):
    rows = examples(source, patients)
    chosen = [("best", r) for r in pick(rows, 4, False)] + [("worst", r) for r in pick(rows, 6, True)]
    fig, axes = plt.subplots(2, 5, figsize=(25, 12.6))
    for ax in axes.ravel():
        ax.axis("off")
    for i, (ax, (kind, r)) in enumerate(zip(axes.ravel(), chosen)):
        draw(ax, r, source, f"{kind} {i + 1 if kind == 'best' else i - 3}")
    fig.suptitle("Real screws in patient CTs, projected into simulated C-arm images. Primary model (processed + contrast): 4 best and 6 worst examples, "
                 "at most one per screw.\nCircle = head, x = tip. "
                 "Green = true, orange = predicted, red dotted = other detections", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=75)
    missed = sum(not np.isfinite(r["error"]) for r in rows)
    print(f"{len(rows)} examples, {missed} missed")
    for kind, r in chosen:
        print(kind, r["scene"]["scene"], "screw", r["screw"]["number"], r["style"], r["model"], f"error {r['error']:.1f} mm")


if __name__ == "__main__":
    figure(Path("results/real_test"), real_test.PATIENTS, "progress/11_real_results.png")
