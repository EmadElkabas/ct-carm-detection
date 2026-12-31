"""Step 6: what the pilot model has learned, and its training curve."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from ultralytics import YOLO

from evaluate import CONF, predict

RUN, STYLE = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pilot"), "processed"
NAME = "" if RUN.name == "pilot" else f"_{RUN.name}"
scenes = json.loads(Path("dataset/val.json").read_text(encoding="utf-8"))["scenes"]
with_screws = [s for s in scenes if s["screws"]]
chosen = [with_screws[i] for i in np.random.default_rng(6).choice(len(with_screws), 4, replace=False)]
paths = [Path("dataset/images/val", f"{s['scene']}_{STYLE}.png") for s in chosen]
table = np.genfromtxt(RUN / "results.csv", delimiter=",", names=True, deletechars="")
last = int(table["epoch"][-1])
stages = [(f"epoch {e}", f"epoch{e}.pt") for e in (1, 5, 15)] + [(f"epoch {last} (last)", "last.pt")]
results = [predict(YOLO(RUN / "weights" / file), paths) for _, file in stages]

fig, axes = plt.subplots(4, 5, figsize=(19, 16.4), layout="constrained")
for row, (scene, path) in enumerate(zip(chosen, paths)):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    for col, ax in enumerate(axes[row]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=200)
        if col == 0:
            shown = [(s["box"], [s["head"] if s["head_visible"] else None, s["tip"] if s["tip_visible"] else None], "")
                     for s in scene["screws"]]
            ax.set_title(f"{scene['scene']}: truth" + (f" ({len(scene['rod_boxes'])} rods)" if scene["rod_boxes"] else ""))
        else:
            p = results[col - 1][row]
            shown = [(b, k, f"{c:.2f}") for b, k, c in zip(p["box"], p["points"], p["score"]) if c >= CONF]
            ax.set_title(f"{stages[col - 1][0]}: {len(shown)} found")
        colour = "#5fd35f" if col == 0 else "#ffb000"
        for box, points, text in shown:
            ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=colour, lw=1.4))
            ax.text(box[0], box[1] - 5, text, color=colour, fontsize=9)
            for q, mark in zip(points, "ox"):
                if q is not None:
                    ax.plot(*q, mark, mfc="none", mec=colour, ms=9, mew=1.8)
        ax.set(xlim=(-0.5, 511.5), ylim=(511.5, -0.5))
        ax.axis("off")
fig.suptitle(f"{RUN.name} (processed, baseline): the same 4 random validation images. o = head, x = tip, shown from confidence {CONF}",
             fontsize=13)
plt.savefig(f"progress/06_learning{NAME}.png", dpi=85)

# Curves
blue, orange, ink, grey = "#257de0", "#f47230", "#191919", "#666666"
epoch = table["epoch"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
panels = [("Validation mAP50-95", [("metrics/mAP50-95(B)", blue, "box"), ("metrics/mAP50-95(P)", orange, "head and tip")]),
          ("Box loss", [("train/box_loss", blue, "training"), ("val/box_loss", orange, "validation")]),
          ("Point loss", [("train/pose_loss", blue, "training"), ("val/pose_loss", orange, "validation")])]
for ax, (title, lines) in zip(axes, panels):
    for name, colour, label in lines:
        ax.plot(epoch, table[name], color=colour, lw=2, label=label)
    ax.set_title(title, loc="left", color=ink, fontsize=13)
    ax.set_xlabel("epoch", color=grey)
    ax.set_ylim(0, 1 if "mAP" in title else np.percentile(np.r_[[table[n] for n, *_ in lines]], 98) * 1.05)
    ax.set_xlim(0, last)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=grey, length=0)
    ax.legend(frameon=False, labelcolor=ink)
plt.savefig(f"progress/06b_curve{NAME}.png", dpi=95)

score = (table["metrics/mAP50-95(B)"] + table["metrics/mAP50-95(P)"]) / 2
smooth = np.convolve(np.pad(score, 2, mode="edge"), np.ones(5) / 5, "valid")
print("epoch: box mAP50, box mAP50-95, point mAP50-95, val box loss, val point loss")
for e in [x for x in (1, 5, 15, 30, 45, 60, 75, 90, 100, 110, 120, 130, 140, last) if x <= last]:
    r = table[e - 1]
    print(f"{e:4d}: " + "  ".join(f"{r[k]:.3f}" for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50-95(P)", "val/box_loss", "val/pose_loss")))
print("best smoothed score", smooth.max().round(4), "at", int(epoch[smooth.argmax()]),
      "| first epoch within 0.02 / 0.01 / 0.005 of it:", [int(epoch[np.argmax(smooth >= smooth.max() - d)]) for d in (0.02, 0.01, 0.005)])
