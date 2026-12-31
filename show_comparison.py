"""Step 8: YOLOv8n-pose and Mask R-CNN side by side (baseline, seed 0, simulated test set)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from show_matrix import BLUES, STYLES

MODELS = {"YOLOv8n-pose": "{}_baseline_seed0", "Mask R-CNN": "maskrcnn_{}_baseline_seed0"}
MEASURES = [("mAP50-95", "Box mAP50-95", 1), ("angle below 5 deg", "Screws with angle error below 5 deg [%]", 100)]
LINES = ["mAP50", "mAP50-95", "recall", "false per image", "false on rods", "angle error median [deg]",
         "angle error 90% [deg]", "angle below 5 deg", "both points at one end"]


def draw(folder="results", out="progress/08_yolo_vs_maskrcnn.png"):
    data = {m: {s: json.loads(Path(folder, name.format(s) + ".json").read_text(encoding="utf-8")) for s in STYLES}
            for m, name in MODELS.items()}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12), layout="constrained")
    for row, (model, d) in zip(axes, data.items()):
        for ax, (key, title, factor) in zip(row, MEASURES):
            v = np.array([[d[s][t]["all"][key] for t in STYLES] for s in STYLES], float) * factor
            ax.imshow(v, cmap=BLUES, vmin=0, vmax=factor)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{v[i, j]:.2f}" if factor == 1 else f"{v[i, j]:.0f}", ha="center", va="center",
                            fontsize=14, color="white" if v[i, j] > 0.55 * factor else "#191919")
            ax.set_xticks(range(4), STYLES)
            ax.set_yticks(range(4), STYLES)
            ax.set_xlabel("tested on", color="#666666")
            ax.set_ylabel("trained on", color="#666666")
            ax.set_title(f"{model}: {title}", loc="left", fontsize=12)
            ax.set_xticks(np.arange(-0.5, 4), minor=True)
            ax.set_yticks(np.arange(-0.5, 4), minor=True)
            ax.grid(which="minor", color="white", lw=2)
            ax.tick_params(which="both", length=0)
            ax.spines[:].set_visible(False)
    fig.suptitle("Simulated test set, all screws, baseline, 1 seed. Missed screws count as failed angle.\n"
                 "YOLO: angle from head and tip point. Mask R-CNN: main axis of the mask, cannot tell head from tip.", fontsize=12)
    plt.savefig(out, dpi=90)
    plt.close(fig)
    for kind in ("all", "pelvic", "pedicle"):
        print(f"\n{kind}: own style / mean of the 12 other pairs")
        for key in LINES:
            text = f"{key:28s}"
            for model, d in data.items():
                v = np.array([[d[s][t][kind][key] for t in STYLES] for s in STYLES], float)
                text += f"{model:>14s} {np.nanmean(np.diag(v)):7.3f} /{np.nanmean(v[~np.eye(4, dtype=bool)]):7.3f}"
            print(text)


if __name__ == "__main__":
    draw(*sys.argv[1:])
