"""YOLO baseline seed 0 and Mask R-CNN on the same simulated C-arm image from a metal CT -> progress/12_yolo_vs_maskrcnn.png

Only reads saved images, labels and predictions; no model is run. Rule for the image (see RULE): the most typical one.
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import real_test
from evaluate import CONF, MATCH_IOU, match
from real_test_views import load_predictions, load_scenes

SOURCE, MASK = Path("results/real_test"), Path("results/real_test_maskrcnn")
NETWORKS = (("YOLO baseline, seed 0", SOURCE, "{}_baseline_seed0"), ("Mask R-CNN baseline, seed 0", MASK, "{}_maskrcnn_seed0"))
GREEN, ORANGE, RED, GREY = "#39e639", "#ff9d1c", "#ff3b3b", "#c8c8c8"
RULE = ("Rule for the image: the most typical one, not the best or worst. Candidates are all images of the main group (patients with "
        "locked screws, without 0002 and 0009) in which every locked screw has head and tip visible and is at least 48 px long. For "
        "each of the 8 models (2 networks x 4 styles), the share of screws found and the number of false detections are compared with "
        "that model's mean over all candidates. The image with the smallest sum of absolute differences is shown (equal: lower patient "
        "number, then smaller angle).")


def judge(scene, p):
    """Confident detections and their result: >= 0 found screw, -1 false, -2 on an extra screw (not counted)."""
    box = lambda ignored: [np.add(s["box"], [0, 0, 1, 1]) for s in scene["screws"] if s["ignore"] == ignored]
    sure = p["score"] >= CONF
    return p["box"][sure], p["points"][sure], match(p["box"][sure], box(False), box(True), MATCH_IOU)


scenes, _ = load_scenes(SOURCE, real_test.PATIENTS)
found = {(n, style): load_predictions(folder, name.format(style), len(scenes))[style]
         for n, folder, name in NETWORKS for style in real_test.STYLES}
targets = [[s for s in scene["screws"] if not s["ignore"]] for scene in scenes]
candidates = [i for i, (s, t) in enumerate(zip(scenes, targets))
              if s["patient"] not in real_test.SEPARATE and t and all(x["use_angle"] for x in t)]
distance = np.zeros(len(candidates))
for p in found.values():
    m = [judge(scenes[i], p[i])[2] for i in candidates]
    share = np.array([(x >= 0).sum() / len(targets[i]) for x, i in zip(m, candidates)])
    false = np.array([(x == -1).sum() for x in m])
    distance += abs(share - share.mean()) + abs(false - false.mean())
order = sorted(range(len(candidates)), key=lambda k: (round(distance[k], 9), scenes[candidates[k]]["patient"], scenes[candidates[k]]["angle_deg"]))
chosen = candidates[order[0]]
scene = scenes[chosen]
print(len(candidates), "candidates; first three:", [(scenes[candidates[k]]["scene"], round(distance[k], 2)) for k in order[:3]])

fig, axes = plt.subplots(2, 4, figsize=(20, 12.6))
ignored = 0
for row, (network, _, _) in zip(axes, NETWORKS):
    for ax, style in zip(row, real_test.STYLES):
        ax.imshow(cv2.imread(str(SOURCE / "images" / f"{scene['scene']}_{style}.png"), cv2.IMREAD_GRAYSCALE), cmap="gray", vmin=0, vmax=255)
        for s in targets[chosen]:
            t = np.array([s["head"], s["tip"]])
            ax.plot(*t.T, color=GREEN, lw=4.5)
            ax.plot(*t[0], "o", mfc="none", mec=GREEN, ms=14, mew=2.5)
            ax.plot(*t[1], "x", color=GREEN, ms=12, mew=2.5)
        boxes, points, m = judge(scene, found[network, style][chosen])
        for b, q, k in zip(boxes, points, m):
            colour = ORANGE if k >= 0 else RED if k == -1 else GREY
            ax.add_patch(Rectangle(b[:2], *(b[2:] - b[:2]), fill=False, ec=colour, lw=1.6))
            ax.plot(*q.T, color=colour, lw=1.8, ls="--")
            ignored += k == -2
        ax.set_title(f"{style}: {(m >= 0).sum()} of {len(targets[chosen])} found, {(m == -1).sum()} false", fontsize=14)
        ax.set_xlim(0, 511), ax.set_ylim(511, 0), ax.set_xticks([]), ax.set_yticks([])
    row[0].set_ylabel(network, fontsize=17)
fig.suptitle(f"Real screw in a patient CT, projected into a simulated C-arm image (patient {scene['patient']}, "
             f"{scene['angle_deg']:.1f} degrees). Each model is tested on its own style.", fontsize=18)
legend = [Line2D([], [], color=GREEN, lw=4, marker="o", mfc="none", mew=2, ms=11, label="true screw (circle = head, x = tip)"),
          Line2D([], [], color=ORANGE, lw=2, ls="--", label="correct detection"), Line2D([], [], color=RED, lw=2, ls="--", label="false detection")]
if ignored:
    legend.append(Line2D([], [], color=GREY, lw=2, ls="--", label="on an extra screw: not counted"))
fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.105))
caption = RULE + (" Detections: confidence at least 0.25; correct: box overlap (IoU) at least 0.5. Box = predicted box, dashed line = predicted "
                  "screw axis. Mask R-CNN cannot tell head from tip.")
fig.text(0.5, 0.1, "\n".join(textwrap.wrap(caption, 205)), ha="center", va="top", fontsize=12.5)
fig.subplots_adjust(left=0.025, right=0.995, top=0.925, bottom=0.145, wspace=0.03, hspace=0.09)
fig.savefig("progress/12_yolo_vs_maskrcnn.png", dpi=80)
