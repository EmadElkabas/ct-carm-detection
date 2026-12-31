"""Step 5: check the dataset, then draw 16 random training images and a table of counts."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "progress/05_dataset.png")
STYLES = ["raw", "processed", "max", "average"]
COLOURS = {"pelvic": "#ffb000", "pedicle": "#35c9ff"}
splits = {name: json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8")) for name in ("train", "val", "test")}


def check(job):
    """Files complete, box fits the mask, visible points lie inside the image."""
    split, scene = job
    images = [cv2.imread(str(ROOT / "images" / split / f"{scene['scene']}_{s}.png"), cv2.IMREAD_UNCHANGED) for s in STYLES]
    mask = cv2.imread(str(ROOT / "masks" / split / f"{scene['scene']}.png"), cv2.IMREAD_UNCHANGED)
    assert all(i is not None and i.shape == (512, 512) and i.dtype == np.uint8 for i in [*images, mask]), scene["scene"]
    assert mask.max() < 2 ** len(scene["screws"]) or not mask.any()
    for s in scene["screws"]:
        rows, cols = np.nonzero(mask >> s["mask_bit"] & 1)
        assert s["box"] == [cols.min(), rows.min(), cols.max(), rows.max()], scene["scene"]
        assert (images[2][rows, cols] > 0).mean() > 0.9, scene["scene"]
        for point in ("head", "tip"):
            assert not s[f"{point}_visible"] or all(-0.5 <= x <= 511.5 for x in s[point])
    return True


patients = [set(x["patients"]) for x in splits.values()]
assert not (patients[0] & patients[1] or patients[0] & patients[2] or patients[1] & patients[2]), "patient in two splits"
for name, x in splits.items():
    assert {s["patient"] for s in x["scenes"]} <= set(x["patients"])
with ThreadPoolExecutor(8) as pool:
    print("scenes checked:", sum(pool.map(check, [(n, s) for n, x in splits.items() for s in x["scenes"]])))


def counts(x):
    scenes, n = x["scenes"], len(x["scenes"])
    targets = [[s for s in c["screws"] if not s["ignore"]] for c in scenes]
    screws = [s for t in targets for s in t]
    pelvic = [s for s in screws if s["kind"] == "pelvic"]
    share = lambda k, m: f"{k} ({k / max(m, 1):.0%})"
    return {
        "patients": len(x["patients"]), "scenes": n, "images (4 styles)": 4 * n,
        "scenes without screw": share(sum(c["wanted_screws"] == 0 for c in scenes), n),
        "scenes with screws, none visible": sum(c["wanted_screws"] > 0 and not c["screws"] for c in scenes),
        "scenes with rods visible": share(sum(bool(c["rod_boxes"]) for c in scenes), n),
        "scenes with black border": share(sum(c["border"] for c in scenes), n),
        "pelvic screws": len(pelvic), "   in a parallel pair (second screw)": sum(s["parallel_pair"] for s in pelvic),
        "pedicle screws": len(screws) - len(pelvic),
        "both points visible, pelvic": share(sum(s["head_visible"] and s["tip_visible"] for s in pelvic), len(pelvic)),
        "used for angle error": share(sum(s["use_angle"] for s in screws), len(screws)),
        "ignore (almost hidden)": sum(s["ignore"] for c in scenes for s in c["screws"])}


table = {name: counts(x) for name, x in splits.items()}
record = json.loads((ROOT / "placement_log.json").read_text(encoding="utf-8"))
log = record["tries"]
for kind in ("pelvic", "parallel pelvic", "pedicle"):
    for name in splits:
        ok = [x[3] for x in log if x[0] == name and x[2] == kind]
        table[name][f"placement failed, {kind}"] = f"{ok.count(False)} of {len(ok)} ({ok.count(False) / max(len(ok), 1):.0%})"
for name, x in splits.items():
    table[name]["scenes moved to another patient"] = record["moved"][name]
    sides = [{s["side"] for s in c["screws"] if s["kind"] == "pelvic"} for c in x["scenes"]]
    print(name, "visible pelvic screws only left/only right/both:", *[sides.count(k) for k in ({"left"}, {"right"}, {"left", "right"})])
    assert len(list((ROOT / "images" / name).glob("*.png"))) == 4 * len(x["scenes"]) and len({s["scene"] for s in x["scenes"]}) == len(x["scenes"])
rows = list(table["train"])
print("\n".join(f"{r:40s}" + "".join(f"{str(table[n][r]):>18s}" for n in splits) for r in ["", *rows] if r))

rng = np.random.default_rng(5)
chosen = rng.choice(len(splits["train"]["scenes"]), 16, replace=False)
fig = plt.figure(figsize=(17, 23.5), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[17.8, 5.7])
for ax, i in zip(top.subplots(4, 4).flat, chosen):
    scene, style = splits["train"]["scenes"][i], str(rng.choice(STYLES))
    image = cv2.imread(str(ROOT / "images/train" / f"{scene['scene']}_{style}.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(ROOT / "masks/train" / f"{scene['scene']}.png"), cv2.IMREAD_UNCHANGED)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    for s in scene["screws"]:
        colour = "#ff5050" if s["ignore"] else COLOURS[s["kind"]]
        ax.contour(mask >> s["mask_bit"] & 1, levels=[0.5], colors=[colour], linewidths=0.7)
        x0, y0, x1, y1 = s["box"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colour, lw=1.3))
        for point, mark in (("head", "o"), ("tip", "x")):
            if s[f"{point}_visible"]:
                ax.plot(*s[point], mark, mfc="none", mec=colour, ms=8, mew=1.6)
    rods = f", {len(scene['rod_boxes'])} rod(s)" if scene["rod_boxes"] else ""
    ax.set_title(f"{scene['scene']}, {style}, {scene['angle_deg']:.0f} deg{rods}\n"
                 f"metal {scene['metal_mu']:.2f}/mm, blur {scene['blur_mm']:.1f} mm", fontsize=10)
    ax.set(xlim=(-0.5, 511.5), ylim=(511.5, -0.5))
    ax.axis("off")
top.suptitle("Random training images. Orange = pelvic, blue = pedicle, red = ignore, o = head point, x = tip point. "
             "Rods have no label.", fontsize=12)
ax = bottom.subplots()
ax.axis("off")
drawn = ax.table([[str(table[n][r]) for n in splits] for r in rows], rowLabels=rows, colLabels=list(splits),
                 loc="center", cellLoc="center", colWidths=[0.2] * 3)
drawn.auto_set_font_size(False)
drawn.set_fontsize(11)
drawn.scale(1, 1.55)
plt.savefig(OUT, dpi=85)
