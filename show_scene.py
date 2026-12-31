"""Step 4: pelvic and pedicle screws in one normal patient, 4 angles x 4 styles."""
import sys

import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from matplotlib.patches import Rectangle
from scipy.ndimage import map_coordinates

from drr import HALF_FIELD, load_ct, random_border, sacrum_view
from placement import LEFT_HIP, LUMBAR, RIGHT_HIP, SACRUM, Bones, place
from scene import render_scene, training_view

PATIENT, SEED = (sys.argv + ["0100", "4"][len(sys.argv) - 1:])[1:3]
BORDER_ANGLE = 60                   # this row shows a random black border
COLOURS = {"pelvic": "#ffb000", "pedicle": "#35c9ff"}
ct, mask_path = [hf_hub_download("MedOtter/CTPelvic1K", n, repo_type="dataset", local_dir="data/ct") for n in (
    f"CTPelvic1K_dataset6_data/dataset6_CLINIC_{PATIENT}_data.nii.gz",
    f"CTPelvic1K_dataset6_Anonymized_mask/dataset6_CLINIC_{PATIENT}_mask_4label.nii.gz")]
mu, spacing = load_ct(ct)
bones, view, rng = Bones(mask_path), sacrum_view(mask_path), np.random.default_rng(int(SEED))
screws, kinds, infos = [], [], []
for kind in ("pelvic", "pedicle"):
    for side in (-1, 1):
        z_max = view["isocentre"][2] + 0.9 * HALF_FIELD if kind == "pedicle" else np.inf
        screw, info = place(bones, kind, side, rng, screws, z_max)
        if screw is None:
            print("no place for", kind, side)
            continue
        screws.append(screw), kinds.append(f"{kind} {'left' if side < 0 else 'right'}"), infos.append(info)

# 1. Projections with labels
fig, axes = plt.subplots(4, 4, figsize=(17, 18), layout="constrained")
for row, angle in zip(axes, (0, 30, 60, 90)):
    shifted = training_view(view, screws, angle, rng)
    visible = random_border(rng, probability=1.0 if angle == BORDER_ANGLE else 0.0)
    images, labels, _ = render_scene(mu, spacing, screws, angle, shifted, visible)
    for ax, (style, img) in zip(row, images.items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{angle} deg, {style}", fontsize=11)
        ax.set(xlim=(-0.5, 511.5), ylim=(511.5, -0.5))
        ax.axis("off")
    for label, kind in zip(labels, kinds):          # labels only in the last column
        colour = COLOURS[kind.split()[0]]
        if label["box"]:
            x0, y0, x1, y1 = label["box"]
            row[3].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colour, lw=1.2,
                                       ls="--" if label["along_beam"] else "-"))
        for point, mark in (("head", "o"), ("tip", "x")):
            if label[f"{point}_visible"]:
                row[3].plot(*label[point], mark, mfc="none", mec=colour, ms=9, mew=1.8)
        print(angle, kind, {k: (np.round(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in label.items() if k != "mask"})
fig.suptitle(f"Patient {PATIENT}. Last column with labels: orange = pelvic, blue = pedicle, o = head point, "
             "x = tip point, dashed box = along the beam (no angle error)", fontsize=12)
plt.savefig("progress/04_scene.png", dpi=90)

# 2. CT slices along each screw, and across it at three depths
hu = (mu.cpu().numpy() / 0.02 - 1) * 1000
middle = (np.array(hu.shape) - 1) / 2
fig, axes = plt.subplots(len(screws), 5, figsize=(19, 4 * len(screws)), layout="constrained",
                         width_ratios=[2, 2, 1, 1, 1])


def show_slice(ax, origin, right, up, xs, ys):
    """CT slice through `origin`, spanned by two directions, with bone outlines."""
    points = origin + xs[None, :, None] * right + ys[:, None, None] * up
    i = np.moveaxis(points / spacing + middle, -1, 0)
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    ax.imshow(map_coordinates(hu, i, order=1, cval=-1000), cmap="gray", vmin=-200, vmax=1000, origin="lower", extent=extent)
    for labels, colour in (((SACRUM,), "#ff4fa3"), ((LEFT_HIP, RIGHT_HIP), "#7ee04a"), ((LUMBAR,), "#b48cff")):
        m = np.isin(map_coordinates(bones.mask, i, order=0), labels)
        if m.any():
            ax.contour(xs, ys, m, levels=[0.5], colors=[colour], linewidths=1)
    ax.axis("off")


for row, s, kind, info in zip(axes, screws, kinds, infos):
    a, colour = s.unit_axis, COLOURS[kind.split()[0]]
    p = np.cross(a, [0, 0, 1.0])
    p /= np.linalg.norm(p)
    q = np.cross(p, a)
    xs, ys = np.arange(-25, s.length + 25, 0.5), np.arange(-35, 35.5, 0.5)
    for ax, up, name in ((row[0], p, "slice along screw, seen from above"), (row[1], q, "slice along screw, seen from the side")):
        show_slice(ax, np.asarray(s.entry), a, up, xs, ys)
        for x, width, d in ((-s.head_len, s.head_len, s.head_d), (0, s.length, s.thread_d), (0, s.washer_len, s.washer_d)):
            if width and d:
                ax.add_patch(Rectangle((x, -d / 2), width, d, fill=False, ec=colour, lw=1.6))
        ax.set_title(name, fontsize=10)
    row[0].set_title(f"{kind}, {s.length:.0f} mm, {info['inside']:.1%} of shaft surface in bone\nslice along screw, seen from above", fontsize=10)
    for ax, part in zip(row[2:], (0.25, 0.5, 0.75)):
        c = np.arange(-20, 20.5, 0.5)
        show_slice(ax, np.asarray(s.entry) + part * s.length * a, p, q, c, c)
        ax.add_patch(plt.Circle((0, 0), s.thread_d / 2, fill=False, ec=colour, lw=1.8))
        ax.set_title(f"across, {part * s.length:.0f} mm deep", fontsize=10)
fig.suptitle("Outlines: green = ilium, pink = sacrum, violet = lumbar spine", fontsize=12)
plt.savefig("progress/04b_inside_bone.png", dpi=85)
