"""Step 2: lumbar spine, sacrum and ilium masks on normal CTs, in 3D and projected."""
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from matplotlib.lines import Line2D

from drr import four_styles, load_ct, project, sacrum_view

REPO = "MedOtter/CTPelvic1K"
PATIENTS = ["0012", "0034", "0045"]             # normal CTs only, never dataset7
BONES = {4: ("lumbar spine", "#ffb000"), 1: ("sacrum", "#ff4fa3"),
         2: ("left ilium (hip bone)", "#35c9ff"), 3: ("right ilium (hip bone)", "#7ee04a")}


def draw_masks(ax, masks, **kw):
    for label, m in masks.items():
        if m.any():
            ax.contourf(m, levels=[0.5, 2], colors=[BONES[label][1]], alpha=0.18, **kw)
            ax.contour(m, levels=[0.5], colors=[BONES[label][1]], linewidths=1.3, **kw)


fig, axes = plt.subplots(len(PATIENTS), 5, figsize=(21, 13.8), layout="constrained")
for row, patient in zip(axes, PATIENTS):
    ct, mask_path = [hf_hub_download(REPO, name, repo_type="dataset", local_dir="data/ct") for name in (
        f"CTPelvic1K_dataset6_data/dataset6_CLINIC_{patient}_data.nii.gz",
        f"CTPelvic1K_dataset6_Anonymized_mask/dataset6_CLINIC_{patient}_mask_4label.nii.gz")]
    mu, spacing = load_ct(ct)
    mask = np.asarray(nib.as_closest_canonical(nib.load(mask_path)).dataobj).astype(np.uint8)
    view = sacrum_view(mask_path)
    images = {a: four_styles(mu, spacing, a, **view)["line integral (processed)"] for a in (0, 90)}
    hu = (mu.cpu().numpy() / 0.02 - 1) * 1000
    del mu
    projected = {a: {} for a in images}
    for label in BONES:
        volume = torch.from_numpy((mask == label).astype(np.float32)).cuda()
        for a in images:
            projected[a][label] = (project(volume, spacing, a, **view)[1] > 0.5).astype(float)
        del volume

    for ax, a, overlay, title in [(row[0], 0, False, "front"), (row[1], 0, True, "front + masks"),
                                  (row[2], 90, True, "side + masks")]:
        ax.imshow(images[a], cmap="gray", vmin=0, vmax=160)
        if overlay:
            draw_masks(ax, projected[a])
        ax.set_title(f"patient {patient}: {title}")
    # CT slices: 25 mm below the upper end of the sacrum, and through the sacrum centre
    sacrum = np.argwhere(mask == 1)
    k = int(sacrum[:, 2].max() - 25 / spacing[2])
    j = int(sacrum[sacrum[:, 2] == k][:, 1].mean())
    x, y, z = [np.array([-0.5, n - 0.5]) * s for n, s in zip(mask.shape, spacing)]
    for ax, cut, ext, title in [
            (row[3], np.s_[:, :, k], (*x, *y), "CT slice, axial (front is up)"),
            (row[4], np.s_[:, j, :], (*x, *z), "CT slice, coronal")]:
        ax.imshow(hu[cut].T, cmap="gray", vmin=-200, vmax=1000, origin="lower", extent=ext)
        draw_masks(ax, {b: (mask[cut].T == b).astype(float) for b in BONES}, extent=ext)
        ax.set_title(title)
for ax in axes.flat:
    ax.axis("off")
fig.legend(handles=[Line2D([], [], color=c, lw=4, label=n) for n, c in BONES.values()],
           loc="outside lower center", ncol=4, fontsize=13, frameon=False)
plt.savefig("progress/02_spine_mask.png", dpi=95)
