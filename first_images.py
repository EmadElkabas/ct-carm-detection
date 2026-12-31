"""Step 1: show one normal CT and one CT with real metal in four image styles."""
from pathlib import Path

import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download, list_repo_files
from drr import four_styles, load_ct

REPO = "MedOtter/CTPelvic1K"
files = [f for f in list_repo_files(REPO, repo_type="dataset")
         if f.endswith(".nii.gz") and "mask" not in f.lower()]
normal = sorted(f for f in files if "dataset6" in f)
metal = sorted(f for f in files if "dataset7" in f)
print("normal scans:", len(normal), "| scans with real metal:", len(metal))

rows = [("no metal", normal[0], 0), ("no metal", normal[0], 90),
        ("real metal", metal[0], 0), ("real metal", metal[0], 90)]
fig, axes = plt.subplots(4, 4, figsize=(15, 15))
for row, (title, name, angle) in zip(axes, rows):
    path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="data/ct")
    mu, spacing = load_ct(path)
    print(title, "| angle:", angle, "| size:", tuple(mu.shape), "| voxel [mm]:", spacing.round(2))
    for ax, (style, img) in zip(row, four_styles(mu, spacing, angle).items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{title}, {angle} deg\n{style}", fontsize=9)
        ax.axis("off")
plt.tight_layout()
Path("progress").mkdir(exist_ok=True)
plt.savefig("progress/01_four_styles.png", dpi=110)
plt.show()
