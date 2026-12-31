"""Step 1b: contact sheet of all real-metal CTs (front and side, two styles)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download

from drr import four_styles, load_ct

STYLES = ["maximum intensity", "line integral (processed)"]
PIX_MM = 1.2                        # wide overview: about 37 cm field at the isocentre

root = Path(snapshot_download("MedOtter/CTPelvic1K", repo_type="dataset", local_dir="data/ct",
                              allow_patterns="CTPelvic1K_dataset7_data/*"))
paths = sorted((root / "CTPelvic1K_dataset7_data").glob("*.nii.gz"))


def render(path):
    mu, spacing = load_ct(path)
    return [(angle, style, img) for angle in (0, 90)
            for style, img in four_styles(mu, spacing, angle, pix_mm=PIX_MM).items()
            if style in STYLES]


# Two CTs per row, four images each.
fig, axes = plt.subplots((len(paths) + 1) // 2, 8, figsize=(24, 22))
for ax in axes.flat:
    ax.axis("off")
with ThreadPoolExecutor(2) as pool:        # 2 at a time: fits 8 GB GPU memory
    for i, (path, images) in enumerate(zip(paths, pool.map(render, paths))):
        number = path.name.split("metal_")[1][:4]
        for ax, (angle, style, img) in zip(axes[i // 2, i % 2 * 4:], images):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"metal {number}, {'front' if angle == 0 else 'side'}\n"
                         f"{style.replace('line integral ', '')}", fontsize=10)
        print("done:", number)
plt.tight_layout()
Path("progress").mkdir(exist_ok=True)
plt.savefig("progress/01b_all_metal.png", dpi=100)
