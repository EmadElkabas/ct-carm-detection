"""Step 7: heatmaps (trained on x tested on) and the complete table of all measures."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

STYLES, METHODS = ("raw", "processed", "max", "average"), ("baseline", "contrast")
KINDS = ("all", "pelvic", "pedicle")
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0f3a78"])
COLUMNS = ["screws", "mAP50", "mAP50-95", "recall", "false per image", "false on rods", "head error median [mm]",
           "head error 90% [mm]", "tip error median [mm]", "tip error 90% [mm]", "angle targets", "angle below 5 deg",
           "angle error median [deg]", "angle error 90% [deg]", "head/tip swapped", "both points at one end"]


def draw(folder="results", out="progress"):
    """Use all seeds for which both methods and all styles are finished."""
    folder, out = Path(folder), Path(out)
    load = lambda s, m, k: json.loads((folder / f"{s}_{m}_seed{k}.json").read_text(encoding="utf-8"))
    seeds = [k for k in range(3) if all((folder / f"{s}_{m}_seed{k}.json").exists() for s in STYLES for m in METHODS)]
    if not seeds:
        print("no complete seed yet")
        return
    data = {(s, m, k): load(s, m, k) for s in STYLES for m in METHODS for k in seeds}

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 11.5), layout="constrained")
    measures = [("mAP50-95", "Box mAP50-95", 1), ("angle below 5 deg", "Screws with angle error below 5 deg [%]", 100),
                ("both points at one end", "Both points at the same end [%]", 100)]
    for row, method in zip(axes, METHODS):
        for ax, (key, title, factor) in zip(row, measures):
            v = np.array([[[data[s, method, k][t]["all"][key] for k in seeds] for t in STYLES] for s in STYLES], float) * factor
            mean, top = np.nanmean(v, 2) if not np.isnan(v).all() else v[..., 0], factor
            ax.imshow(np.nan_to_num(mean), cmap=BLUES, vmin=0, vmax=top)
            for i in range(4):
                for j in range(4):
                    text = "-" if np.isnan(mean[i, j]) else f"{mean[i, j]:.2f}" if factor == 1 else f"{mean[i, j]:.0f}"
                    if len(seeds) > 1 and text != "-":
                        text += f"\n±{np.nanstd(v[i, j], ddof=1):.{2 if factor == 1 else 0}f}"
                    ax.text(j, i, text, ha="center", va="center", fontsize=13,
                            color="white" if mean[i, j] > 0.55 * top else "#191919")
            ax.set_xticks(range(4), STYLES)
            ax.set_yticks(range(4), STYLES)
            ax.set_xlabel("tested on", color="#666666")
            ax.set_ylabel("trained on", color="#666666")
            ax.set_title(f"{method}: {title}", loc="left", fontsize=12)
            ax.set_xticks(np.arange(-0.5, 4), minor=True)
            ax.set_yticks(np.arange(-0.5, 4), minor=True)
            ax.grid(which="minor", color="white", lw=2)
            ax.tick_params(which="both", length=0)
            ax.spines[:].set_visible(False)
    fig.suptitle(f"Simulated test set, all screws, {len(seeds)} seed(s)" + (": mean ± standard deviation" if len(seeds) > 1 else "")
                 + ". Angle: missed screws and same-end failures count as failed. Same end: of the detected screws.", fontsize=12)
    plt.savefig(out / "07_matrix.png", dpi=90)
    plt.close(fig)

    with open(out / "07_table.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        table.writerow(["trained on", "method", "seed", "tested on", "screw type", *COLUMNS])
        for (s, m, k), r in data.items():
            for t in STYLES:
                for kind in KINDS:
                    table.writerow([s, m, k, t, kind, *[round(r[t][kind][c], 4) for c in COLUMNS]])

    print(f"seeds {seeds}, means. median / worst 10% (90th percentile)")
    print(f"{'method':9s}{'train':>10s}{'test':>10s}{'type':>8s} |  mAP50-95 recall  FP/img | head mm      tip mm       angle deg   | <5 deg  same end  swapped")
    for m in METHODS:
        for s in STYLES:
            for t in STYLES:
                for kind in KINDS[1:]:
                    g = lambda c: float(np.mean([data[s, m, k][t][kind][c] for k in seeds]))
                    pair = lambda c, u: f"{g(f'{c} median [{u}]'):5.1f} /{g(f'{c} 90% [{u}]'):5.1f}"
                    print(f"{m:9s}{s:>10s}{t:>10s}{kind:>8s} |  {g('mAP50-95'):7.3f}{g('recall'):8.2f}{g('false per image'):8.2f} | "
                          f"{pair('head error', 'mm')} {pair('tip error', 'mm')} {pair('angle error', 'deg')} | "
                          f"{g('angle below 5 deg'):6.0%} {g('both points at one end'):8.0%} {g('head/tip swapped'):8.0%}")


if __name__ == "__main__":
    draw()
