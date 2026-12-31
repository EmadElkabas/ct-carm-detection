"""Live window of the running training. Run: python live_view.py   (closing it does not stop the training)

It only reads runs/<name>/results.csv and always follows the newest run.
"""
import sys
import time
from pathlib import Path

import numpy as np

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
PANELS = [("Validation mAP50-95", ("metrics/mAP50-95(B)", "box"), ("metrics/mAP50-95(P)", "head and tip")),
          ("Box loss", ("train/box_loss", "training"), ("val/box_loss", "validation")),
          ("Point loss", ("train/pose_loss", "training"), ("val/pose_loss", "validation"))]


def planned_epochs(run):
    for line in (run / "args.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("epochs:"):
            return int(line.split(":")[1])
    return 0


def update(fig, axes):
    files = sorted(Path("runs").glob("*/results.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        fig.suptitle("Waiting for the first epoch ...")
        return
    run = files[-1].parent
    t = np.atleast_1d(np.genfromtxt(files[-1], delimiter=",", names=True, deletechars=""))
    epoch, total = t["epoch"], planned_epochs(run)
    for ax, (title, *lines) in zip(axes, PANELS):
        ax.clear()
        for (name, label), colour in zip(lines, (BLUE, ORANGE)):
            ax.plot(epoch, t[name], color=colour, lw=2, marker="o" if len(t) < 3 else None, label=f"{label}: {t[name][-1]:.3f}")
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch", color=GREY)
        ax.set_xlim(0, max(total, 2))
        ax.set_ylim(0, 1 if "mAP" in title else np.percentile(np.r_[[t[n] for n, _ in lines]], 97) * 1.1)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False)
    done, seconds = int(epoch[-1]), t["time"][-1]
    if (run / "minutes.txt").exists():
        state = f"finished in {(run / 'minutes.txt').read_text().strip()} min, waiting for the next run"
    else:
        state = f"about {(total - done) * seconds / done / 60:.0f} min left"
    ready = len(list(Path("results").glob("*_seed*.json")))
    fig.suptitle(f"{run.name}: epoch {done} of {total}, {state}   |   experiment: {ready} of 24 runs tested   |   "
                 f"updated {time.strftime('%H:%M:%S')}", fontsize=12)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg" if len(sys.argv) > 1 else "TkAgg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    if len(sys.argv) > 1:           # save one picture instead of opening a window
        update(fig, axes)
        fig.savefig(sys.argv[1], dpi=80)
        sys.exit()
    plt.show(block=False)
    while plt.fignum_exists(fig.number):
        try:
            update(fig, axes)
        except (OSError, ValueError, IndexError):
            pass                    # the file is being written: try again
        fig.canvas.draw_idle()
        fig.canvas.start_event_loop(5)
