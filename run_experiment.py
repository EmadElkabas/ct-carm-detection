"""Step 7: 4 styles x 2 methods x 3 seeds, each model tested on all 4 styles (simulated test set).

Run: python run_experiment.py --epochs N      finished runs are skipped, so it can be restarted.
Only simulated images are used. The last checkpoint is tested (no choice by validation score).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from show_matrix import METHODS, STYLES, draw

SEEDS = (0, 1, 2)


def test(name):
    """Test one model on the simulated test images of all styles."""
    from ultralytics import YOLO
    from evaluate import predict, score
    scenes = json.loads(Path("dataset/test.json").read_text(encoding="utf-8"))["scenes"]
    model = YOLO(f"runs/{name}/weights/last.pt")
    result = {style: score(scenes, predict(model, [Path("dataset/images/test", f"{s['scene']}_{style}.png") for s in scenes]))
              for style in STYLES}
    new = Path(f"results/{name}.tmp")
    new.write_text(json.dumps(result, indent=1), encoding="utf-8")
    new.replace(f"results/{name}.json")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int)
    a.add_argument("--test")
    a = a.parse_args()
    Path("results").mkdir(exist_ok=True)
    if a.test:
        test(a.test)
        sys.exit()
    fixed = Path("results/epochs.txt")      # the same number for all runs, also after a restart
    if fixed.exists() and int(fixed.read_text()) != a.epochs:
        sys.exit(f"The experiment was started with {fixed.read_text()} epochs")
    fixed.write_text(str(a.epochs))
    if sys.platform == "win32":             # no standby while this program runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for seed in SEEDS:
        for method in METHODS:
            for style in STYLES:
                name = f"{style}_{method}_seed{seed}"
                if Path(f"results/{name}.json").exists():
                    continue
                with open(f"results/{name}.log", "w", encoding="utf-8") as log:
                    for command in (["train.py", style, method, "--seed", str(seed), "--epochs", str(a.epochs)],
                                    ["run_experiment.py", "--test", name]):
                        if command[0] == "train.py" and Path(f"runs/{name}/minutes.txt").exists():
                            continue
                        subprocess.run([sys.executable, *command], stdout=log, stderr=subprocess.STDOUT, check=True)
                r = json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))[style]["pelvic"]
                print(f"{name}: {Path(f'runs/{name}/minutes.txt').read_text().strip()} min, own style, pelvic: mAP50-95 "
                      f"{r['mAP50-95']:.3f}, same end {r['both points at one end']:.1%}, angle < 5 deg "
                      f"{r['angle below 5 deg']:.1%}", flush=True)
        draw()
        print(f"SEED {seed} COMPLETE: progress/07_matrix.png updated", flush=True)
