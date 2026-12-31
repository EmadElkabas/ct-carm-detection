"""Step 6a: write YOLO pose labels, image lists and one data file per style."""
import json
from pathlib import Path

ROOT = Path("dataset").resolve()
STYLES = ("raw", "processed", "max", "average")
SIZE = 512
# Keypoint tolerance (OKS sigma). The default 0.5 hardly punishes errors of several mm.
# 0.05 is similar to the shoulder and elbow values of COCO. Fixed before training.
SIGMA = 0.05

for split in ("train", "val", "test"):
    scenes = json.loads((ROOT / f"{split}.json").read_text(encoding="utf-8"))["scenes"]
    (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        lines = []
        for s in scene["screws"]:
            if s["ignore"]:                 # YOLO has no "ignore" label
                continue
            x0, y0, x1, y1 = s["box"][0], s["box"][1], s["box"][2] + 1, s["box"][3] + 1
            values = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
            line = ["0"] + [f"{v / SIZE:.6f}" for v in values]
            for point in ("head", "tip"):
                x, y = [min(max((v + 0.5) / SIZE, 0), 1) for v in s[point]]
                line += [f"{x:.6f}", f"{y:.6f}", "2"] if s[f"{point}_visible"] else ["0", "0", "0"]
            lines.append(" ".join(line))
        for style in STYLES:
            (ROOT / "labels" / split / f"{scene['scene']}_{style}.txt").write_text("\n".join(lines), encoding="utf-8")
    for style in STYLES:
        paths = [(ROOT / "images" / split / f"{s['scene']}_{style}.png").as_posix() for s in scenes]
        (ROOT / f"{split}_{style}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
for style in STYLES:
    (ROOT / f"{style}.yaml").write_text(
        f"path: {ROOT.as_posix()}\ntrain: train_{style}.txt\nval: val_{style}.txt\ntest: test_{style}.txt\n"
        f"names: {{0: screw}}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nkpt_names: {{0: [head, tip]}}\n"
        f"kpt_oks_sigmas: [{SIGMA}, {SIGMA}]\n", encoding="utf-8")
print("written:", ROOT)
