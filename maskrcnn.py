"""Step 8: Mask R-CNN (torchvision, ResNet50-FPN, COCO weights) as a comparison with YOLOv8n-pose.

Run: python maskrcnn.py --pilot      3 epochs on `processed`, time per run, validation images only
     python maskrcnn.py              4 styles, baseline, seed 0; each model tested on all 4 styles
Finished runs are skipped. Images, geometric augmentation and scoring are the same as for YOLO.

The screw angle is the main axis of the mask. A mask CANNOT TELL HEAD FROM TIP: the two end points
are in arbitrary order, so head error, tip error and swaps are not reported.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from evaluate import CONF, KINDS, score

STYLES = ("raw", "processed", "max", "average")
SIZE = 512
EPOCHS = 24                         # fixed before the first run: twice the usual COCO schedule
PILOT_EPOCHS = 3
BATCH, LR, MOMENTUM, WEIGHT_DECAY = 4, 0.005, 0.9, 0.0005   # torchvision reference: 0.02 for 16 images
WARMUP = 300                        # iterations
LR_STEPS = (2 / 3, 8 / 9)           # learning rate / 10 after these parts of the training
NO_HEAD_TIP = ("head error median [mm]", "head error 90% [mm]", "tip error median [mm]", "tip error 90% [mm]",
               "head/tip swapped")


def load_scenes(split):
    return json.loads(Path("dataset", f"{split}.json").read_text(encoding="utf-8"))["scenes"]


def load_image(split, scene, style):
    return cv2.imread(f"dataset/images/{split}/{scene['scene']}_{style}.png", cv2.IMREAD_GRAYSCALE)


def build(pretrained=True):
    model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
                                  weights_backbone=None, min_size=SIZE, max_size=SIZE, box_score_thresh=0.001)
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.mask_predictor = MaskRCNNPredictor(heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return model.cuda()


def to_tensor(image):
    return torch.from_numpy(image).cuda().float().div(255).expand(3, -1, -1)


def augment(image, masks, rng):
    """Flips 50 %, shift 10 %, scale 20 %, as in train.py. The new area is gray 114, as in YOLO."""
    s = rng.uniform(0.8, 1.2)
    middle = (SIZE - 1) / 2
    shift = rng.uniform(-0.1, 0.1, 2) * SIZE
    sx, sy = s * rng.choice([-1, 1]), s * rng.choice([-1, 1])
    m = np.array([[sx, 0, middle - sx * middle + shift[0]], [0, sy, middle - sy * middle + shift[1]]])
    image = cv2.warpAffine(image, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=114)
    new = [cv2.warpAffine(x, m, (SIZE, SIZE), flags=cv2.INTER_NEAREST) for x in masks]
    return image, [n for n, old in zip(new, masks) if n.sum() > 0.1 * s * s * old.sum()]


def target(masks):
    boxes = []
    for m in masks:
        rows, cols = np.nonzero(m)
        boxes.append([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4).cuda(),
            "labels": torch.ones(len(masks), dtype=torch.int64).cuda(),
            "masks": torch.from_numpy(np.stack(masks) if masks else np.zeros((0, SIZE, SIZE), np.uint8)).cuda()}


def main_axis(mask):
    """End points (x, y) of a mask along its main axis, in arbitrary order (not head and tip)."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 3:
        return np.zeros((2, 2))
    p = np.stack([cols, rows], 1).astype(float)
    centre = p.mean(0)
    axis = np.linalg.eigh(np.cov((p - centre).T))[1][:, 1]
    along = (p - centre) @ axis
    return centre + np.array([along.min(), along.max()])[:, None] * axis


@torch.no_grad()
def predict(model, split, scenes, style, load=load_image):
    """Same format as evaluate.predict; `load` reads one image. Masks are only needed above the confidence limit."""
    model.eval()
    out = []
    for i in range(0, len(scenes), 8):
        with torch.autocast("cuda"):
            results = model([to_tensor(load(split, s, style)) for s in scenes[i:i + 8]])
        for r in results:
            scores = r["scores"].float().cpu().numpy()          # already sorted
            points = np.zeros((len(scores), 2, 2))
            for k in np.flatnonzero(scores >= CONF):
                points[k] = main_axis((r["masks"][k, 0] > 0.5).cpu().numpy())
            out.append({"box": r["boxes"].float().cpu().numpy(), "score": scores, "points": points})
    return out


def measure(model, split, scenes, style):
    result = score(scenes, predict(model, split, scenes, style))
    for kind in KINDS:
        for name in NO_HEAD_TIP:
            result[kind][name] = None
    return result


def train(style, seed, epochs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes, val = load_scenes("train"), load_scenes("val")
    images, bits, use = [], [], []
    for s in scenes:                    # everything in memory (8 bit, about 600 MB)
        images.append(load_image("train", s, style))
        bits.append(cv2.imread(f"dataset/masks/train/{s['scene']}.png", cv2.IMREAD_UNCHANGED))
        use.append([x["mask_bit"] for x in s["screws"] if not x["ignore"]])     # as for YOLO
    model = build()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    per_epoch = len(scenes) // BATCH
    total = per_epoch * epochs
    factor = lambda i: min(1, (i + 1) / WARMUP) * 0.1 ** sum(i >= round(p * total) for p in LR_STEPS)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler("cuda")
    curve, start = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses, begin = rng.permutation(len(scenes)), [], time.time()
        for i in range(per_epoch):
            batch = []
            for j in order[i * BATCH:(i + 1) * BATCH]:
                batch.append(augment(images[j], [(bits[j] >> k) & 1 for k in use[j]], rng))
            with torch.autocast("cuda"):
                loss = sum(model([to_tensor(x) for x, _ in batch], [target(m) for _, m in batch]).values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.detach())
        mean = float(torch.stack(losses).mean())
        if not math.isfinite(mean):
            raise RuntimeError(f"loss is {mean} in epoch {epoch}")
        seconds = time.time() - begin
        row = {"epoch": epoch, "loss": mean, "train seconds": seconds}
        if epoch % 3 == 0 or epoch == epochs:       # only to look at, never used to choose a checkpoint
            r = measure(model, "val", val, style)["all"]
            row |= {"val mAP50-95": r["mAP50-95"], "val angle below 5 deg": r["angle below 5 deg"]}
        curve.append(row)
        print(style, {k: round(v, 3) for k, v in row.items()}, flush=True)
        (folder / "curve.json").write_text(json.dumps(curve, indent=1), encoding="utf-8")
    torch.save(model.state_dict(), folder / "last.pt")
    (folder / "minutes.txt").write_text(f"{(time.time() - start) / 60:.2f}\n")
    return curve


def test(style, folder):
    model = build(pretrained=False)
    model.load_state_dict(torch.load(folder / "last.pt", weights_only=True))
    scenes = load_scenes("test")
    result = {t: measure(model, "test", scenes, t) for t in STYLES}
    new = Path(f"results/maskrcnn_{style}_baseline_seed0.tmp")
    new.write_text(json.dumps(result, indent=1), encoding="utf-8")
    new.replace(new.with_suffix(".json"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--pilot", action="store_true")
    a.add_argument("--style", choices=STYLES, help="one run (used internally)")
    a = a.parse_args()
    if sys.platform == "win32":             # no standby while this program runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if a.pilot:
        begin = time.time()
        curve = train("processed", 0, PILOT_EPOCHS, Path("runs/maskrcnn_pilot"))
        epoch = np.mean([c["train seconds"] for c in curve[1:]])
        extra = time.time() - begin - sum(c["train seconds"] for c in curve)     # loading and one validation
        minutes = (EPOCHS * epoch + EPOCHS / 3 * extra + 5 * extra) / 60         # upper estimate, with the test
        print(f"PILOT: {epoch:.0f} s per epoch; {minutes:.0f} min per run of {EPOCHS} epochs, "
              f"{4 * minutes / 60:.2f} h for 4 styles; GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    elif a.style:
        folder = Path(f"runs/maskrcnn_{a.style}_baseline_seed0")
        if not (folder / "minutes.txt").exists():
            train(a.style, 0, EPOCHS, folder)
        test(a.style, folder)
    else:
        for style in STYLES:
            if not Path(f"results/maskrcnn_{style}_baseline_seed0.json").exists():
                subprocess.run([sys.executable, __file__, "--style", style], check=True)
                print(f"RUN COMPLETE: {style}", flush=True)
