"""Step 6b: train one YOLOv8n-pose model for one image style.

Example: python train.py processed baseline --seed 0 --epochs 100
The settings below are the same for all runs; only style, method and seed change.
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils import loss

SETTINGS = dict(
    model="yolov8n-pose.pt", imgsz=512, batch=32, optimizer="AdamW", lr0=0.002, momentum=0.9, weight_decay=0.0005,
    warmup_epochs=3, patience=0, deterministic=True, amp=True, plots=False,
    workers=0, cache="ram",                                 # saves memory on Windows
    # Geometry only. No rotation: it would make the boxes too large (the views vary already).
    fliplr=0.5, flipud=0.5, translate=0.1, scale=0.2, degrees=0.0, shear=0.0, perspective=0.0,
    mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
LOOSE_SIGMA = 0.5                   # see combined_point_loss
KEEP_EPOCHS = (1, 5, 15)            # saved for progress/06_learning.png


def combined_point_loss(self, pred_kpts, gt_kpts, kpt_mask, area):
    """Average of the usual point loss with a strict (data file: 0.05) and a loose tolerance.

    Strict alone gives no gradient when a point lies at the wrong end of a long screw (pilot 1:
    both points at one end in 41 % of the pelvic screws). Loose alone hardly corrects errors of mm.
    """
    d = (pred_kpts[..., :2] - gt_kpts[..., :2]).pow(2).sum(-1)
    factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
    total = 0
    for sigma in (self.sigmas, torch.full_like(self.sigmas, LOOSE_SIGMA)):
        e = d / ((2 * sigma).pow(2) * (area + 1e-9) * 2)
        total = total + (factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean() / 2
    return total


loss.KeypointLoss.forward = combined_point_loss


class RandomContrast:
    """Random gamma, contrast, brightness and noise. Never inverted; black borders stay black."""

    def __call__(self, labels):
        image = labels["img"]
        x = image[..., 0].astype(np.float32) / 255
        if np.random.rand() < 0.8:
            x = x ** np.exp(np.random.uniform(-0.5, 0.5))                   # gamma 0.6-1.65
        if np.random.rand() < 0.8:
            x = (x - x.mean()) * np.random.uniform(0.6, 1.5) + x.mean()     # contrast
        if np.random.rand() < 0.8:
            x = x + np.random.uniform(-0.15, 0.15)                          # brightness
        if np.random.rand() < 0.5:
            x = x + np.random.normal(0, np.random.uniform(0, 0.04), x.shape)
        x = np.clip(x * 255, 0, 255).astype(np.uint8)
        labels["img"] = np.repeat(np.where(image[..., 0] == 0, 0, x)[..., None], image.shape[2], axis=2)
        return labels


class Trainer(PoseTrainer):
    method = "baseline"

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train" and self.method == "contrast":
            dataset.transforms.insert(0, RandomContrast())
        return dataset


def keep_checkpoint(trainer):
    if trainer.epoch + 1 in KEEP_EPOCHS:
        shutil.copy(trainer.last, trainer.wdir / f"epoch{trainer.epoch + 1}.pt")


def train(style, method, seed, epochs, name=None, **changes):
    name = name or f"{style}_{method}_seed{seed}"
    trainer = Trainer(overrides={**SETTINGS, "data": str(Path("dataset", f"{style}.yaml").resolve()), "epochs": epochs,
                                 "seed": seed, "project": str(Path("runs").resolve()), "name": name, "exist_ok": True,
                                 **changes})
    trainer.method = method
    trainer.add_callback("on_model_save", keep_checkpoint)
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    (Path(trainer.save_dir) / "minutes.txt").write_text(f"{minutes:.2f}\n")
    print(f"finished {name}: {minutes:.1f} min")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("style", choices=["raw", "processed", "max", "average"])
    a.add_argument("method", choices=["baseline", "contrast"])
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, required=True)
    a.add_argument("--name")
    a = a.parse_args()
    train(a.style, a.method, a.seed, a.epochs, a.name)
