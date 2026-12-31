"""Evaluate one model on simulated images: detection, point, angle and swap errors.

Example: python evaluate.py runs/pilot/weights/last.pt processed val
Pelvic and pedicle screws are reported separately, although the model knows one class. For one
type, the other type and `ignore` screws count neither as target nor as false detection.
"angle below 5 deg" is the share of ALL screws with a defined angle: missed screws and screws with
both points at one end count as failed.
"""
import json
import sys
from pathlib import Path

import numpy as np

CONF = 0.25                         # for recall, false detections and point errors
MATCH_IOU = 0.5
MM_PER_PX = 160 / 512               # at the isocentre
KINDS = ("all", "pelvic", "pedicle")


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.clip(high - low, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return both / np.maximum(area(a)[:, None] + area(b)[None] - both, 1e-9)


def match(boxes, targets, neutral, threshold):
    """Best confidence first. Returns per prediction: target number, -1 = false, -2 = neutral."""
    overlap, other = iou(boxes, targets), iou(boxes, neutral)
    result, free = np.full(len(boxes), -1), np.ones(len(targets), bool)
    for i in range(len(boxes)):
        good = np.where(free, overlap[i], 0) if len(targets) else np.zeros(0)
        if len(good) and good.max() >= threshold:
            result[i] = good.argmax()
            free[result[i]] = False
        elif len(neutral) and other[i].max() >= threshold:
            result[i] = -2
    return result


def average_precision(scores, correct, n_targets):
    if n_targets == 0:
        return np.nan
    order = np.argsort(-np.asarray(scores), kind="stable")
    correct = np.asarray(correct, bool)[order]
    tp = np.cumsum(correct)
    recall, precision = tp / n_targets, tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([precision[recall >= r][0] if (recall >= r).any() else 0 for r in np.linspace(0, 1, 101)]))


def predict(model, paths):
    """List of {"box", "score", "points"} per image; positions as in the labels (pixel centres)."""
    out = []
    for i in range(0, len(paths), 32):
        for r in model.predict([str(p) for p in paths[i:i + 32]], imgsz=512, conf=0.001, iou=0.7, verbose=False, device=0):
            order = np.argsort(-r.boxes.conf.cpu().numpy(), kind="stable")
            points = r.keypoints.xy.cpu().numpy() if len(order) else np.zeros((0, 2, 2))
            out.append({"box": r.boxes.xyxy.cpu().numpy()[order], "score": r.boxes.conf.cpu().numpy()[order],
                        "points": points[order] - 0.5})
    return out


def score(scenes, predictions):
    """Return all measures for all, pelvic and pedicle screws."""
    result = {}
    for kind in KINDS:
        thresholds = np.arange(0.5, 0.96, 0.05)
        scores, correct = [[] for _ in thresholds], [[] for _ in thresholds]
        n, found, false, on_rod, wanted, good_angle = 0, 0, 0, 0, 0, 0
        head, tip, angle, swapped, same_end = [], [], [], [], []
        for scene, p in zip(scenes, predictions):
            is_target = [not s["ignore"] and kind in ("all", s["kind"]) for s in scene["screws"]]
            boxes = [np.add(s["box"], [0, 0, 1, 1]) for s in scene["screws"]]
            targets = [s for s, t in zip(scene["screws"], is_target) if t]
            t_box = [b for b, t in zip(boxes, is_target) if t]
            neutral = [b for b, t in zip(boxes, is_target) if not t]
            n += len(targets)
            wanted += sum(s["use_angle"] for s in targets)
            for k, threshold in enumerate(thresholds):
                m = match(p["box"], t_box, neutral, threshold)
                scores[k] += list(p["score"][m != -2])
                correct[k] += list(m[m != -2] >= 0)
            sure = p["score"] >= CONF
            m = match(p["box"][sure], t_box, neutral, MATCH_IOU)
            found += (m >= 0).sum()
            false += (m == -1).sum()
            if scene["rod_boxes"] and (m == -1).any():
                on_rod += (iou(p["box"][sure][m == -1], scene["rod_boxes"]).max(1) >= 0.3).sum()
            for points, i in zip(p["points"][sure], m):
                if i < 0:
                    continue
                s = targets[i]
                true = np.array([s["head"], s["tip"]])
                error = np.linalg.norm(points - true, axis=1) * MM_PER_PX
                if s["head_visible"]:
                    head.append(error[0])
                if s["tip_visible"]:
                    tip.append(error[1])
                if s["use_angle"]:
                    a, b = points[1] - points[0], true[1] - true[0]
                    cosine = abs(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
                    angle.append(np.degrees(np.arccos(min(cosine, 1))))         # direction of the line, 0-90
                    crossed = np.linalg.norm(points[::-1] - true, axis=1).sum()
                    same_end.append(np.linalg.norm(a) < 0.5 * np.linalg.norm(b))
                    good_angle += bool(angle[-1] < 5 and not same_end[-1])
                    swapped.append(not same_end[-1] and crossed * MM_PER_PX < error.sum())
        ap = [average_precision(s, c, n) for s, c in zip(scores, correct)]
        middle = lambda x: float(np.median(x)) if len(x) else np.nan
        p90 = lambda x: float(np.percentile(x, 90)) if len(x) else np.nan
        result[kind] = {
            "screws": n, "mAP50": ap[0], "mAP50-95": float(np.mean(ap)), "recall": found / max(n, 1),
            "false per image": false / len(scenes), "false on rods": int(on_rod),
            "head error median [mm]": middle(head), "head error 90% [mm]": p90(head),
            "tip error median [mm]": middle(tip), "tip error 90% [mm]": p90(tip),
            "angle error median [deg]": middle(angle), "angle error 90% [deg]": p90(angle),
            "angle targets": wanted, "angle below 5 deg": good_angle / max(wanted, 1), "angle measured on": len(angle), "head/tip swapped": float(np.mean(swapped)) if swapped else np.nan,
            "both points at one end": float(np.mean(same_end)) if same_end else np.nan}
    return result


def show(result):
    print(f"{'':28s}" + "".join(f"{k:>10s}" for k in result))
    for name in result["all"]:
        print(f"{name:28s}" + "".join(f"{v[name]:>10d}" if isinstance(v[name], int) else f"{v[name]:>10.3f}" for v in result.values()))


if __name__ == "__main__":
    from ultralytics import YOLO
    weights, style, split = sys.argv[1:4]
    scenes = json.loads(Path("dataset", f"{split}.json").read_text(encoding="utf-8"))["scenes"]
    paths = [Path("dataset/images", split, f"{s['scene']}_{style}.png") for s in scenes]
    show(score(scenes, predict(YOLO(weights), paths)))
