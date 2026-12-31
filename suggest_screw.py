"""Suggest head and tip point of long pelvic screws from the metal voxels of a CT.

The settings were tested on simulated screws in normal CTs only (test_marking.py).
Positions are mm from the CT centre: +x = right, +y = front, +z = head.
"""
import numpy as np

METAL_HU, WEAK_HU = 2000, 1100      # surely metal / thin or hollow shaft
RADIUS = 3.0                        # voxels this close to the axis belong to the screw [mm]


class CT:
    def __init__(self, hu, mask, spacing):
        self.hu, self.mask, self.spacing = hu, mask, np.asarray(spacing, float)
        self.middle = (np.array(hu.shape) - 1) / 2

    def values(self, volume, points, outside=0):
        i = np.rint(np.asarray(points) / self.spacing + self.middle).astype(int)
        ok = ((i >= 0) & (i < volume.shape)).all(-1)
        i = np.where(ok[..., None], i, 0)
        return np.where(ok, volume[i[..., 0], i[..., 1], i[..., 2]], outside)


def disc(axis, radius, step=0.75):
    """Points of a disc perpendicular to `axis` and their distance from the axis."""
    p = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    p /= np.linalg.norm(p)
    g = np.arange(-radius, radius + step / 2, step)
    a, b = [x.ravel() for x in np.meshgrid(g, g)]
    keep = np.hypot(a, b) <= radius
    return (a[:, None] * p + b[:, None] * np.cross(axis, p))[keep], np.hypot(a, b)[keep]


def ends_along(ct, point, axis):
    """Extent of the screw along a line: (start, end) in mm, or None."""
    t = np.arange(-150, 150.5, 0.5)
    offsets, _ = disc(axis, RADIUS)
    peak = ct.values(ct.hu, point + t[:, None, None] * axis + offsets[None], -1000).max(1)
    weak, strong = peak > WEAK_HU, peak > METAL_HU
    best, start, gap = None, None, 0
    for i in range(len(t) + 1):             # runs of weak metal, gaps up to 3 mm allowed
        on = i < len(t) and weak[i]
        if on:
            start, gap = (i if start is None else start), 0
        elif start is not None:
            gap += 1
            if gap > 6 or i == len(t):
                inside = np.flatnonzero(strong[start:i]) + start
                if len(inside) and (best is None or t[inside[-1]] - t[inside[0]] > best[1] - best[0]):
                    best = t[inside[0]], t[inside[-1]]
                start = None
    return best


def head_length(ct, end, axis):
    """Distance from the outer end to the underside of the head (wider than the shaft)."""
    t = np.arange(0, 45, 0.5)
    offsets, _ = disc(axis, 8.0, 0.5)
    metal = ct.values(ct.hu, end + t[:, None, None] * axis + offsets[None], -1000) > METAL_HU
    width = np.sqrt(metal.sum(1) * 0.25 / np.pi)
    shaft = np.median(width[t > 15])
    wide = np.flatnonzero(width[t <= 12] > shaft + 0.6)
    return t[wide[-1]] + 0.5 if len(wide) else None


def suggest(ct, count, seed=0):
    """Return up to `count` screws as {"head", "tip", "note"}, best first."""
    rng = np.random.default_rng(seed)
    sacrum = np.argwhere(ct.mask[::2, ::2, ::2] == 1) * 2
    sacrum = (sacrum - ct.middle) * ct.spacing
    mid_x, top = sacrum[:, 0].mean(), sacrum[:, 2].max()
    points = (np.argwhere(ct.hu > METAL_HU) - ct.middle) * ct.spacing
    points = points[(points[:, 2] > top - 90) & (points[:, 2] < top + 20)]
    found = []
    for _ in range(count):
        if len(points) < 50:
            break
        some = points[rng.choice(len(points), min(3000, len(points)), replace=False)]
        a, b = some[rng.integers(len(some), size=(2, 30000))]
        d = b - a
        length = np.linalg.norm(d, axis=1)
        ok = (length > 30) & (length < 130)
        a, d, length = a[ok], d[ok] / length[ok, None], length[ok]
        ok = np.abs(d[:, 0]) > 0.7          # roughly from side to side
        a, d = a[ok], d[ok]
        steps = np.arange(-120, 121, 6.0)   # the line must cross ilium and sacrum
        labels = ct.values(ct.mask, a[:, None] + steps[None, :, None] * d[:, None])
        ok = (labels == 1).any(1) & (labels > 1).any(1) & (labels != 4).all(1)
        a, d = a[ok][:6000], d[ok][:6000]
        if len(a) == 0:
            break
        score = np.zeros(len(a))
        for i in range(0, len(a), 500):     # length covered with metal close to the line
            rel = some[None] - a[i:i + 500, None]
            along = np.einsum("nkj,nj->nk", rel, d[i:i + 500])
            near = np.linalg.norm(rel - along[..., None] * d[i:i + 500, None], axis=2)
            for j in range(len(near)):
                hit = near[j] < 2.5
                score[i + j] = len(np.unique(np.floor(along[j, hit] / 3))) + 0.01 * hit.sum()
        best = None
        for k in np.argsort(-score)[:40]:
            point, axis = a[k], d[k]
            for _ in range(4):              # refine the axis with all metal voxels around it
                ends = ends_along(ct, point, axis)
                if ends is None:
                    break
                rel = points - point
                along = rel @ axis
                near = np.linalg.norm(rel - along[:, None] * axis, axis=1) < RADIUS
                near &= (along >= ends[0]) & (along <= ends[1])
                if near.sum() < 20:
                    break
                point = points[near].mean(0)
                axis = np.linalg.svd(points[near] - point, full_matrices=False)[2][0]
            ends = ends_along(ct, point, axis)
            if ends is None or not 50 <= ends[1] - ends[0] <= 140:
                continue
            p = [point + e * axis for e in ends]
            if abs(p[0][0] - mid_x) < abs(p[1][0] - mid_x):
                p.reverse()                 # head outside, tip towards the middle
            inward = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
            path = ct.values(ct.mask, p[0] + np.arange(0, ends[1] - ends[0])[:, None] * inward)
            if (path == 1).sum() < 10 or (path > 1).sum() < 5:
                continue
            offsets, r = disc(inward, RADIUS)
            line = np.arange(8, ends[1] - ends[0] - 2, 1.0)
            values = ct.values(ct.hu, p[0] + line[:, None, None] * inward + offsets[None], -1000)
            quality = (values > METAL_HU).mean() * len(line)
            if best is None or quality > best[0]:
                best = quality, p[0], p[1], inward
        if best is None:
            break
        _, outer, tip, inward = best
        size = head_length(ct, outer, inward)
        found.append({"head": outer + (size or 0) * inward, "tip": tip,
                      "note": "" if size else "head not found, please check"})
        rel = points - outer                # remove this screw, then search the next one
        along = rel @ inward
        points = points[(np.linalg.norm(rel - along[:, None] * inward, axis=1) > 3.8)
                        | (along < -6) | (along > np.linalg.norm(tip - outer) + 3)]
    return found
