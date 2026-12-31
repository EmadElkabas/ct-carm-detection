"""Place pelvic and pedicle screws inside the bone masks.

Positions are mm from the CT centre: +x = right, +y = front, +z = head.
"""
import numpy as np

from drr import load_mask
from screw import pedicle_screw, pelvic_screw, random_design

SACRUM, LEFT_HIP, RIGHT_HIP, LUMBAR = 1, 2, 3, 4
CANDIDATES = 4000                   # random trajectories per screw
MIN_INSIDE = 0.97                   # part of the shaft surface that must be in bone
JOINT_GAP = 6.0                     # allowed gap in the sacroiliac joint [mm]
SKIP = 4.0                          # shaft part at the oblique bone entry, not checked [mm]


class Bones:
    def __init__(self, mask_path):
        self.mask, self.spacing = load_mask(mask_path)
        self.middle = (np.array(self.mask.shape) - 1) / 2
        half = self.mask[::2, ::2, ::2]
        self.points = {b: (np.argwhere(half == b) * 2 - self.middle) * self.spacing
                       for b in (SACRUM, LUMBAR)}
        self.mid_x = self.points[SACRUM][:, 0].mean()
        self.sacrum_top = self.points[SACRUM][:, 2].max()

    def label(self, points):
        i = np.rint(points / self.spacing + self.middle).astype(int)
        ok = ((i >= 0) & (i < self.mask.shape)).all(-1)
        i = np.where(ok[..., None], i, 0)
        return np.where(ok, self.mask[i[..., 0], i[..., 1], i[..., 2]], 0)


def surface_lines(start, inward, distances, radius):
    """Points on the axis (line 0) and on 8 lines around it: (n, 9, distances, 3)."""
    helper = np.array([0.0, 0.0, 1.0])
    p = np.cross(inward, helper)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    q = np.cross(inward, p)
    phi = np.arange(8) * np.pi / 4
    ring = np.cos(phi)[None, :, None] * p[:, None] + np.sin(phi)[None, :, None] * q[:, None]
    ring = np.concatenate([np.zeros_like(ring[:, :1]), ring], 1) * radius
    return start[:, None, None] + ring[:, :, None] + distances[None, None, :, None] * inward[:, None, None]


def inside_fraction(labels, bones, valid):
    """Part of the samples in bone. A short gap from hip bone to sacrum counts as joint."""
    inside = np.isin(labels, bones)
    if SACRUM in bones:
        n = labels.shape[-1]
        hip, sacrum, pos = labels == bones[0], labels == SACRUM, np.arange(n)
        last_hip = np.where(hip, pos, -1).max(-1, keepdims=True)
        first_sacrum = np.where(sacrum, pos, 10 * n).min(-1, keepdims=True)
        joint = (last_hip >= 0) & (pos > last_hip) & (pos < first_sacrum)
        inside |= joint & (first_sacrum - last_hip - 1 <= JOINT_GAP)
    valid = np.broadcast_to(valid[:, None], inside.shape)
    return (inside & valid).sum((1, 2)) / np.maximum(valid.sum((1, 2)), 1)


def candidates(bones, kind, side, design, rng, z_max=np.inf, partner=None):
    """Return all accepted trajectories (head points, axes, lengths, inside fractions).

    side: -1 = patient left, +1 = patient right.
    partner: pelvic screw on the same side; the new one is nearly parallel to it.
    """
    pelvic = kind == "pelvic"
    make = pelvic_screw if pelvic else pedicle_screw
    model = make((0, 0, 0), (1, 0, 0), **design)
    if pelvic:                      # tip in the upper sacrum, up to 45 mm past the midline
        pool = bones.points[SACRUM]
        pool = pool[(pool[:, 2] < bones.sacrum_top - 12) & (pool[:, 2] > bones.sacrum_top - 55)
                    & (side * (pool[:, 0] - bones.mid_x) < 20) & (side * (pool[:, 0] - bones.mid_x) > -45)]
        across, up = rng.uniform(-30, 30, CANDIDATES), rng.uniform(-20, 20, CANDIDATES)
        shaft, allowed = (60, 120), (LEFT_HIP if side < 0 else RIGHT_HIP, SACRUM)
    else:                           # tip in a vertebral body, head at the back
        pool = bones.points[LUMBAR]
        across, up = rng.uniform(0, 30, CANDIDATES), rng.uniform(-25, 25, CANDIDATES)
        shaft, allowed = (35, 55), (LUMBAR,)
    pool = pool[pool[:, 2] < z_max]
    if partner is not None:
        pool = pool[np.linalg.norm(pool - partner.tip, axis=1) < 25]
    nothing = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    if len(pool) == 0:
        return nothing
    target = pool[rng.integers(len(pool), size=CANDIDATES)]
    across, up = np.deg2rad(across), np.deg2rad(up)
    if pelvic:
        outward = np.stack([side * np.cos(across) * np.cos(up), np.sin(across) * np.cos(up), np.sin(up)], 1)
    else:
        outward = np.stack([side * np.sin(across) * np.cos(up), -np.cos(across) * np.cos(up), np.sin(up)], 1)

    if partner is not None:         # about 5 degrees around the partner's direction
        outward = -partner.unit_axis + rng.normal(0, 0.06, (CANDIDATES, 3))
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)

    # Walk outwards from the target to the bone surface where the screw enters
    t = np.arange(0, 136.0)
    walk = bones.label(target[:, None] + t[None, :, None] * outward[:, None])
    if pelvic:
        depth = np.where(walk == allowed[0], t, -1).max(1) + 0.5
    else:
        depth = np.where((walk != LUMBAR).any(1), (walk != LUMBAR).argmax(1), 0) - 0.5
    washer = model.washer_len
    length = np.floor((depth + washer) / 5) * 5
    head = target + (depth + washer)[:, None] * outward
    keep = (length >= shaft[0]) & (length <= shaft[1]) & (head[:, 2] < z_max)
    if not pelvic:
        keep &= side * (head[:, 0] - bones.mid_x) > 8
    head, axis, length = head[keep], -outward[keep], length[keep]
    if len(head) == 0:
        return nothing

    s = np.arange(washer + SKIP, shaft[1] + 1.0)
    labels = bones.label(surface_lines(head, axis, s, model.thread_d / 2))
    valid = s[None] <= length[:, None]
    inside = inside_fraction(labels, allowed, valid)
    good = inside >= MIN_INSIDE
    if pelvic:                      # really through both bones
        good &= ((labels[:, 0] == allowed[0]) & valid).sum(1) >= 5
        good &= ((labels[:, 0] == SACRUM) & valid).sum(1) >= 20
    s = -np.arange(2.0, model.head_len + 1)
    good &= (bones.label(surface_lines(head, axis, s, model.head_d / 2)) > 0).mean((1, 2)) <= 0.15
    return head[good], axis[good], length[good], inside[good]


def too_close(a, b, gap=1.0):
    def points(s):
        return np.asarray(s.entry) + np.linspace(-s.head_len, s.length, 60)[:, None] * s.unit_axis
    distance = np.linalg.norm(points(a)[:, None] - points(b)[None], axis=-1).min()
    return distance < (max(a.head_d, a.washer_d) + max(b.head_d, b.washer_d)) / 2 + gap


def place(bones, kind, side, rng, others=(), z_max=np.inf, partner=None):
    """Return (screw or None, info). None: no accepted trajectory in this patient."""
    design = random_design(kind, rng)
    head, axis, length, inside = candidates(bones, kind, side, design, rng, z_max, partner)
    info = {"accepted": len(head), "inside": None}
    make = pelvic_screw if kind == "pelvic" else pedicle_screw
    # Every length gets the same chance, otherwise short screws dominate
    weight = np.array([1 / np.sum(length == x) for x in length])
    order = np.argsort(-rng.random(len(head)) ** (1 / weight)) if len(head) else []
    for i in order[:50]:
        screw = make(tuple(head[i]), tuple(axis[i]), float(length[i]), **design)
        if not any(too_close(screw, o) for o in others):
            return screw, {**info, "inside": float(inside[i])}
    return None, info
