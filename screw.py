"""Analytic screw: exact X-ray path length through a head and a threaded shaft.

All screw sizes are APPROXIMATE until they are checked against a datasheet.
Keypoints (see KEYPOINTS.md): head point = `entry`, tip point = `tip`.
"""
from dataclasses import dataclass

import numpy as np

from drr import SID, SOD, PIX_MM, N_PIX, camera, pose

MU_TITANIUM = 0.29                  # attenuation of titanium at about 65 keV [1/mm]


@dataclass
class Screw:
    """Screw along `axis` (head to tip). `entry` is where the shaft meets the head [mm]."""
    entry: tuple
    axis: tuple
    length: float                   # shaft without head
    core_d: float                   # shaft diameter between the threads
    thread_d: float                 # outer thread diameter (= core_d: smooth)
    pitch: float = 2.75
    head_d: float = 8.0
    head_len: float = 5.0
    thread_len: float = None        # threaded part from the tip, None = whole shaft
    cannula_d: float = 0.0          # central hole, 0 = solid screw
    washer_d: float = 0.0           # washer directly under the head, 0 = none
    washer_len: float = 0.0

    @property
    def unit_axis(self):
        return np.asarray(self.axis, float) / np.linalg.norm(self.axis)

    @property
    def tip(self):
        return np.asarray(self.entry, float) + self.length * self.unit_axis


def pelvic_screw(entry, axis, length=100.0, **kw):
    """Long ilium-sacrum screw, 60-120 mm."""
    return Screw(entry, axis, length, **{"core_d": 5.0, "thread_d": 7.3, **kw})


def pedicle_screw(entry, axis, length=45.0, **kw):
    """Lumbar pedicle screw with its wide head."""
    return Screw(entry, axis, length, **{"core_d": 4.5, "thread_d": 6.5, "head_d": 13.0,
                                         "head_len": 15.0, **kw})


def cylinder_path(source, rays, base, axis, radius, z0, z1):
    """Length of each ray inside a cylinder reaching from z0 to z1 along its axis."""
    w = np.asarray(source, float) - np.asarray(base, float)
    wz, dz = w @ axis, rays @ axis
    w_side, d_side = w - wz * axis, rays - dz[..., None] * axis
    # Round surface: a*t^2 + 2*b*t + c = 0
    a, b = (d_side ** 2).sum(-1), d_side @ w_side
    c = w_side @ w_side - radius ** 2
    disc = b ** 2 - a * c
    along = a < 1e-14                                   # ray parallel to the axis
    root, safe_a = np.sqrt(np.clip(disc, 0, None)), np.where(along, 1, a)
    near = np.where(along, -np.inf, (-b - root) / safe_a)
    far = np.where(along, np.inf, (-b + root) / safe_a)
    hit = np.where(along, c < 0, disc > 0)
    # Flat ends
    across = np.abs(dz) < 1e-12                         # ray perpendicular to the axis
    safe_dz = np.where(across, 1, dz)
    t0, t1 = (z0 - wz) / safe_dz, (z1 - wz) / safe_dz
    near = np.maximum(near, np.where(across, -np.inf, np.minimum(t0, t1)))
    far = np.minimum(far, np.where(across, np.inf, np.maximum(t0, t1)))
    hit = hit & (~across | ((wz > z0) & (wz < z1)))
    return np.where(hit, np.clip(far - near, 0, None), 0.0)


def screw_path(screw, source, rays):
    """Length of metal along each ray [mm]. The thread is modelled as separate rings."""
    def part(diameter, z0, z1):
        return cylinder_path(source, rays, screw.entry, screw.unit_axis, diameter / 2, z0, z1)

    total = part(screw.head_d, -screw.head_len, 0) + part(screw.core_d, 0, screw.length)
    if screw.thread_d > screw.core_d:
        threaded = screw.length if screw.thread_len is None else screw.thread_len
        width = 0.4 * screw.pitch
        for i in range(int(threaded / screw.pitch)):
            z1 = screw.length - i * screw.pitch
            if z1 - width < screw.washer_len:       # no thread inside the washer
                break
            total += part(screw.thread_d, z1 - width, z1) - part(screw.core_d, z1 - width, z1)
    if screw.washer_d > screw.core_d:
        total += part(screw.washer_d, 0, screw.washer_len) - part(screw.core_d, 0, screw.washer_len)
    if screw.cannula_d > 0:
        total -= part(screw.cannula_d, -screw.head_len, screw.length)
    return np.clip(total, 0, None)


def random_design(kind, rng):
    """Random approximate sizes and options as keyword arguments of the screw functions."""
    if kind == "pelvic":
        thread_d = rng.uniform(6.5, 8.0)
        design = {"thread_d": thread_d, "core_d": thread_d - 2.3, "head_d": thread_d + 0.7,
                  "thread_len": rng.choice([None, 16.0, 32.0], p=[0.4, 0.2, 0.4]),
                  "cannula_d": 2.8 if rng.random() < 0.5 else 0.0}
        if rng.random() < 0.4:
            design.update(washer_d=design["head_d"] + 5.0, washer_len=1.5)
        return design
    thread_d = rng.uniform(5.5, 7.5)
    return {"thread_d": thread_d, "core_d": thread_d - 2.0,
            "cannula_d": 1.8 if rng.random() < 0.3 else 0.0}


def project_screw(screw, angle_deg, isocentre=(0, 0, 0), pix_mm=PIX_MM):
    """Return the metal path length [mm] for every detector pixel."""
    source, _, _, _, rays = camera(angle_deg, isocentre, pix_mm)
    return screw_path(screw, source, rays)


def path_image(screw, source, rays, angle_deg, view):
    """Same as screw_path for a whole image, but computed only around the screw (faster)."""
    a = screw.unit_axis
    side = np.cross(a, np.eye(3)[np.abs(a).argmin()])
    side /= np.linalg.norm(side)
    radius = max(screw.head_d, screw.thread_d, screw.washer_d) / 2 * np.sqrt(2)
    corners = [np.asarray(screw.entry) + z * a + radius * (x * side + y * np.cross(a, side))
               for z in (-screw.head_len, screw.length) for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    pixels = project_point(corners, angle_deg, **view)
    x0, y0 = np.clip(np.floor(pixels.min(0)).astype(int) - 1, 0, N_PIX)
    x1, y1 = np.clip(np.ceil(pixels.max(0)).astype(int) + 2, 0, N_PIX)
    image = np.zeros((N_PIX, N_PIX))
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = screw_path(screw, source, rays[y0:y1, x0:x1])
    return image


def project_point(point, angle_deg, isocentre=(0, 0, 0), pix_mm=PIX_MM):
    """Return the pixel position (column, row) of one or many 3D points [mm]."""
    source, centre, u, v = pose(angle_deg, isocentre)
    ray = np.asarray(point, float) - source
    on_detector = ray * SID / (ray @ ((centre - source) / SID))[..., None]
    return np.stack([on_detector @ u, on_detector @ v], -1) / pix_mm + (N_PIX - 1) / 2
