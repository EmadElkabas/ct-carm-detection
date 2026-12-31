"""Combine a CT projection with screws and create the labels."""
import numpy as np
from scipy.ndimage import gaussian_filter

from drr import N_PIX, SID, SOD, camera, pose, project, render_styles, shift_view, uncut_pixels
from screw import MU_TITANIUM, path_image, project_point

# Shorter projected head-tip distance: screw nearly along the beam, no angle error.
# Fixed on 2026-12-29 before any training: if both points are 3 px off, the angle is
# wrong by about sqrt(2) * 3 / 48 = 5 degrees. 48 px = 15 mm at the isocentre.
MIN_AXIS_PX = 48.0


MIN_AREA_PX = 150                   # less visible metal (15 mm2): "ignore", not a target
MAX_OFFSET = 45.0                   # screw middle to image middle, left or right [mm]
MAX_SHIFT = 60.0                    # image middle to sacrum middle [mm]


def training_view(view, screws, angle_deg, rng):
    """Shift the sacrum view sideways: near a random screw, with a random offset."""
    s = screws[rng.integers(len(screws))]
    middle = (np.asarray(s.entry) + s.tip) / 2
    u = pose(angle_deg)[2]
    shift = (middle - view["isocentre"]) @ u + rng.uniform(-MAX_OFFSET, MAX_OFFSET)
    return shift_view(view, view["isocentre"], angle_deg, float(np.clip(shift, -MAX_SHIFT, MAX_SHIFT)))


def add_screws(raw, paths, tissue_mu, metal_mu=MU_TITANIUM, blur_px=0.0):
    """Add metal to (sum, maximum, average, ray length); it replaces the tissue in its place."""
    total, maximum, average, ray_length = raw
    if not paths:
        return total, maximum, average
    if blur_px > 0:
        blur = lambda image: gaussian_filter(image, blur_px)
    else:
        blur = lambda image: image
    added = sum((metal_mu - mu) * path for path, mu in zip(paths, tissue_mu))
    added, metal = blur(added), blur(np.clip(sum(paths), 0, 1))
    # Less than 1 mm of metal only partly fills a voxel, so it is less bright
    return (total + added, np.maximum(maximum, metal_mu * metal),
            average + added / ray_length)


def is_visible(point, visible):
    col, row = np.rint(point).astype(int)
    return bool(0 <= col < N_PIX and 0 <= row < N_PIX and visible[row, col])


def make_label(screw, path, angle_deg, view, visible):
    """Label of one screw. `visible`: False behind a black border.

    Keypoints follow KEYPOINTS.md. Hidden or cut-off points get visible = False.
    The box covers only the visible part (None if nothing is visible).
    """
    points = [project_point(p, angle_deg, **view) for p in (screw.entry, screw.tip)]
    mask = (path > 0) & visible
    rows, cols = np.nonzero(mask)
    length_px = float(np.linalg.norm(points[1] - points[0]))
    flags = [is_visible(p, visible) for p in points]
    return {"box": (cols.min(), rows.min(), cols.max(), rows.max()) if len(rows) else None,
            "head": points[0], "tip": points[1], "head_visible": flags[0], "tip_visible": flags[1],
            "mask": mask, "ignore": len(rows) < MIN_AREA_PX, "length_px": length_px, "along_beam": length_px < MIN_AXIS_PX,
            "use_angle": all(flags) and length_px >= MIN_AXIS_PX}


def tissue_in(screw, mu, spacing):
    """Mean attenuation of the CT along the shaft, which the screw replaces."""
    p = np.asarray(screw.entry) + np.arange(0, screw.length)[:, None] * screw.unit_axis
    i = np.rint(p / spacing + (np.array(mu.shape) - 1) / 2).astype(int)
    i = np.clip(i, 0, np.array(mu.shape) - 1)
    return float(mu[i[:, 0], i[:, 1], i[:, 2]].mean())


def render_scene(mu, spacing, screws, angle_deg, view, visible=None, rods=(),
                 metal_mu=MU_TITANIUM, blur_mm=0.0):
    """Return the four image styles, one label per screw and one per rod.

    rods: metal without a target label (distractors).
    metal_mu: attenuation of all metal [1/mm]. blur_mm: Gaussian sigma at the isocentre.

    `visible`: optional extra border (random_border). Cut CT edges are always covered.
    """
    uncut = uncut_pixels(view, mu.shape, spacing, angle_deg)
    visible = uncut if visible is None else visible & uncut
    source, _, _, _, rays = camera(angle_deg, **view)
    metal = [*screws, *rods]
    paths = [path_image(s, source, rays, angle_deg, view) for s in metal]
    raw = project(mu, spacing, angle_deg, with_length=True, **view)
    blur_px = blur_mm * SID / SOD / view["pix_mm"]
    images = render_styles(*add_screws(raw, paths, [tissue_in(s, mu, spacing) for s in metal],
                                       metal_mu, blur_px))
    images = {k: np.where(visible, v, 0).astype(np.uint8) for k, v in images.items()}
    labels = [make_label(s, p, angle_deg, view, visible) for s, p in zip(metal, paths)]
    return images, labels[:len(screws)], labels[len(screws):]
