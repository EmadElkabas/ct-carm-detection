"""Simulate C-arm projections from a CT volume in four image styles."""
from functools import lru_cache

import cv2
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

SOD, SID = 600.0, 1000.0            # source to isocentre / detector [mm]
N_PIX, PIX_MM = 512, 0.6            # detector size [px] and pixel size [mm]
HALF_FIELD = 80.0                   # half the image size at the isocentre [mm]
BODY_RADIUS = 230.0                 # deepest body part behind the isocentre [mm]
MU_WATER = 0.02                     # attenuation of water, about 60-70 keV [1/mm]

# Fixed display windows (low, high), the same for every image.
# Chosen on normal CTs only (dataset6): line integrals reach 9.2, a 7.3 mm titanium
# screw adds about 2.1. The metal CTs are test data and must not influence these.
WINDOWS = {"line integral (unprocessed)": (0.0, 12.0),      # no unit
           "line integral (processed)": (0.0, 12.0),        # no unit, before CLAHE
           "maximum intensity": (0.02, 0.08),               # 1/mm = 0 to 3000 HU
           "average intensity": (0.0, 0.025)}               # 1/mm


def load_ct(path):
    """Return the attenuation volume (x, y, z) in 1/mm and the voxel size in mm."""
    img = nib.load(path)
    turn = nib.io_orientation(img.affine)
    hu = nib.apply_orientation(img.get_fdata(dtype=np.float32, caching="unchanged"), turn)
    spacing = np.empty(3)
    spacing[turn[:, 0].astype(int)] = img.header.get_zooms()[:3]
    behind = behind_body(hu, spacing)
    mu = np.array(hu, order="C")                    # then in place: saves memory
    del hu
    mu /= 1000
    mu += 1
    mu *= MU_WATER
    np.clip(mu, 0, None, out=mu)
    mu[behind] = 0
    return torch.from_numpy(mu).cuda(), spacing


def behind_body(hu, spacing, margin=8.0):
    """Return True for table, pads and phantoms: outside the body and behind its middle.

    They end inside the CT and would draw false edges. Things in front of the body
    (such as external frames) are kept.
    """
    small = hu[::4, ::4, ::4] > -300
    size = spacing * 4
    ball = np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-3, 4) * s for s in size], indexing="ij")), axis=0) <= margin
    parts, _ = ndimage.label(ndimage.binary_opening(small, ball))
    body = parts == np.bincount(parts.ravel())[1:].argmax() + 1
    outside = ~ndimage.binary_dilation(body, ball)
    outside[:, int(np.argwhere(body)[:, 1].mean()):] = False
    outside = outside.repeat(4, 0).repeat(4, 1).repeat(4, 2)
    return outside[:hu.shape[0], :hu.shape[1], :hu.shape[2]]


@lru_cache(maxsize=1)
def load_mask(path):
    """Return the bone mask (same axes as the CT) and the voxel size in mm."""
    img = nib.as_closest_canonical(nib.load(path))
    mask = np.ascontiguousarray(np.asarray(img.dataobj).astype(np.uint8))
    return mask, np.array(img.header.get_zooms()[:3], float)


def lumbosacral_isocentre(mask_path, lower_lumbar_mm=70.0):
    """Return the point between lower lumbar spine and sacrum, in mm from the CT centre.

    Uses the CTPelvic1K bone mask (1 = sacrum, 4 = lumbar spine). Only the lowest
    `lower_lumbar_mm` of the lumbar label count, about L4-L5.
    """
    img = nib.as_closest_canonical(nib.load(mask_path))
    mask = np.asarray(img.dataobj)
    spacing = np.array(img.header.get_zooms()[:3], float)
    sacrum, lumbar = np.argwhere(mask == 1), np.argwhere(mask == 4)
    if len(sacrum) == 0 or len(lumbar) == 0:
        raise ValueError(f"no sacrum or lumbar label in {mask_path}")
    z = lumbar[:, 2] * spacing[2]
    lower = lumbar[z <= np.percentile(z, 1) + lower_lumbar_mm]
    centre = (sacrum.mean(0) + lower.mean(0)) / 2
    return (centre - (np.array(mask.shape) - 1) / 2) * spacing


def sacrum_view(mask_path, half_field=HALF_FIELD, strict=True):
    """Return a zoomed view (isocentre, pix_mm) on the sacrum without cut CT edges.

    half_field: half the image size at the isocentre [mm]. The view is centred on the
    sacrum and moved down only as far as needed to keep the upper CT edge outside.
    If the CT ends too close above the sacrum for that: ValueError, or with
    strict=False the same scale with the sacrum in view; then use `uncut_pixels`.
    """
    mask, spacing = load_mask(mask_path)
    sacrum = mask == 1
    if not sacrum.any():
        raise ValueError(f"no sacrum label in {mask_path}")
    middle = (np.array(sacrum.shape) - 1) / 2 * spacing
    iso = np.argwhere(sacrum).mean(0) * spacing - middle
    upper_end = np.where(sacrum.any((0, 1)))[0].max() * spacing[2] - middle[2]
    # The beam widens behind the isocentre, so the far side of the body decides.
    reach = half_field * (1 + BODY_RADIUS / SOD)
    iso[2] = min(iso[2], middle[2] - reach)
    if iso[2] + half_field < upper_end or iso[2] - reach < -middle[2]:
        if strict:
            raise ValueError(f"CT too short around the sacrum: {mask_path}")
        iso[2] = max(iso[2], upper_end - half_field)
    return {"isocentre": iso, "pix_mm": 2 * half_field / N_PIX * SID / SOD}


def shift_view(view, point, angle_deg, offset=0.0):
    """Move the view left/right in the image: `point` lands `offset` mm beside the middle."""
    u = pose(angle_deg)[2]
    iso = np.asarray(view["isocentre"], float)
    return {**view, "isocentre": iso + ((np.asarray(point, float) - iso) @ u + offset) * u}


def uncut_pixels(view, shape, spacing, angle_deg):
    """Return True where no edge of the CT can be seen: upper and lower end, and the
    side of its round field. The other pixels must be black, like behind a collimator.
    """
    half_z = (shape[2] - 1) / 2 * spacing[2]
    down = (np.arange(N_PIX) - (N_PIX - 1) / 2) * view["pix_mm"] * SOD / SID
    z = view["isocentre"][2] - down * (1 + BODY_RADIUS / SOD)
    source, _, _, _, rays = camera(angle_deg, **view)
    side = rays[N_PIX // 2, :, :2]                  # distance of each column from the CT axis
    distance = np.abs(source[0] * side[:, 1] - source[1] * side[:, 0]) / np.linalg.norm(side, axis=1)
    field = min(shape[0] * spacing[0], shape[1] * spacing[1]) / 2
    return (np.abs(z) <= half_z)[:, None] & (distance < field - 5)[None]


def random_border(rng, probability=0.3):
    """Return True where a training image stays visible; sometimes with black borders."""
    visible = np.ones((N_PIX, N_PIX), bool)
    if rng.random() < probability:
        for side in rng.permutation(4)[:rng.integers(1, 3)]:
            width = int(rng.uniform(0.04, 0.25) * N_PIX)
            np.rot90(visible, side)[:width] = False         # rot90 is a view of `visible`
    return visible


def pose(angle_deg, isocentre=(0, 0, 0)):
    """Return source, detector centre and the detector directions right and down."""
    a = np.deg2rad(angle_deg)
    d = np.array([np.sin(a), np.cos(a), 0.0])        # central beam direction
    u = np.array([np.cos(a), -np.sin(a), 0.0])       # detector: right
    v = np.array([0.0, 0.0, -1.0])                   # detector: down (to the feet)
    iso = np.asarray(isocentre, float)
    return iso - SOD * d, iso + (SID - SOD) * d, u, v


def camera(angle_deg, isocentre=(0, 0, 0), pix_mm=PIX_MM):
    """Return `pose` and the unit ray direction of every pixel (rows, cols, 3)."""
    source, centre, u, v = pose(angle_deg, isocentre)
    c = (np.arange(N_PIX) - (N_PIX - 1) / 2) * pix_mm
    rays = centre - source + c[None, :, None] * u + c[:, None, None] * v
    return source, centre, u, v, rays / np.linalg.norm(rays, axis=-1, keepdims=True)


@torch.no_grad()
def project(mu, spacing, angle_deg, step=1.0, isocentre=(0, 0, 0), pix_mm=PIX_MM, with_length=False):
    """Return sum (line integral), maximum and average along every ray.

    isocentre: rotation centre in mm from the CT centre (+x = patient right,
    +y = front, +z = head). pix_mm: larger pixels give a wider overview.
    with_length: also return the ray length inside the CT [mm].
    """
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=mu.device)
    source, _, _, _, rays = camera(angle_deg, isocentre, pix_mm)
    rays = t(rays)

    half = (np.array(mu.shape) - 1) / 2 * spacing    # half volume size [mm]
    radius = float(np.linalg.norm(half) + np.linalg.norm(isocentre))
    total = torch.zeros(N_PIX, N_PIX, device=mu.device)
    maximum, count = torch.zeros_like(total), torch.zeros_like(total)
    for s in torch.arange(SOD - radius, SOD + radius, step, device=mu.device).split(32):
        points = (t(source) + s[:, None, None, None] * rays) / t(half)     # -1..1
        values = torch.nn.functional.grid_sample(
            mu[None, None], points.flip(-1)[None], align_corners=True)[0, 0]
        total += values.sum(0) * step
        maximum = torch.maximum(maximum, values.amax(0))
        count += (points.abs() <= 1).all(-1).sum(0)  # samples inside the CT
    length = (count * step).clamp(min=step)
    result = (total, maximum, total / length) + ((length,) if with_length else ())
    return [x.cpu().numpy() for x in result]


def to_uint8(x, window):
    """Map a fixed (low, high) window to 0..255."""
    low, high = window
    return (np.clip((x - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def render_styles(total, maximum, average):
    """Turn the three raw projections into the four 8-bit image styles."""
    images = {name: to_uint8(x, WINDOWS[name]) for name, x in [
        ("line integral (unprocessed)", total), ("line integral (processed)", total),
        ("maximum intensity", maximum), ("average intensity", average)]}
    name = "line integral (processed)"       # window is fixed, CLAHE adapts locally
    images[name] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(images[name])
    return images


def four_styles(mu, spacing, angle_deg, **view):
    """Render one view in four styles; `view`: isocentre, pix_mm, step (see project)."""
    return render_styles(*project(mu, spacing, angle_deg, **view))
