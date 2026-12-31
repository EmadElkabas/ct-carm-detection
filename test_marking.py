"""Test the suggestions on simulated screws written into normal CTs (true points known).

The real metal CTs are not used here.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from drr import load_mask
from placement import Bones, place
from suggest_screw import CT, suggest

ROOT = "data/ct/CTPelvic1K_dataset6_"


def load_hu(path):
    img = nib.load(path)
    return nib.apply_orientation(img.get_fdata(dtype=np.float32, caching="unchanged"), nib.io_orientation(img.affine))


def write_screw(ct, s, metal_hu):
    """Voxel copy of a simulated screw, slightly blurred like in a CT."""
    a = s.unit_axis
    ends = np.array([np.asarray(s.entry) - (s.head_len + 10) * a, s.tip + 10 * a]) / ct.spacing + ct.middle
    low = np.maximum(np.floor(ends.min(0) - 14).astype(int), 0)
    high = np.minimum(np.ceil(ends.max(0) + 14).astype(int), ct.hu.shape)
    grid = np.stack(np.meshgrid(*[np.arange(l, h) for l, h in zip(low, high)], indexing="ij"), -1)
    filled = np.zeros(grid.shape[:3], np.float32)
    for shift in np.stack(np.meshgrid(*[[-0.25, 0.25]] * 3), -1).reshape(-1, 3):
        rel = (grid + shift - ct.middle) * ct.spacing - np.asarray(s.entry)
        z = rel @ a
        r = np.linalg.norm(rel - z[..., None] * a, axis=-1)
        start = 0 if s.thread_len is None else s.length - s.thread_len
        ring = (z >= start) & ((s.length - z) % s.pitch < 0.4 * s.pitch)
        inside = ((z >= -s.head_len) & (z < 0) & (r <= s.head_d / 2)) | (
            (z >= 0) & (z <= s.length) & (r <= np.where(ring, s.thread_d, s.core_d) / 2)) | (
            (z >= 0) & (z <= s.washer_len) & (r <= s.washer_d / 2))
        filled += (inside & (r > s.cannula_d / 2)) / 8
    filled = gaussian_filter(filled, 0.6)
    box = tuple(slice(l, h) for l, h in zip(low, high))
    ct.hu[box] = ct.hu[box] * (1 - filled) + metal_hu * filled


def simulated(patient, seed, capped):
    """Normal CT with one screw, or two parallel ones (odd seeds). Returns CT and screws."""
    mask_path = f"{ROOT}Anonymized_mask/dataset6_CLINIC_{patient}_mask_4label.nii.gz"
    mask, spacing = load_mask(mask_path)
    ct = CT(load_hu(f"{ROOT}data/dataset6_CLINIC_{patient}_data.nii.gz"), mask, spacing)
    rng, bones, screws = np.random.default_rng(seed), Bones(mask_path), []
    side = int(rng.choice([-1, 1]))
    for i in range(1 + seed % 2):
        for _ in range(8):
            s, _ = place(bones, "pelvic", side, rng, screws, partner=screws[0] if i else None)
            if s:
                screws.append(s)
                break
    for s in screws:
        write_screw(ct, s, 3071 / 0.75 if capped else rng.uniform(5000, 16000))
    if capped:
        np.clip(ct.hu, None, 3071, out=ct.hu)
    return ct, screws


def one(job):
    patient, seed, capped = job
    ct, screws = simulated(patient, seed, capped)
    found, rows = suggest(ct, len(screws)), []
    for s in screws:
        true = np.array([s.entry, s.tip])
        errors = [np.linalg.norm(np.array([f["head"], f["tip"]]) - true, axis=1) for f in found]
        best = min(errors, key=sum) if errors else np.array([np.inf, np.inf])
        rows.append((*job, len(screws), s.washer_d > 0, s.cannula_d > 0, s.thread_len, s.length, *best.round(1)))
    return rows


if __name__ == "__main__":
    patients = sys.argv[1:] or ["0100", "0012", "0045", "0056", "0005", "0061"]
    jobs = [(p, i, bool(i % 3 == 0)) for i, p in enumerate(patients * 2)]
    with ProcessPoolExecutor(3) as pool:
        rows = [r for rs in pool.map(one, jobs) for r in rs]
    print("patient seed capped screws washer hollow thread length | head error, tip error [mm]")
    for r in rows:
        print(*r)
    e = np.array([r[-2:] for r in rows], float)
    print("screws:", len(e), "| found within 5 mm (both points):", int((e < 5).all(1).sum()),
          "| median error head / tip [mm]:", np.median(e, 0))
