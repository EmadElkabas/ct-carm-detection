"""Step 4: how often does screw placement fail, and how many screws have no angle?

Uses the bone masks of all normal CTs (dataset6). Result: progress/04_placement.txt
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from drr import HALF_FIELD, sacrum_view, uncut_pixels
from placement import CANDIDATES, Bones, place
from scene import MIN_AXIS_PX, is_visible, training_view
from screw import project_point

ANGLES = (0, 30, 60, 90)


def one_patient(job):
    seed, path = job
    try:
        view = sacrum_view(path)
    except ValueError:
        return None
    bones, rng = Bones(path), np.random.default_rng(seed)
    z_view = view["isocentre"][2] + 0.9 * HALF_FIELD
    tries, screws = [], []
    for kind in ("pelvic", "pedicle"):
        for side in (-1, 1):
            screw, info = place(bones, kind, side, rng, [s for _, s in screws],
                                z_view if kind == "pedicle" else np.inf)
            tries.append((kind, screw is not None, info["accepted"], info["inside"],
                          screw.length if screw else None))
            if screw:
                screws.append((kind, screw))
            if kind == "pedicle":       # the same without the image limit
                tries.append(("pedicle, any height", place(bones, kind, side, rng)[0] is not None, 0, None, None))
    rows = []
    for angle in ANGLES if screws else ():
        shifted = training_view(view, [s for _, s in screws], angle, rng)
        visible = uncut_pixels(shifted, bones.mask.shape, bones.spacing, angle)
        for kind, s in screws:
            p = np.array([project_point(q, angle, **shifted) for q in (s.entry, s.tip)])
            rows.append((kind, angle, sum(is_visible(q, visible) for q in p), np.linalg.norm(p[1] - p[0]) < MIN_AXIS_PX))
    return tries, rows


if __name__ == "__main__":
    root = Path(snapshot_download("MedOtter/CTPelvic1K", repo_type="dataset", local_dir="data/ct",
                                  allow_patterns="CTPelvic1K_dataset6_Anonymized_mask/*"))
    paths = sorted((root / "CTPelvic1K_dataset6_Anonymized_mask").glob("*.nii.gz"))
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(one_patient, enumerate(paths)))
    used = [r for r in results if r]
    tries, rows = [t for r in used for t in r[0]], [x for r in used for x in r[1]]
    lines = [f"normal CTs: {len(paths)}, too short for the view: {len(paths) - len(used)}, used: {len(used)}", "",
             "PLACEMENT (one try per patient side)"]
    for kind in ("pelvic", "pedicle", "pedicle, any height"):
        t = [x for x in tries if x[0] == kind]
        lines.append(f"{kind}: failed {sum(not x[1] for x in t)} of {len(t)} ({np.mean([not x[1] for x in t]):.1%})")
        if kind != "pedicle, any height":
            ok = [x for x in t if x[1]]
            lines.append(f"   accepted trajectories: {np.mean([x[2] for x in t]) / CANDIDATES:.2%} of {CANDIDATES} random ones")
            lines.append(f"   shaft surface in bone: mean {np.mean([x[3] for x in ok]):.1%}, lowest {min(x[3] for x in ok):.1%}")
            lines.append(f"   length [mm] min/10%/median/90%/max: {np.percentile([x[4] for x in ok], [0, 10, 50, 90, 100])}")
    lines += ["", f"ANGLE ERROR (limit {MIN_AXIS_PX:.0f} px), one shifted training view per angle"]
    for kind in ("pelvic", "pedicle"):
        for angle in (*ANGLES, None):
            x = np.array([r[2:] for r in rows if r[0] == kind and angle in (r[1], None)], float)
            lines.append(f"{kind}, {'all angles' if angle is None else f'{angle} deg'}: {len(x)} views, "
                         f"along beam {x[:, 1].sum():.0f} ({x[:, 1].mean():.0%}), "
                         f"both points visible {(x[:, 0] == 2).mean():.0%}, one {(x[:, 0] == 1).mean():.0%}, "
                         f"none {(x[:, 0] == 0).mean():.0%}")
    Path("progress").mkdir(exist_ok=True)
    Path("progress/04_placement.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
