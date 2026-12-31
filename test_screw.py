"""Unit tests of the analytic screw. Expected values are calculated by hand.

Run: python test_screw.py   (or: pytest test_screw.py)
"""
import numpy as np
import torch

from drr import project
from screw import MU_TITANIUM, Screw, project_point, project_screw, screw_path

# Smooth screw along x: head x = -4..0 (diameter 10), shaft x = 0..100 (diameter 6)
SMOOTH = Screw((0, 0, 0), (1, 0, 0), 100, core_d=6, thread_d=6, head_d=10, head_len=4)


def path(screw, start, direction):
    d = np.array(direction, float)
    return float(screw_path(screw, np.array(start, float), (d / np.linalg.norm(d))[None])[0])


def test_across_the_middle():       # full diameter
    assert np.isclose(path(SMOOTH, (50, -200, 0), (0, 1, 0)), 6.0)


def test_across_off_centre():       # 1.8 mm off: 2*sqrt(3^2 - 1.8^2) = 2*2.4 = 4.8
    assert np.isclose(path(SMOOTH, (50, -200, 1.8), (0, 1, 0)), 4.8)


def test_oblique():                 # 30 deg to the axis: 6 / sin(30) = 12
    a = np.deg2rad(30)
    start = np.array([50, 0, 0]) - 200 * np.array([np.cos(a), np.sin(a), 0])
    assert np.isclose(path(SMOOTH, start, (np.cos(a), np.sin(a), 0)), 12.0)


def test_along_the_axis():          # head 4 + shaft 100 = 104; outside the shaft: head only
    assert np.isclose(path(SMOOTH, (-200, 0, 0), (1, 0, 0)), 104.0)
    assert np.isclose(path(SMOOTH, (-200, 4, 0), (1, 0, 0)), 4.0)


def test_head_and_miss():
    assert np.isclose(path(SMOOTH, (-2, -200, 0), (0, 1, 0)), 10.0)
    assert path(SMOOTH, (50, -200, 3.1), (0, 1, 0)) == 0      # beside the shaft
    assert path(SMOOTH, (101, -200, 0), (0, 1, 0)) == 0       # beyond the tip


def test_thread():                  # pitch 2.5, ring width 0.4*2.5 = 1: last ring x = 99..100
    screw = Screw((0, 0, 0), (1, 0, 0), 100, core_d=5, thread_d=7, pitch=2.5, thread_len=20)
    assert np.isclose(path(screw, (99.5, -200, 0), (0, 1, 0)), 7.0)     # on a ring
    assert np.isclose(path(screw, (98.0, -200, 0), (0, 1, 0)), 5.0)     # between rings
    assert np.isclose(path(screw, (50.0, -200, 0), (0, 1, 0)), 5.0)     # unthreaded part


def test_hollow():                  # hole 2 mm: 6 - 2 = 4 across; along the axis: nothing
    screw = Screw((0, 0, 0), (1, 0, 0), 100, 6, 6, head_d=10, head_len=4, cannula_d=2)
    assert np.isclose(path(screw, (50, -200, 0), (0, 1, 0)), 4.0)
    assert np.isclose(path(screw, (-200, 0, 0), (1, 0, 0)), 0.0)
    assert np.isclose(path(screw, (-200, 2, 0), (1, 0, 0)), 104.0)


def test_washer():                  # x = 0..1.5, diameter 14; 6 mm off the axis: only washer
    screw = Screw((0, 0, 0), (1, 0, 0), 100, 6, 8, head_d=10, head_len=4, washer_d=14, washer_len=1.5)
    assert np.isclose(path(screw, (0.7, -200, 0), (0, 1, 0)), 14.0)
    assert np.isclose(path(screw, (-200, 6, 0), (1, 0, 0)), 1.5)


def test_magnification():           # 100 mm at the isocentre: 100 * 1000/600 / 0.6 = 277.78 px
    screw = Screw((-50, 0, 0), (1, 0, 0), 100, core_d=6, thread_d=6, head_len=0)
    ends = project_point(screw.entry, 0), project_point(screw.tip, 0)
    assert np.isclose(ends[1][0] - ends[0][0], 277.78, atol=0.01)
    assert np.isclose(ends[0][1], 255.5)
    row = project_screw(screw, 0)[255] > 3
    assert abs(row.sum() - 277.78) < 3          # the shadow in the image agrees


def test_against_voxel_projection():
    """Independent check: the CT projector on a voxel copy of the screw (0.4 mm)."""
    screw = Screw((-20, 3, 5), (1, 0.4, 0.3), 40, core_d=6, thread_d=6, head_d=10, head_len=4)
    step, shape = 0.4, (160, 120, 120)
    grid = np.stack(np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * step for n in shape],
                                indexing="ij"), -1) - np.array(screw.entry)
    z = grid @ screw.unit_axis
    r = np.linalg.norm(grid - z[..., None] * screw.unit_axis, axis=-1)
    metal = ((z >= 0) & (z <= 40) & (r <= 3)) | ((z >= -4) & (z < 0) & (r <= 5))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    volume = torch.tensor(metal * MU_TITANIUM, dtype=torch.float32, device=device)
    for angle in (0, 35, 90):
        voxel = project(volume, np.full(3, step), angle, step=0.2)[0]
        exact = project_screw(screw, angle) * MU_TITANIUM
        assert abs(voxel.sum() / exact.sum() - 1) < 0.02
        assert np.abs(voxel - exact).mean() < 0.05 * exact[exact > 0].mean()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
