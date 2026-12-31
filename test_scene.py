"""Unit tests of labels, borders and shifted views. Run: python test_scene.py"""
import numpy as np

from drr import N_PIX, camera, shift_view, uncut_pixels
from scene import MIN_AXIS_PX, add_screws, make_label
from screw import MU_TITANIUM, Screw, path_image, screw_path

VIEW = {"isocentre": np.zeros(3), "pix_mm": 0.3125 * 1000 / 600}    # 0.3125 mm per pixel
SCREW = Screw((-40, 0, 0), (1, 0, 0), 80, core_d=6, thread_d=6, head_len=4)


def label(view, angle=0, visible=None):
    source, _, _, _, rays = camera(angle, **view)
    visible = np.ones((N_PIX, N_PIX), bool) if visible is None else visible
    return make_label(SCREW, screw_path(SCREW, source, rays), angle, view, visible)


def test_full_screw():              # 80 mm / 0.3125 = 256 px
    x = label(VIEW)
    assert np.isclose(x["length_px"], 256) and x["use_angle"]


def test_cut_screw():               # view 70 mm to the right: head at -110 mm is outside
    x = label(shift_view(VIEW, (0, 0, 0), 0, 70))
    assert not x["head_visible"] and x["tip_visible"] and not x["use_angle"]
    assert x["box"][0] == 0 and np.isclose(x["length_px"], 256)
    assert abs(x["box"][2] - (255.5 - 30 / 0.3125)) < 3        # tip 30 mm left of the middle


def test_hidden_by_border():
    visible = np.ones((N_PIX, N_PIX), bool)
    visible[:, 300:] = False
    x = label(VIEW, visible=visible)
    assert x["head_visible"] and not x["tip_visible"] and x["box"][2] == 299


def test_along_the_beam():          # 90 deg: both points in the middle
    x = label(VIEW, 90)
    assert x["length_px"] < 1 < MIN_AXIS_PX and x["along_beam"] and not x["use_angle"]
    assert x["box"] is not None     # still a detection target


def test_added_metal():             # 6 mm titanium replaces 6 mm water: 6 * (0.29 - 0.02)
    one = np.ones((2, 2))
    total, maximum, average = add_screws((4 * one, 0.03 * one, 0.01 * one, 400 * one), [6 * one], [0.02])
    assert np.allclose(total, 4 + 6 * 0.27) and np.allclose(maximum, MU_TITANIUM)
    assert np.allclose(average, (4 + 6 * 0.27) / 400)
    # in pure air the average must not jump: 6 * 0.29 / 400
    average = add_screws((0 * one, 0 * one, 0 * one, 400 * one), [6 * one], [0.0])[2]
    assert np.allclose(average, 6 * 0.29 / 400)


def test_capped_and_blurred_metal():    # 0.08 per mm: 6 * (0.08 - 0.02) = 0.36
    path = np.zeros((101, 101))
    path[40:61] = 6
    raw = (np.full((101, 101), 4.0), np.full((101, 101), 0.03), np.full((101, 101), 0.01), np.full((101, 101), 400.0))
    total, maximum, _ = add_screws(raw, [path], [0.02], metal_mu=0.08, blur_px=2)
    assert np.isclose(total[50, 50], 4.36) and np.isclose(maximum[50, 50], 0.08, atol=1e-4)
    assert np.isclose((total - 4).sum(), 21 * 101 * 0.36)       # blur moves metal, keeps the amount
    assert 4 < total[38, 50] < 4.18


def test_fast_path_image():         # cropped calculation = full calculation
    screw = Screw((-60, 5, 9), (1, 0.5, 0.4), 90, 5, 7.3, washer_d=13, washer_len=1.5, cannula_d=2.8)
    for angle in (-70, 0, 40, 90):
        source, _, _, _, rays = camera(angle, **VIEW)
        assert np.allclose(path_image(screw, source, rays, angle, VIEW), screw_path(screw, source, rays))


def test_uncut_pixels():            # CT 100 mm high: visible to 50 / (1 + 230/600) = 36.1 mm
    rows = uncut_pixels(VIEW, (512, 512, 101), np.ones(3), 0)[:, 256]
    assert abs(rows.sum() * 0.3125 / 2 - 36.1) < 0.4
    # round field 200 mm wide: columns up to 95 mm from the CT axis, here all 80 mm
    assert uncut_pixels(VIEW, (200, 200, 900), np.ones(3), 0).all()
    cut = uncut_pixels(shift_view(VIEW, (0, 0, 0), 0, 40), (200, 200, 900), np.ones(3), 0)
    assert cut[:, 0].all() and not cut[:, -1].any()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
