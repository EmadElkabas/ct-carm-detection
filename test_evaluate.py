"""Unit tests of the evaluation with hand-made predictions. Run: python test_evaluate.py"""
import numpy as np

from evaluate import average_precision, iou, score


def screw(x, kind="pelvic", **kw):
    return {"kind": kind, "ignore": False, "box": [x, 100, x + 99, 119], "head": [x + 5, 110], "tip": [x + 95, 110],
            "head_visible": True, "tip_visible": True, "use_angle": True, **kw}


def prediction(*rows):              # x, score, head, tip
    return {"box": np.array([[x, 100, x + 100, 120] for x, *_ in rows], float).reshape(-1, 4),
            "score": np.array([r[1] for r in rows]), "points": np.array([r[2:] for r in rows], float).reshape(-1, 2, 2)}


def test_iou():                     # 50 % shifted: 50 / 150 = 1/3
    assert np.isclose(iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0], 1 / 3)


def test_perfect_and_shifted_point():   # tip 32 px too far: 32 * 0.3125 = 10 mm
    r = score([{"screws": [screw(0)], "rod_boxes": []}], [prediction((0, 0.9, (5, 110), (127, 110)))])["all"]
    assert r["mAP50"] == 1 and r["recall"] == 1 and r["false per image"] == 0
    assert np.isclose(r["head error median [mm]"], 0) and np.isclose(r["tip error median [mm]"], 10)
    assert r["angle error median [deg]"] < 1e-3 and r["head/tip swapped"] == 0


def test_swapped():                 # swapped points: error 90 px, but the line angle is right
    r = score([{"screws": [screw(0)], "rod_boxes": []}], [prediction((0, 0.9, (95, 110), (5, 110)))])["all"]
    assert r["head/tip swapped"] == 1 and np.isclose(r["head error median [mm]"], 28.125)
    assert r["angle error median [deg]"] < 1e-3


def test_both_points_at_one_end():  # not counted as swapped
    r = score([{"screws": [screw(0)], "rod_boxes": []}], [prediction((0, 0.9, (94, 110), (90, 110)))])["all"]
    assert r["angle below 5 deg"] == 0      # the line would fit, but it does not count
    assert r["both points at one end"] == 1 and r["head/tip swapped"] == 0


def test_types_ignore_and_false():
    scene = {"screws": [screw(0), screw(200, "pedicle"), screw(350, ignore=True)], "rod_boxes": [[0, 300, 100, 320]]}
    p = prediction(*[(x, 0.9, (x + 5, 110), (x + 95, 110)) for x in (0, 200, 350)], (0, 0.8, (5, 310), (95, 310)))
    p["box"][3, [1, 3]] = 300, 320          # a rod detected as screw
    r = score([scene], [p])
    assert r["all"]["screws"] == 2 and r["pelvic"]["screws"] == 1 and r["pedicle"]["recall"] == 1
    assert all(r[k]["false per image"] == 1 and r[k]["false on rods"] == 1 for k in r)


def test_average_precision():       # right, wrong, right: precision 1 up to recall 0.5, then 2/3
    ap = average_precision([0.9, 0.8, 0.7], [1, 0, 1], 2)
    assert np.isclose(ap, (51 * 1 + 50 * 2 / 3) / 101)


def test_missed_and_empty():
    r = score([{"screws": [screw(0)], "rod_boxes": []}, {"screws": [], "rod_boxes": []}],
              [prediction(), prediction((0, 0.5, (5, 110), (95, 110)))])["all"]
    assert r["angle below 5 deg"] == 0 and r["angle targets"] == 1     # missed = failed
    assert r["recall"] == 0 and r["mAP50"] == 0 and r["false per image"] == 0.5


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
