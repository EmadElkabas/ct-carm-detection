"""Tests of the two secondary results, on simulated data only. The real metal CTs are never opened.

Run: python test_real_test_secondary.py
Uses the rehearsal of real_test.py and a second small one with washers (results/real_test_simulated_washer).
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import real_test
import test_real_test as base
from evaluate import iou
from real_test_free import found_in, result as free_result
from real_test_views import PRIMARY_MODELS, load_predictions, load_scenes, open_real, relabel
from real_test_washer import new_scenes, result as washer_result, with_washer

REHEARSAL, WASHER_OUT = Path("results/real_test_simulated"), Path("results/real_test_simulated_washer")
FREE_TEST = {"9001": (1,), "9003": (1, 2)}                          # simulated plate screws stand for free ones


def fake_source(folder, source, patients, boxes_of):
    """A copy of saved labels with invented predictions: boxes_of(scene) -> list of boxes (x0, y0, x1, y1, inclusive)."""
    scenes, _ = load_scenes(source, patients)
    for part in ("scenes", "images"):
        (folder / part).mkdir(parents=True)
    for p in patients:
        shutil.copy(source / "scenes" / f"{p}.json", folder / "scenes")
        shutil.copy(source / "images" / f"{p}_covers.npz", folder / "images")
    (folder / "predictions").mkdir()
    for m in PRIMARY_MODELS:
        data = {}
        for style in real_test.STYLES:
            for i, s in enumerate(scenes):
                b = np.array([np.add(x, [0, 0, 1, 1]) for x in boxes_of(s)], float).reshape(-1, 4)
                data |= {f"{style}|{i}|box": b, f"{style}|{i}|score": np.full(len(b), 0.9),
                         f"{style}|{i}|points": np.stack([b[:, :2], b[:, 2:]], 1)}
        np.savez(folder / "predictions" / f"{m}.npz", **data)


def test_found_in():
    scene = {"screws": [{"box": [0, 0, 99, 19], "number": 1, "ignore": False}, {"box": [0, 100, 99, 119], "number": 2, "ignore": True},
                        {"box": [0, 200, 99, 219], "number": 3, "ignore": True}]}
    boxes = np.array([[0, 100, 100, 120], [0, 200, 40, 220], [0, 200, 100, 220]], float)
    p = {"box": boxes, "score": np.array([0.9, 0.8, 0.2])}          # hit, box too small, confidence too low
    assert found_in(scene, p, {2, 3}) == {2}
    assert found_in(scene, p, {3}) == set() and found_in(scene, p, set()) == set()


def simulated(folder, sources):
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    labels = {}
    for p, source in sources.items():
        saved, _ = load_scenes(folder, [p])
        marked = [s for s in truth["screws"] if s["patient"] == p]
        numbers = [i for i, s in enumerate(marked, 1) if s["design"]["washer_d"] > 0]
        labels[p] = (relabel(p, folder / f"ct/{p}.nii", base.MASK.format(source), marked, truth["patients"][p]["extra"], saved,
                             with_washer(numbers)), numbers)
    return truth, labels


def test_free():
    truth, labels = simulated(REHEARSAL, base.SOURCE)               # also: all saved labels are repeated exactly
    n_marked = {p: sum(s["patient"] == p for s in truth["screws"]) for p in base.SOURCE}
    areas, patients = {p: v for p, (v, _) in labels.items()}, list(base.SOURCE)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rows = free_result(REHEARSAL, patients, FREE_TEST, n_marked, areas, PRIMARY_MODELS, t / "real predictions")
        scenes, _ = load_scenes(REHEARSAL, patients)                # counted a second time in another way
        for r in rows:
            found = load_predictions(REHEARSAL, r["model"], len(scenes))[r["tested on"]]
            views = hits = 0
            for s, p in zip(scenes, found):
                x = [x for x in s["screws"] if s["patient"] == r["patient"] and x["number"] == n_marked[r["patient"]] + r["extra screw"]]
                if x and areas[s["patient"]][int(s["scene"][-2:])][x[0]["number"]]["area"] >= 150:
                    views += 1
                    good = p["box"][p["score"] >= 0.25]
                    hits += len(good) > 0 and iou(good, [np.add(x[0]["box"], [0, 0, 1, 1])]).max() >= 0.5
            assert views == r["views"] and r["found"] <= hits <= r["found"] + 1, r
        # Invented predictions with known answers: all screws found / only extra screw 1 / nothing
        pick = {"all": lambda s, x: True, "first": lambda s, x: x["number"] == n_marked[s["patient"]] + 1, "none": lambda s, x: False}
        for name, use in pick.items():
            fake_source(t / name, REHEARSAL, patients, lambda s: [x["box"] for x in s["screws"] if use(s, x)])
            for r in free_result(t / name, patients, FREE_TEST, n_marked, areas, PRIMARY_MODELS, t / f"{name} result"):
                expected = {"all": r["views"], "none": 0, "first": r["views"] if r["extra screw"] == 1 else r["found"]}[name]
                assert r["views"] > 0 and r["found"] == expected, (name, r)


def make_washer_rehearsal():
    """Two simulated patients, each with one pelvic screw with washer, through the frozen pipeline."""
    from screw import random_design
    with_one = [str(n) for n in range(9100, 9200) if random_design("pelvic", np.random.default_rng(n)).get("washer_d", 0) > 0]
    sources = dict(zip(with_one, ("0014", "0020")))
    if (WASHER_OUT / "finished.json").exists():
        return sources
    base.OUT = WASHER_OUT
    made = [base.make_ct((n, s, 1)) for n, s in sources.items()]
    for _, m, _, t in made:                 # the washer ring is a piece of its own, named "other" as in the real patients
        head, tip = np.array(m[0]["head_mm"]), np.array(m[0]["tip_mm"])
        t.append({"type": "other", "a": head.tolist(), "b": (head + (tip - head) / np.linalg.norm(tip - head)).tolist()})
    marked = [s for _, m, _, _ in made for s in m]
    (WASHER_OUT / "truth.json").write_text(json.dumps({"patients": {n: {"extra": e, "objects": t} for n, _, e, t in made},
                                                       "screws": marked}), encoding="utf-8")
    objects = {n: e for n, e, _ in map(base.objects_of, made)}
    real_test.pipeline(list(sources), lambda p: WASHER_OUT / f"ct/{p}.nii", lambda p: base.MASK.format(sources[p]), marked, objects,
                       PRIMARY_MODELS, WASHER_OUT, {"simulated": True})
    return sources


def test_washer():
    sources = make_washer_rehearsal()
    truth, labels = simulated(WASHER_OUT, sources)
    washer, labels = {p: tuple(n) for p, (_, n) in labels.items()}, {p: v for p, (v, _) in labels.items()}
    assert all(n == (1,) for n in washer.values()), washer
    patients, scenes = list(sources), load_scenes(WASHER_OUT, list(sources))[0]
    new = new_scenes(scenes, washer, labels)
    # Only boxes of washer screws change, and they come closer to the box of the true screw
    before, after = [], []
    from drr import sacrum_view
    from screw import Screw, camera, path_image
    for a, b in zip(scenes, new):
        for x, y in zip(a["screws"], b["screws"]):
            assert {k: v for k, v in x.items() if k != "box"} == {k: v for k, v in y.items() if k != "box"}
            assert x["kind"] == "pelvic" or x["box"] == y["box"]
            if x["kind"] == "pelvic" and a["black"] == 0:
                s = next(s for s in truth["screws"] if s["patient"] == a["patient"])
                axis = np.subtract(s["tip_mm"], s["head_mm"])
                true = Screw(tuple(s["head_mm"]), tuple(axis), float(np.linalg.norm(axis)), **s["design"])
                view = base.view_of(a, sacrum_view(base.MASK.format(sources[a["patient"]]), strict=False), truth["screws"])
                rays = camera(a["angle_deg"], **view)
                r, c = np.nonzero(path_image(true, rays[0], rays[4], a["angle_deg"], view) > 0)
                box = [[c.min(), r.min(), c.max() + 1, r.max() + 1]]
                before.append(iou([np.add(x["box"], [0, 0, 1, 1])], box)[0, 0])
                after.append(iou([np.add(y["box"], [0, 0, 1, 1])], box)[0, 0])
    print(f"box overlap with the true screw: without washer median {np.median(before):.2f}, lowest {min(before):.2f} | "
          f"with washer {np.median(after):.2f}, {min(after):.2f} ({len(after)} boxes)")
    assert np.median(after) > np.median(before) and min(after) > 0.8
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        washer_result(WASHER_OUT, patients, washer, labels, set(patients), PRIMARY_MODELS, t / "real predictions")
        # Invented predictions exactly on the washer boxes: perfect with washer, not without
        boxes = {s["scene"]: [x["box"] for x in s["screws"] if x["kind"] == "pelvic"] for s in new}
        fake_source(t / "fake", WASHER_OUT, patients, lambda s: boxes[s["scene"]])
        scenes_, covers = load_scenes(t / "fake", patients)
        real_test.report(scenes_, covers, {m: load_predictions(t / "fake", m, len(scenes_)) for m in PRIMARY_MODELS}, set(patients), t / "fake")
        r = washer_result(t / "fake", patients, washer, labels, set(patients), PRIMARY_MODELS, t / "fake result")
        assert all(x["recall"] == 1 and x["mAP50-95"] == 1 and x["false detections"] == 0 for x in r["with_washer"] if x["screws"])
        assert all(x["mAP50-95"] < 1 for x in r["without_washer"] if x["screws"])
        # A main table that does not fit the predictions is refused
        (t / "fake" / "table.csv").write_text("changed\n", encoding="utf-8")
        try:
            washer_result(t / "fake", patients, washer, labels, set(patients), PRIMARY_MODELS, t / "refused")
        except RuntimeError as stop:
            print("stopped as wanted:", stop)
        else:
            raise AssertionError("a changed main result was accepted")


def test_wrong_view_is_refused():
    truth = json.loads((REHEARSAL / "truth.json").read_text(encoding="utf-8"))
    saved, _ = load_scenes(REHEARSAL, ["9001"])
    saved[0]["screws"][0]["box"][0] += 1
    try:
        relabel("9001", REHEARSAL / "ct/9001.nii", base.MASK.format("0014"), [s for s in truth["screws"] if s["patient"] == "9001"],
                truth["patients"]["9001"]["extra"], saved)
    except RuntimeError as stop:
        print("stopped as wanted:", stop)
    else:
        raise AssertionError("a wrong view was accepted")


def test_not_before_the_main_test():
    if Path("results/real_test/finished.json").exists():
        return
    for name in ("free", "washer"):
        try:
            open_real(Path(f"results/real_test_{name}"))
        except SystemExit as stop:
            print("stopped as wanted:", stop)
        else:
            raise AssertionError("started before the main test")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("passed:", name, flush=True)
