"""Tests of the real-metal test. The real metal CTs are never opened here.

Run: python test_real_test.py              quick unit tests
     python real_test.py --simulated       rehearsal: metal written into normal CTs, saved as files, whole pipeline
"""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import real_test
from evaluate import iou
from label_objects import TYPES, find_objects, guess, load_hu, near_screw
from real_test import ANGLES, FALSE, MODELS, STYLES, false_types, groups

OUT = Path("results/real_test_simulated")
SOURCE = {"9001": "0014", "9002": "0020", "9003": "0021"}      # patients of the simulated test split
MASK = "data/ct/CTPelvic1K_dataset6_Anonymized_mask/dataset6_CLINIC_{}_mask_4label.nii.gz"


def make_ct(job):
    """One simulated metal patient as a file. Returns the truth: screws, extra screws, objects."""
    import nibabel as nib
    from placement import Bones, place
    from drr import load_mask, sacrum_view
    from screw import Screw
    from suggest_screw import CT
    from test_marking import load_hu as canonical_hu, write_screw
    name, source, n_screws = job
    mask, spacing = load_mask(MASK.format(source))
    ct = CT(canonical_hu(f"data/ct/CTPelvic1K_dataset6_data/dataset6_CLINIC_{source}_data.nii.gz"), mask, spacing)
    bones, rng, screws = Bones(MASK.format(source)), np.random.default_rng(int(name)), []
    for i in range(n_screws):
        for _ in range(20):
            s, _ = place(bones, "pelvic", 1 - 2 * (i % 2), rng, screws)
            if s:
                screws.append(s)
                break
    assert len(screws) == n_screws
    for s in screws:
        write_screw(ct, s, 9000)
    iso, truth = sacrum_view(MASK.format(source))["isocentre"], []

    def smooth(kind, start, end, d):
        start, end = iso + start, iso + end
        write_screw(ct, Screw(tuple(start), tuple(end - start), float(np.linalg.norm(end - start)), d, d, head_d=d, head_len=0), 9000)
        truth.append({"type": kind, "a": start.tolist(), "b": end.tolist()})
    smooth("pin/rod", np.array([35.0, 60, -45]), np.array([50.0, 65, 55]), 5.0)
    for k in range(3):
        smooth("staple", np.array([-10.0 + 12 * k, 78, -30]), np.array([-10.0 + 12 * k, 78, -18]), 2.0)
    low, high = iso + [-62, 58, -40], iso + [-50, 62, 40]          # plate 12 x 4 x 80 mm with two screws
    i, j = [np.rint(x / spacing + ct.middle).astype(int) for x in (low, high)]
    ct.hu[i[0]:j[0], i[1]:j[1], i[2]:j[2]] = 9000
    truth.append({"type": "plate", "a": ((low + high) / 2 - [0, 0, 38]).tolist(), "b": ((low + high) / 2 + [0, 0, 38]).tolist()})
    extra = []
    for z in (-20, 20):
        head = iso + [-56, 58, z]
        s = Screw(tuple(head), (0, -1, 0), 30.0, 3.5, 4.5, head_d=7.0, head_len=3.0)
        write_screw(ct, s, 9000)
        extra.append({"head_mm": head.tolist(), "tip_mm": s.tip.tolist()})
    (OUT / "ct").mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.rint(np.clip(ct.hu, -1024, 9000)).astype(np.int16), np.diag([*spacing, 1])), OUT / f"ct/{name}.nii")
    marked = [{"patient": name, "head_mm": np.asarray(s.entry).tolist(), "tip_mm": s.tip.tolist(),
               "design": {k: getattr(s, k) for k in ("core_d", "thread_d", "head_d", "head_len", "washer_d", "washer_len")}} for s in screws]
    return name, marked, extra, truth


def objects_of(job):
    """The entry which label_objects.py would save, with the types taken from the truth."""
    name, marked, extra, truth = job
    hu, spacing = load_hu(OUT / f"ct/{name}.nii")
    index, number, objects = find_objects(hu, spacing, marked)
    points, right = (index - (np.array(hu.shape) - 1) / 2) * spacing, 0
    for o in objects:
        p = points[number == o["id"]].mean(0)
        away = []
        for t in truth:
            a, b = np.array(t["a"]), np.array(t["b"])
            away.append(np.linalg.norm(p - a - np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a)))
        assert min(away) < 15, (name, o, "is far from all simulated metal")
        kind = truth[int(np.argmin(away))]["type"]
        right += o["type"] == kind
        o["type"] = kind
    return name, {"objects": objects, "extra_screws": extra, "done": True}, right


def rehearsal():
    from screw import Screw, camera, path_image, project_point
    from drr import sacrum_view
    truth_file = OUT / "truth.json"
    with ProcessPoolExecutor(2) as pool:
        if not truth_file.exists():
            made = list(pool.map(make_ct, [("9001", "0014", 1), ("9002", "0020", 2), ("9003", "0021", 0)]))
            truth_file.write_text(json.dumps({"patients": {n: {"extra": e, "objects": t} for n, _, e, t in made},
                                              "screws": [s for _, m, _, _ in made for s in m]}), encoding="utf-8")
        truth = json.loads(truth_file.read_text(encoding="utf-8"))
        marked = truth["screws"]
        jobs = [(n, [s for s in marked if s["patient"] == n], t["extra"], t["objects"]) for n, t in truth["patients"].items()]
        named = list(pool.map(objects_of, jobs))
    objects = {n: e for n, e, _ in named}
    print("metal pieces found:", {n: {t: sum(o["type"] == t for o in e["objects"]) for t in TYPES} for n, e in objects.items()},
          "| type guessed correctly:", sum(r for *_, r in named), "of", sum(len(e["objects"]) for e in objects.values()))
    for part in ("scenes", "images", "predictions"):            # always from zero, only in the simulated folder
        shutil.rmtree(OUT / part, ignore_errors=True)
    for file in ("started.json", "finished.json"):
        (OUT / file).unlink(missing_ok=True)
    real_test.SEPARATE = ("9002",)                              # stands for 0002 / 0009
    args = (list(SOURCE), lambda p: OUT / f"ct/{p}.nii", lambda p: MASK.format(SOURCE[p]), marked, objects, MODELS, OUT)
    scenes, covers, predictions, _ = real_test.pipeline(*args, {"simulated": True})

    # Labels: boxes from the standard diameters against boxes from the true diameters
    overlap, right, total = [], 0, 0
    designs = {n: [s["design"] | {"entry": s["head_mm"], "tip": s["tip_mm"]} for s in marked if s["patient"] == n] for n in SOURCE}
    for s, c in zip(scenes, covers):
        view, isocentre = sacrum_view(MASK.format(SOURCE[s["patient"]]), strict=False), None
        for x in s["screws"]:
            if x["kind"] == "pelvic" and s["black"] == 0:
                overlap.append((x, designs[s["patient"]][x["number"] - 1], s, view))
        # Hand-made false detections exactly on each simulated object, seen in this view
        for t in truth["patients"][s["patient"]]["objects"]:
            isocentre = view_of(s, view, marked)
            ends = project_point(np.array([t["a"], t["b"]]), s["angle_deg"], **isocentre)
            if (ends < 0).any() or (ends > 511).any() or np.linalg.norm(ends[1] - ends[0]) < 15:
                continue
            p = {"box": np.array([[600.0, 600, 610, 610]]), "score": np.array([0.9]), "points": ends[None]}
            kinds = false_types(s, c, p)
            col, row = np.rint(ends.mean(0)).astype(int)
            on = c[:, row, col]
            total += 1
            right += kinds[t["type"]] == 1 or on.sum() > 1      # where objects cross, both answers are correct
    assert total > 50 and right / total > 0.95, (right, total)
    ious = []
    for x, d, s, view in overlap:
        v = view_of(s, view, marked)
        axis = np.subtract(d["tip"], d["entry"])
        true = Screw(tuple(d["entry"]), tuple(axis), float(np.linalg.norm(axis)),
                     **{k: d[k] for k in ("core_d", "thread_d", "head_d", "head_len", "washer_d", "washer_len")})
        source, _, _, _, rays = camera(s["angle_deg"], **v)
        rows, cols = np.nonzero(path_image(true, source, rays, s["angle_deg"], v) > 0)
        ious.append(iou([np.add(x["box"], [0, 0, 1, 1])], [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]])[0, 0])
    print(f"false detections sorted correctly: {right} of {total} | box overlap, standard against true diameters: "
          f"median {np.median(ious):.2f}, lowest {min(ious):.2f} ({len(ious)} boxes)")
    assert min(ious) > 0.6

    # A finished test cannot be repeated; a changed state cannot go on
    for state, remove in (({"simulated": True}, False), ({"simulated": "changed"}, True)):
        if remove:
            (OUT / "finished.json").unlink()
        try:
            real_test.pipeline(*args, state)
        except SystemExit as stop:
            print("stopped as wanted:", stop)
        else:
            raise AssertionError("the test ran twice")
    print("passed: rehearsal")


def view_of(scene, view, marked):
    """The same shifted view as in real_test.prepare (repeatable random numbers)."""
    from drr import shift_view
    from scene import MAX_SHIFT, training_view
    rng = np.random.default_rng([real_test.SEED, int(scene["patient"]), int(scene["scene"][-2:])])
    screws = [real_test.as_screw(s) for s in marked if s["patient"] == scene["patient"]]
    if screws:
        return training_view(view, screws, scene["angle_deg"], rng)
    return shift_view(view, view["isocentre"], scene["angle_deg"], rng.uniform(-MAX_SHIFT, MAX_SHIFT))


# Unit tests
def test_protocol():
    assert len(ANGLES) == 12 and ANGLES[0] == -82.5 and ANGLES[-1] == 82.5 and len(MODELS) == 24 and len(STYLES) == 4


def test_near_screw():
    points = np.array([[50.0, 0, 0], [50, 7, 0], [-7, 0, 0], [-10, 0, 0], [101, 0, 0], [104, 0, 0]])
    assert near_screw(points, [0, 0, 0], [100, 0, 0]).tolist() == [True, False, True, False, True, False]


def test_guess():
    block = lambda *s: np.stack(np.meshgrid(*[np.arange(0, x, 0.8) for x in s], indexing="ij"), -1).reshape(-1, 3)
    assert [guess(block(*s))[0] for s in ((80, 15, 4), (120, 5, 5), (10, 4, 2))] == ["plate", "pin/rod", "staple"]


def test_false_types():
    covers = np.zeros((1 + len(TYPES), 512, 512), bool)
    covers[1, 90:110, 0:200], covers[2, 300:320, 0:200], covers[0, 200:220, 0:100] = True, True, True
    scene = {"screws": [{"box": [0, 200, 99, 219], "ignore": False}, {"box": [300, 0, 399, 19], "ignore": True}]}
    boxes = [[0, 200, 100, 220], [300, 0, 400, 20], [0, 90, 100, 110], [0, 300, 100, 320], [0, 400, 100, 420], [0, 205, 60, 240],
             [0, 90, 100, 110]]
    y = [210, 10, 100, 310, 410, 210, 100]
    p = {"box": np.array(boxes, float), "score": np.array([0.9, 0.9, 0.8, 0.8, 0.8, 0.7, 0.1]),
         "points": np.array([[[5.0, v], [55.0, v]] for v in y])}
    n = false_types(scene, covers, p)       # found screw, ignored screw and low confidence are not counted
    assert n == {**dict.fromkeys(FALSE, 0), "plate": 1, "pin/rod": 1, "no metal": 1, "on a marked screw": 1}


def test_groups():
    g = groups(["0000", "0002", "0003", "0009"], {"0000", "0002", "0009"})
    assert g["with screws, without 0002/0009"] == ["0000"] and g["without screws"] == ["0003"] and g["0002"] == ["0002"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("passed:", name)
