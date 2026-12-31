"""Name the other metal in the real CTs (plate, pin/rod, staple, other), needed to sort false detections.

Run: python label_objects.py         after mark_real.py is LOCKED -> annotations/real_objects.json
     python label_objects.py --demo  practice on a simulated patient (made by: real_test.py --simulated)

Every connected piece of metal has a colour = its type; the first type is only a guess from its shape.
Choose a type with a button, then click a piece to give it this type.
"Extra screw": click head, then tip, of every OTHER real screw (for example screws in plates). They
are "ignore": neither target nor false alarm. Undo removes the last one. DONE = patient checked.
Must be finished and locked before any model sees the real metal.
"""
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from mark_real import checksum, load_locked
from suggest_screw import METAL_HU

PATIENTS = [f"{i:04d}" for i in range(14)]
FILE, LOCK = Path("annotations/real_objects.json"), Path("annotations/real_objects.lock")
TYPES = ("plate", "pin/rod", "staple", "other")
COLOURS = {"plate": "#ffb000", "pin/rod": "#35c9ff", "staple": "#ff5fa2", "other": "#9be564"}
MIN_MM3 = 5.0                       # smaller specks are not listed
SCREW_RADIUS, HEAD_MM = 5.5, 8.0    # metal this close to a marked screw belongs to it


def load_hu(path):
    import nibabel as nib
    img = nib.load(path)
    turn = nib.io_orientation(img.affine)
    spacing = np.empty(3)
    spacing[turn[:, 0].astype(int)] = img.header.get_zooms()[:3]
    return nib.apply_orientation(img.get_fdata(dtype=np.float32, caching="unchanged"), turn), spacing


def near_screw(points, head, tip):
    head, tip = np.asarray(head, float), np.asarray(tip, float)
    length = np.linalg.norm(tip - head)
    axis = (tip - head) / length
    along = (points - head) @ axis
    away = np.linalg.norm(points - head - along[:, None] * axis, axis=1)
    return (away < SCREW_RADIUS) & (along > -HEAD_MM) & (along < length + 2)


def guess(points):
    """Type from the shape only: length and second width of the piece [mm]."""
    p = points - points.mean(0)
    size = np.ptp(p @ np.linalg.eigh(np.cov(p.T))[1][:, ::-1], axis=0) if len(p) > 3 else np.zeros(3)
    if size[0] < 20:
        return "staple", size
    return ("pin/rod" if size[1] < 12 else "plate"), size


def find_objects(hu, spacing, screws):
    """Connected metal without the marked screws. Returns voxel positions, object numbers, list.

    Deterministic, so the same numbers are found again in the test.
    """
    from drr import behind_body
    index = np.argwhere((hu > METAL_HU) & ~behind_body(hu, spacing))
    points = (index - (np.array(hu.shape) - 1) / 2) * spacing
    for s in screws:
        keep = ~near_screw(points, s["head_mm"], s["tip_mm"])
        index, points = index[keep], points[keep]
    if len(index) == 0:
        return index, np.zeros(0, int), []
    low = index.min(0)
    small = np.zeros(index.max(0) - low + 1, bool)
    small[tuple((index - low).T)] = True
    number = ndimage.label(small, np.ones((3, 3, 3)))[0][tuple((index - low).T)]
    order = np.argsort(number, kind="stable")
    index, number, points = index[order], number[order], points[order]
    starts = np.flatnonzero(np.r_[True, np.diff(number) > 0])
    new, objects = np.zeros(len(number), int), []
    for a, b in zip(starts, np.r_[starts[1:], len(number)]):
        if (b - a) * np.prod(spacing) >= MIN_MM3:
            kind, size = guess(points[a:b])
            objects.append({"id": len(objects) + 1, "voxels": int(b - a), "type": kind,
                            "size_mm": np.round(size, 1).tolist()})
            new[a:b] = len(objects)
    return index[new > 0], new[new > 0], objects


def load_objects(path=FILE, lock=LOCK):
    """Return {patient: entry}; fails if the file is not locked or was changed."""
    if not Path(lock).exists():
        raise RuntimeError("The other metal is not named and locked yet: run label_objects.py")
    if checksum(path) != json.loads(Path(lock).read_text(encoding="utf-8"))["sha256"]:
        raise RuntimeError(f"{path} was changed after locking")
    return json.loads(Path(path).read_text(encoding="utf-8"))["patients"]


class Namer:
    VIEWS = (("front view", 0, 2, 1), ("side view (front is right)", 1, 2, 0), ("from above (front is up)", 0, 1, 2))

    def __init__(self, patients, ct_path, screws, path, lock):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        self.patients, self.ct_path, self.screws = patients, ct_path, screws
        self.path, self.lock = Path(path), Path(lock)
        self.data = json.loads(self.path.read_text(encoding="utf-8"))["patients"] if self.path.exists() else {}
        self.locked, self.brush, self.message, self.first = self.lock.exists(), "plate", "", None
        self.fig = plt.figure(figsize=(17, 8.2))
        self.axes = [self.fig.add_axes([0.01 + 0.33 * i, 0.13, 0.32, 0.74]) for i in range(3)]
        actions = [(t, lambda t=t: self.choose(t)) for t in (*TYPES, "Extra screw")]
        actions += [("Undo screw", self.undo), ("< Previous", lambda: self.go(-1)), ("Next >", lambda: self.go(1)),
                    ("DONE", self.done), ("LOCK FILE", self.lock_file)]
        self.buttons = []
        for i, (text, action) in enumerate(actions):
            b = Button(self.fig.add_axes([0.01 + 0.0985 * i, 0.03, 0.093, 0.06]), text, color=COLOURS.get(text, "0.85"))
            b.on_clicked(lambda _, f=action: self.run(f))
            self.buttons.append(b)
        self.fig.canvas.mpl_connect("button_press_event", self.click)
        self.number = next((i for i, p in enumerate(patients) if not self.data.get(p, {}).get("done")), 0)
        self.open()

    def run(self, action):
        self.message = ""
        action()
        self.draw()

    @property
    def entry(self):
        return self.data[self.patients[self.number]]

    def open(self):
        p = self.patients[self.number]
        hu, self.spacing = load_hu(self.ct_path(p))
        self.middle = (np.array(hu.shape) - 1) / 2
        self.index, self.object, objects = find_objects(hu, self.spacing, [s for s in self.screws if s["patient"] == p])
        self.back = [hu.max(axis) for _, _, _, axis in self.VIEWS]
        self.data.setdefault(p, {"objects": objects, "extra_screws": [], "done": False})
        self.first = None
        self.draw()

    def choose(self, name):
        self.brush, self.first = name, None

    def go(self, step):
        self.number = (self.number + step) % len(self.patients)
        self.open()

    def editable(self):
        if self.locked:
            self.message = "The file is locked: only viewing."
        return not self.locked

    def undo(self):
        if self.editable() and self.entry["extra_screws"]:
            self.entry["extra_screws"].pop()

    def save(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        new = self.path.with_suffix(".tmp")
        new.write_text(json.dumps({"coordinates": "mm from the CT centre, +x right, +y front, +z head",
                                   "patients": self.data}, indent=1), encoding="utf-8")
        os.replace(new, self.path)

    def done(self):
        if self.editable():
            self.entry["done"] = True
            self.save()
            rest = [i for i, p in enumerate(self.patients) if not self.data.get(p, {}).get("done")]
            if rest:
                self.number = rest[0]
                self.open()
            else:
                self.message = "All patients are done. Check again or press LOCK FILE."

    def lock_file(self):
        if not self.editable():
            return
        missing = [p for p in self.patients if not self.data.get(p, {}).get("done")]
        if missing:
            self.message = f"Cannot lock, not done yet: {', '.join(missing)}"
        elif time.time() - getattr(self, "asked", 0) > 10:
            self.asked, self.message = time.time(), "This is final. Press LOCK FILE again within 10 seconds to lock."
        else:
            self.save()
            self.lock.write_text(json.dumps({"sha256": checksum(self.path), "locked": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                 encoding="utf-8")
            for p in (self.path, self.lock):
                os.chmod(p, stat.S_IREAD)
            self.locked, self.message = True, "LOCKED."

    def click(self, event):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes in self.axes and event.button == 1 and not (toolbar and toolbar.mode):
            self.run(lambda: self.pick(self.axes.index(event.inaxes), event.xdata, event.ydata))

    def pick(self, view, x, y):
        """Use the metal nearest to the click (at most 4 mm away); its depth comes from the metal itself."""
        if not self.editable() or len(self.index) == 0:
            return
        _, i, j, axis = self.VIEWS[view]
        mm = (self.index - self.middle) * self.spacing
        away = np.hypot(mm[:, i] - x, mm[:, j] - y)
        if away.min() > 4:
            self.message = "No metal here."
            return
        column = away < away.min() + 0.5
        if self.brush == "Extra screw":
            point = np.median(mm[column], axis=0)
            point[[i, j]] = x, y
            if self.first is None:
                self.first, self.message = point, "Now click the tip."
            else:
                self.entry["extra_screws"].append({"head_mm": np.round(self.first, 2).tolist(),
                                                   "tip_mm": np.round(point, 2).tolist()})
                self.first = None
        else:
            ids, count = np.unique(self.object[column], return_counts=True)
            self.entry["objects"][ids[count.argmax()] - 1]["type"] = self.brush
        self.entry["done"] = False

    def draw(self):
        from matplotlib.colors import to_rgb
        colour = np.array([(0, 0, 0)] + [to_rgb(COLOURS[o["type"]]) for o in self.entry["objects"]])
        for ax, (name, i, j, axis), back in zip(self.axes, self.VIEWS, self.back):
            ax.clear()
            image = np.repeat((np.clip((back.T + 200) / 2200, 0, 1) * 0.6)[..., None], 3, 2)
            image[self.index[:, j], self.index[:, i]] = colour[self.object]
            w, h = self.middle[i] * self.spacing[i], self.middle[j] * self.spacing[j]
            ax.imshow(image, origin="lower", extent=(-w, w, -h, h))
            for s in self.entry["extra_screws"]:
                a, b = s["head_mm"], s["tip_mm"]
                ax.plot([a[i], b[i]], [a[j], b[j]], "-", color="white", lw=1.5)
                ax.plot(a[i], a[j], "o", color="white", ms=5)
            for s in self.screws:
                if s["patient"] == self.patients[self.number]:
                    a, b = s["head_mm"], s["tip_mm"]
                    ax.plot([a[i], b[i]], [a[j], b[j]], "-", color="#ff3030", lw=2)
            ax.set_title(name)
            ax.axis("off")
        count = {t: sum(o["type"] == t for o in self.entry["objects"]) for t in TYPES}
        finished = sum(d.get("done", False) for d in self.data.values())
        self.fig.suptitle(f"{'LOCKED   ' if self.locked else ''}Patient {self.patients[self.number]} "
                          f"[{'done' if self.entry['done'] else 'open'}]   {finished} of {len(self.patients)} done   |   "
                          f"click gives: {self.brush.upper()}   |   " + ", ".join(f"{v} {k}" for k, v in count.items())
                          + f", {len(self.entry['extra_screws'])} extra screws (white)   |   red = marked screws, not part of this\n"
                          + self.message, fontsize=12)
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    if "--demo" in sys.argv:
        folder = Path("results/real_test_simulated")
        truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
        tool = Namer(list(truth["patients"]), lambda p: folder / f"ct/{p}.nii", truth["screws"],
                     folder / "demo_objects.json", folder / "demo_objects.lock")
    else:
        tool = Namer(PATIENTS, lambda p: f"data/ct/CTPelvic1K_dataset7_data/dataset7_CLINIC_metal_{p}_data.nii.gz",
                     load_locked(), FILE, LOCK)
    plt.show()
