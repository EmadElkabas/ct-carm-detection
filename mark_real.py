"""Mark head and tip of the real screws in 3D (rules: KEYPOINTS.md).

Run:   python mark_real.py           the 9 real screws -> annotations/real_screws.json
       python mark_real.py --demo    practice on simulated screws (nothing real is opened)

Views: 1 along the screw from above, 2 along the screw from the side, 3 across the screw at the
active point. Or press "Views" for normal axial / coronal / sagittal slices.
Left click moves the active point (large marker). Keys: h / t = head / tip active, left / right = move
0.5 mm along the screw, up / down = scroll through the slices of all views, r = back to the suggestion.
"""
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

SCREWS = {"0000": 1, "0001": 1, "0002": 1, "0004": 1, "0008": 2, "0009": 2, "0012": 1}
FILE, LOCK = Path("annotations/real_screws.json"), Path("annotations/real_screws.lock")
COLOURS = {"head": "#35c9ff", "tip": "#ffb000"}


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_locked(path=FILE, lock=LOCK):
    """Return the marked screws; fails if they are not locked or were changed later."""
    if not Path(lock).exists():
        raise RuntimeError("The real screws are not locked yet: run mark_real.py")
    if checksum(path) != json.loads(Path(lock).read_text(encoding="utf-8"))["sha256"]:
        raise RuntimeError(f"{path} was changed after locking")
    return json.loads(Path(path).read_text(encoding="utf-8"))["screws"]


def load_real(patient):
    import nibabel as nib
    from drr import load_mask
    from suggest_screw import CT
    root = "data/ct/CTPelvic1K_dataset7_"
    img = nib.load(f"{root}data/dataset7_CLINIC_metal_{patient}_data.nii.gz")
    hu = nib.apply_orientation(img.get_fdata(dtype=np.float32, caching="unchanged"), nib.io_orientation(img.affine))
    return CT(hu, *load_mask(f"{root}mask/CLINIC_metal_{patient}_mask_4label.nii.gz"))


class Marker:
    """State and drawing of the tool. `loader(patient)` returns the CT."""

    def __init__(self, screws, loader, path, lock):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        self.loader, self.path, self.lock = loader, Path(path), Path(lock)
        self.items = [{"patient": p, "number": i + 1, "status": "open"} for p, n in screws.items() for i in range(n)]
        if self.path.exists():
            self.items = json.loads(self.path.read_text(encoding="utf-8"))["screws"]
        self.locked = self.lock.exists()
        self.ct, self.patient = None, None
        self.active, self.mode, self.bright, self.scroll, self.message = "head", "screw", False, 0.0, ""
        self.fig = plt.figure(figsize=(17, 8.2))
        for key in ("keymap.home", "keymap.back", "keymap.forward"):    # r and arrows are used here
            plt.rcParams[key] = []
        self.axes = [self.fig.add_axes([0.01 + 0.33 * i, 0.17, 0.32, 0.70]) for i in range(3)]
        self.buttons = []
        for i, (text, action) in enumerate([
                ("Head", lambda: self.choose("head")), ("Tip", lambda: self.choose("tip")), ("Views", self.change_mode),
                ("Brightness", self.change_brightness), ("Reset", self.reset), ("< Previous", lambda: self.go(-1)),
                ("Next >", lambda: self.go(1)), ("ACCEPT", lambda: self.accept("accepted")),
                ("Accept, uncertain", lambda: self.accept("uncertain")), ("LOCK FILE", self.lock_file)]):
            button = Button(self.fig.add_axes([0.01 + 0.0985 * i, 0.03, 0.093, 0.06]), text)
            button.on_clicked(lambda _, f=action: self.run(f))
            self.buttons.append(button)
        self.fig.canvas.mpl_connect("button_press_event", self.click)
        self.fig.canvas.mpl_connect("key_press_event", self.key)
        self.index = next((i for i, x in enumerate(self.items) if x["status"] == "open"), 0)
        self.open_item()

    def run(self, action):
        self.message = ""
        action()
        self.draw()

    @property
    def item(self):
        return self.items[self.index]

    def open_item(self):
        """Load the CT if needed and calculate the suggestions of this patient once."""
        x = self.item
        if self.patient != x["patient"]:
            self.fig.suptitle(f"Loading patient {x['patient']} ...")
            self.fig.canvas.draw()
            self.ct = None
            self.ct, self.patient = self.loader(x["patient"]), x["patient"]
        same = [y for y in self.items if y["patient"] == x["patient"]]
        if any("suggested" not in y for y in same):
            from suggest_screw import suggest
            found = suggest(self.ct, len(same))
            top = np.argwhere(self.ct.mask[::4, ::4, ::4] == 1).mean(0) * 4
            centre = (top - self.ct.middle) * self.ct.spacing
            for i, y in enumerate(same):
                f = found[i] if i < len(found) else {"head": centre + [40, 0, 0], "tip": centre,
                                                     "note": "NOTHING FOUND: please place both points"}
                y["suggested"] = {"head_mm": np.round(f["head"], 2).tolist(), "tip_mm": np.round(f["tip"], 2).tolist()}
                y["note"] = f["note"]
                y.update(y["suggested"])
        self.active, self.scroll = "head", 0.0
        self.draw()

    # Actions
    def choose(self, name):
        self.active, self.scroll = name, 0.0

    def change_mode(self):
        self.mode, self.scroll = ("slices" if self.mode == "screw" else "screw"), 0.0

    def change_brightness(self):
        self.bright = not self.bright

    def go(self, step):
        self.index = (self.index + step) % len(self.items)
        self.open_item()

    def editable(self):
        if self.locked:
            self.message = "The file is locked: only viewing."
        return not self.locked

    def move(self, point):
        if self.editable():
            self.item[f"{self.active}_mm"] = np.round(point, 2).tolist()
            self.item["status"], self.scroll = "open", 0.0

    def reset(self):
        if self.editable():
            self.item.update(self.item["suggested"], status="open")

    def accept(self, status):
        if not self.editable():
            return
        self.item["status"] = status
        self.save()
        rest = [i for i, x in enumerate(self.items) if x["status"] == "open"]
        if rest:
            self.index = rest[0]
            self.open_item()
        else:
            self.message = "All screws are marked. Check them again or press LOCK FILE."

    def save(self):
        self.path.parent.mkdir(exist_ok=True)
        text = json.dumps({"coordinates": "mm from the CT centre, +x right, +y front, +z head", "screws": self.items}, indent=1)
        new = self.path.with_suffix(".tmp")
        new.write_text(text, encoding="utf-8")
        os.replace(new, self.path)

    def lock_file(self):
        if not self.editable():
            return
        missing = sum(x["status"] == "open" for x in self.items)
        if missing:
            self.message = f"Cannot lock: {missing} screw(s) not accepted yet."
        elif self.message_lock_asked():
            self.save()
            self.lock.write_text(json.dumps({"sha256": checksum(self.path), "locked": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                 encoding="utf-8")
            for p in (self.path, self.lock):
                os.chmod(p, stat.S_IREAD)
            self.locked, self.message = True, "LOCKED. The points can no longer be changed."

    def message_lock_asked(self):
        """The first press only warns, the second within 10 seconds locks."""
        sure = time.time() - getattr(self, "asked", 0) < 10
        self.asked = time.time()
        if not sure:
            self.message = "This is final. Press LOCK FILE again within 10 seconds to lock."
        return sure

    # Mouse and keys
    def click(self, event):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes in self.axes and event.button == 1 and not (toolbar and toolbar.mode):
            origin, right, up = self.planes[self.axes.index(event.inaxes)]
            self.run(lambda: self.move(origin + event.xdata * right + event.ydata * up))

    def key(self, event):
        head, tip = np.array(self.item["head_mm"]), np.array(self.item["tip_mm"])
        along = (tip - head) / max(np.linalg.norm(tip - head), 1e-6)
        actions = {"h": lambda: self.choose("head"), "t": lambda: self.choose("tip"), "r": self.reset,
                   "left": lambda: self.move(np.array(self.item[f"{self.active}_mm"]) - 0.5 * along),
                   "right": lambda: self.move(np.array(self.item[f"{self.active}_mm"]) + 0.5 * along),
                   "up": lambda: setattr(self, "scroll", self.scroll + 0.5),
                   "down": lambda: setattr(self, "scroll", self.scroll - 0.5)}
        if event.key in actions:
            self.run(actions[event.key])

    # Drawing
    def draw(self):
        from scipy.ndimage import map_coordinates
        x = self.item
        head, tip = np.array(x["head_mm"]), np.array(x["tip_mm"])
        point = head if self.active == "head" else tip
        length = np.linalg.norm(tip - head)
        if self.mode == "screw":
            a = (tip - head) / max(length, 1e-6)
            p = np.cross([0, 0, 1.0], a)
            p = p / np.linalg.norm(p) if np.linalg.norm(p) > 1e-3 else np.array([0, 1.0, 0])
            q = np.cross(a, p)
            if q[2] < 0:
                p, q = -p, -q
            self.planes = [(head, a, p), (head, a, q), (point, p, q)]
            sizes = [((-25, length + 25), (-(length + 50) / 2, (length + 50) / 2))] * 2 + [((-20, 20), (-20, 20))]
            names = ["1: along the screw, from above", "2: along the screw, from the side", f"3: across the screw at the {self.active}"]
        else:
            X, Y, Z = np.eye(3)
            self.planes = [(point, X, Y), (point, X, Z), (point, Y, Z)]
            sizes = [((-90, 90), (-90, 90))] * 3
            names = ["axial (front is up)", "coronal (head is up)", "sagittal (head is up)"]
        low, high = (500, 8000) if self.bright else (-200, 2500)
        for ax, (origin, right, up), (xr, yr), name in zip(self.axes, self.planes, sizes, names):
            ax.clear()
            normal = np.cross(right, up)
            step = (xr[1] - xr[0]) / 400
            xs, ys = np.arange(xr[0], xr[1], step), np.arange(yr[0], yr[1], step)
            points = origin + self.scroll * normal + xs[None, :, None] * right + ys[:, None, None] * up
            i = np.moveaxis(points / self.ct.spacing + self.ct.middle, -1, 0)
            ax.imshow(map_coordinates(self.ct.hu, i, order=1, cval=-1000), cmap="gray", vmin=low, vmax=high,
                      origin="lower", extent=(*xr, *yr))
            shown = {k: ((v - origin) @ right, (v - origin) @ up, abs((v - origin) @ normal - self.scroll))
                     for k, v in (("head", head), ("tip", tip))}
            ax.plot(*[[shown["head"][j], shown["tip"][j]] for j in (0, 1)], color="#ff5050", lw=0.6)
            for k, (px, py, away) in shown.items():
                ax.plot(px, py, "+" if k == self.active else "x", color=COLOURS[k], ms=22 if k == self.active else 10,
                        mew=1.4, alpha=1 if away < 2 else 0.35)
            ax.set(xlim=xr, ylim=yr, title=name)
            ax.axis("off")
        done = sum(y["status"] != "open" for y in self.items)
        self.fig.suptitle(
            f"{'LOCKED   ' if self.locked else ''}Patient {x['patient']}, screw {x['number']}   [{x['status']}]   {done} of "
            f"{len(self.items)} done   |   active: {self.active.upper()} (blue = head, orange = tip)   |   shaft length "
            f"{length:.1f} mm, slice {self.scroll:+.1f} mm\n{self.message or x.get('note', '')}", fontsize=12)
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    if "--demo" in sys.argv:
        from test_marking import simulated
        tool = Marker({"0056": 2}, lambda p: simulated(p, 9, False)[0], "annotations/demo.json", "annotations/demo.lock")
    else:
        tool = Marker(SCREWS, load_real, FILE, LOCK)
    plt.show()
