"""Test of the naming tool without a window, on one simulated patient. Run: python test_label_objects.py [folder]"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")
from label_objects import Namer, load_objects
from test_real_test import OUT, make_ct

if __name__ == "__main__":
    if (OUT / "truth.json").exists():
        import json
        data = json.loads((OUT / "truth.json").read_text(encoding="utf-8"))
        marked, extra = [s for s in data["screws"] if s["patient"] == "9001"], data["patients"]["9001"]["extra"]
    else:
        _, marked, extra, _ = make_ct(("9001", "0014", 1))
    folder = Path(tempfile.mkdtemp())
    file, lock = folder / "a.json", folder / "a.lock"
    tool = Namer(["9001"], lambda p: OUT / f"ct/{p}.nii", marked, file, lock)
    if len(sys.argv) > 1:
        tool.fig.savefig(sys.argv[1] + "/namer.png", dpi=70)
    click = lambda view, x, y: tool.click(SimpleNamespace(inaxes=tool.axes[view], button=1, xdata=x, ydata=y))
    # A click on a piece in any view changes exactly this piece
    for view, (_, i, j, _) in enumerate(tool.VIEWS):
        for o in tool.entry["objects"]:
            if o["type"] != "staple":
                continue
            old = [x["type"] for x in tool.entry["objects"]]
            mm = ((tool.index[tool.object == o["id"]] - tool.middle) * tool.spacing).mean(0)
            tool.choose("other")
            click(view, mm[i], mm[j])
            new = [x["type"] for x in tool.entry["objects"]]
            changed = [k + 1 for k in range(len(new)) if new[k] != old[k]]
            assert len(changed) <= 1 and (view != 0 or changed == [o["id"]]), (view, changed)
            for x, t in zip(tool.entry["objects"], old):
                x["type"] = t
    # Two clicks give an extra screw with the right depth
    tool.choose("Extra screw")
    head, tip = np.array(extra[0]["head_mm"]), np.array(extra[0]["tip_mm"])
    click(1, head[1], head[2])                          # side view: the depth (left-right) comes from the metal
    click(1, tip[1], tip[2])
    s = tool.entry["extra_screws"][0]
    assert np.linalg.norm(np.subtract(s["head_mm"], head)) < 3 and np.linalg.norm(np.subtract(s["tip_mm"], tip)) < 3, (s, extra[0])
    tool.run(tool.lock_file)
    assert not lock.exists() and "Cannot lock" in tool.message
    tool.run(tool.done)
    tool.run(tool.lock_file)
    assert not lock.exists()                            # the first press only warns
    tool.run(tool.lock_file)
    assert len(load_objects(file, lock)["9001"]["extra_screws"]) == 1
    tool.choose("plate")
    before = str(tool.entry)
    click(0, head[0], head[2])
    assert str(tool.entry) == before                    # locked: nothing changes
    file.chmod(0o666)
    file.write_text(file.read_text().replace("staple", "plate"))
    try:
        load_objects(file, lock)
        raise SystemExit("a changed file was accepted")
    except RuntimeError as error:
        print("change detected:", error)
    print("passed: naming tool")
