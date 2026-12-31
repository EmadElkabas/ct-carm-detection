"""Test of the marking tool without a window, on simulated screws only."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")
from mark_real import Marker, load_locked
from test_marking import simulated

if __name__ == "__main__":
    folder = Path(tempfile.mkdtemp())
    path, lock = folder / "a.json", folder / "a.lock"
    ct, screws = simulated("0056", 9, False)
    tool = Marker({"sim": 2}, lambda p: ct, path, lock)
    for s in screws:                                    # suggestions are close to the truth
        assert min(np.linalg.norm(np.array(x["tip_mm"]) - s.tip) for x in tool.items) < 2
    if len(sys.argv) > 1:
        tool.fig.savefig(sys.argv[1] + "/tool1.png", dpi=75)
    # A click in each view moves the point exactly to the clicked place
    for view in range(3):
        for mode in ("screw", "slices"):
            tool.mode = mode
            tool.run(lambda: None)
            origin, right, up = tool.planes[view]
            tool.click(SimpleNamespace(inaxes=tool.axes[view], button=1, xdata=1.5, ydata=-2.0))
            assert np.allclose(tool.item["head_mm"], origin + 1.5 * right - 2.0 * up, atol=0.01)
    if len(sys.argv) > 1:
        tool.fig.savefig(sys.argv[1] + "/tool2.png", dpi=75)
    before = np.array(tool.item["tip_mm"])
    tool.mode = "screw"
    tool.key(SimpleNamespace(key="t"))
    tool.key(SimpleNamespace(key="right"))
    assert np.isclose(np.linalg.norm(np.array(tool.item["tip_mm"]) - before), 0.5, atol=0.02)
    tool.key(SimpleNamespace(key="r"))
    assert tool.item["tip_mm"] == tool.item["suggested"]["tip_mm"]
    # Saving, reopening, locking
    tool.run(tool.lock_file)
    assert not lock.exists() and "Cannot lock" in tool.message
    tool.run(lambda: tool.accept("accepted"))
    tool = Marker({"sim": 2}, lambda p: ct, path, lock)
    assert [x["status"] for x in tool.items].count("accepted") == 1 and tool.index == 1
    tool.run(lambda: tool.accept("uncertain"))
    tool.run(tool.lock_file)
    assert not lock.exists()                            # first press only warns
    tool.run(tool.lock_file)
    assert lock.exists() and len(load_locked(path, lock)) == 2
    old = list(tool.item["head_mm"])
    tool.click(SimpleNamespace(inaxes=tool.axes[0], button=1, xdata=9.0, ydata=9.0))
    assert tool.item["head_mm"] == old                  # locked: nothing moves
    path.chmod(0o666)
    path.write_text(path.read_text().replace("accepted", "uncertain"))
    try:
        load_locked(path, lock)
        raise SystemExit("a changed file was accepted")
    except RuntimeError as error:
        print("change detected:", str(error)[-30:])
    print("passed: marking tool")
