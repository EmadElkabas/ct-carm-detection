"""Tables of the real-metal test next to the simulated test -> results/real_summary.txt. Only reads saved results."""
import csv
import json
from pathlib import Path

import numpy as np

STYLES = ("raw", "processed", "max", "average")
MAIN = "with screws, without 0002/0009"
COLUMNS = (("recall", "recall"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"), ("false/image", "false detections"),
           ("angle med", "angle error median [deg]"), ("angle 90%", "angle error 90% [deg]"), ("<5 deg", "angle below 5 deg"))
FALSE = ("on a marked screw", "plate", "pin/rod", "staple", "other", "no metal")
rows = list(csv.DictReader(open("results/real_test/table.csv", encoding="utf-8")))
lines = []


def real(trained, method, tested, group, key):
    v = []
    for r in rows:
        if (r["trained on"], r["method"], r["tested on"], r["group"]) == (trained, method, tested, group):
            v.append(float(r[key]) / (int(r["images"]) if key.startswith("false") else 1))
    assert len(v) == 3
    return np.array(v)


def simulated(trained, method, tested, key):
    v = [json.loads(Path(f"results/{trained}_{method}_seed{k}.json").read_text(encoding="utf-8"))[tested]["pelvic"] for k in range(3)]
    return np.array([x["false per image" if key == "false detections" else key] for x in v], float)


def cell(v):
    return f"{np.mean(v):.2f}±{np.std(v, ddof=1):.2f}"


def table(title, items, get, tested_name=True):
    lines.extend(["", title, f"{'':42s}" + "".join(f"{n:>14s}" for n, _ in COLUMNS)])
    for name, a in items:
        lines.append(f"{name:42s}" + "".join(f"{cell(get(*a, k)):>14s}" for _, k in COLUMNS))


pairs = [(s, m) for s in STYLES for m in ("baseline", "contrast")]
own = [(f"{s} + {m}, tested on {s}", (s, m, s)) for s, m in pairs]
other = [(f"{s} + {m}, tested on other 3 styles", (s, m)) for s, m in pairs]
primary = [(f"processed + contrast, tested on {t}", ("processed", "contrast", t)) for t in STYLES]
R = lambda s, m, t, k: real(s, m, t, MAIN, k)
mean_other = lambda f: lambda s, m, k: np.mean([f(s, m, t, k) for t in STYLES if t != s], 0)
lines.append("Mean ± standard deviation over 3 seeds. Main group: 6 screws in 5 patients, 72 screw views in 60 images.")
table("REAL, 6 screws, tested on the own style", own, R)
table("REAL, 6 screws, mean of the other 3 styles", other, mean_other(R))
table("REAL, 6 screws, PRIMARY MODEL", primary, R)
for p in ("0002", "0009"):
    table(f"REAL, patient {p} (separate), PRIMARY MODEL", primary, lambda s, m, t, k, p=p: real(s, m, t, p, k))
table("SIMULATED, pelvic screws, tested on the own style", own, simulated)
table("SIMULATED, pelvic screws, mean of the other 3 styles", other, mean_other(simulated))
table("SIMULATED, pelvic screws, PRIMARY MODEL", primary, simulated)
lines.extend(["", "REAL: false detections of the primary model per image (mean of 3 seeds) and share, all 14 patients (168 images)",
              f"{'tested on':14s}" + "".join(f"{f:>24s}" for f in FALSE) + f"{'all':>8s}"])
patients = sorted({r["group"] for r in rows if r["group"].isdigit()})
for t in STYLES:
    n = {f: sum(real("processed", "contrast", t, p, f"false: {f}").mean() for p in patients) / len(patients) for f in FALSE}
    total = sum(n.values())
    lines.append(f"{t:14s}" + "".join(f"{f'{n[f]:.2f} ({n[f] / total:.0%})':>24s}" for f in FALSE) + f"{total:8.2f}")
Path("results/real_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
