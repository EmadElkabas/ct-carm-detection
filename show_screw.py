"""Step 3: the analytic screws alone, without a patient."""
import matplotlib.pyplot as plt
import numpy as np

from drr import N_PIX, SID, SOD
from screw import MU_TITANIUM, pedicle_screw, pelvic_screw, project_point, project_screw

PIX_MM = 2 * 80 / N_PIX * SID / SOD             # same zoom as the sacrum view (160 mm)
CLOSE = PIX_MM / 5                              # 5x closer


def centred(make, axis, length):
    """Screw whose shaft centre is at the isocentre."""
    axis = np.array(axis, float) / np.linalg.norm(axis)
    return make(-axis * length / 2, axis, length)


pelvic = centred(pelvic_screw, (1, 0, 0), 100)
pedicle = centred(pedicle_screw, (1, 0, 0), 45)
partly = pelvic_screw((-50, 0, 0), (1, 0, 0), 100, thread_len=32)
# A close-up needs the screw end at the isocentre
end = pelvic_screw((-100, 0, 0), (1, 0, 0), 100)
head = pelvic_screw((0, 0, 0), (1, 0, 0), 100)
panels = [("pelvic screw 100 mm, side", pelvic, 0, PIX_MM),
          ("pelvic screw, turned 60 deg", pelvic, 60, PIX_MM),
          ("pelvic screw, along the beam", pelvic, 90, PIX_MM),
          ("option: thread on the last 32 mm only", partly, 0, PIX_MM),
          ("pedicle screw 45 mm, side", pedicle, 0, PIX_MM),
          ("pedicle screw, turned 60 deg", pedicle, 60, PIX_MM),
          ("close-up: tip and thread (5x)", end, 0, CLOSE),
          ("close-up: head (5x)", head, 0, CLOSE)]
fig, axes = plt.subplots(2, 4, figsize=(20, 9), layout="constrained")
for ax, (title, screw, angle, pix) in zip(axes.flat, panels):
    metal = project_screw(screw, angle, pix_mm=pix)
    shown = ax.imshow(metal * MU_TITANIUM, cmap="gray", vmin=0, vmax=3)
    if pix == PIX_MM:
        for point, colour, name in [(screw.entry, "#35c9ff", "head end of shaft"), (screw.tip, "#ffb000", "tip")]:
            ax.plot(*project_point(point, angle, pix_mm=pix), "o", mfc="none", mec=colour, ms=13, mew=1.8, label=name)
    ax.set_title(f"{title}\nlongest path in metal: {metal.max():.1f} mm")
    ax.set_ylim(400, 110)           # crop empty rows
    ax.axis("off")
axes[0, 0].legend(loc="upper left", fontsize=10)
fig.colorbar(shown, ax=axes, shrink=0.6, label="line integral (white = 3 or more)")
plt.savefig("progress/03_screw.png", dpi=95)
