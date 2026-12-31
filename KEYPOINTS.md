# Keypoints and labels

The same rules hold for simulated screws and for real screws in the metal CTs.

## Points
Both points lie on the **screw axis** (centre line of the shaft).

- **Head point:** where head and shaft meet, that is the underside of the head.
  A washer lies *below* this point and does not move it. It is not the top of the head.
- **Tip point:** the end of the shaft. For a pointed tip: the last metal on the axis.

## Marking real screws
1. Mark both points in the **3D CT** (slices along the screw axis), not in the projection.
2. Project them with `project_point` in `screw.py`, exactly like the simulated screws.
3. If metal artefacts hide a point, note it as uncertain.

## Visibility
- A point outside the image or behind a black border is **not visible** and is not scored.
- The box covers only the visible part of the screw, including head and washer.
- A point hidden behind bone or other metal still counts as visible.

## Angle error
The angle error is computed only if both points are visible **and** the projected
head-tip distance is at least **48 px** (15 mm at the isocentre). Shorter means the screw
points nearly along the beam. These screws still count for detection.

Reason for 48 px: if both points are wrong by 3 px, the angle is wrong by about
sqrt(2) * 3 / 48 rad = 5 degrees. Fixed on 2026-12-29, before any training. Do not change it.

## Classes
- Screw: pelvic screw (ilium to sacrum, main target), pedicle screw (second type).
- Ignore: small screws inside plates.
- False alarm if detected: plates, pins, rods, staples.

## Almost hidden screws
If less than 150 px (15 mm2) of a screw is visible, its label is marked `ignore`: it is
neither a target nor a false alarm. Fixed on 2026-12-29, before any training.
