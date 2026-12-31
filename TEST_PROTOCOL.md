# Screw detection in simulated C-arm images

X-ray-like projections are calculated from CT volumes of the pelvis (CTPelvic1K, CC BY 4.0).
Simulated screws are placed in normal CTs for training. Real metal CTs are used only for the final test.

| Step | Script | Result |
|---|---|---|
| 1 | `first_images.py`, `all_metal.py` | image styles, overview of the real metal |
| 2 | `spine_mask.py` | bone masks |
| 3 | `show_screw.py`, `test_screw.py` | analytic screw and its tests |
| 4 | `show_scene.py`, `placement_report.py`, `test_scene.py` | screws in a patient |
| 5 | `make_dataset.py`, `show_dataset.py` | dataset, checks and overview |
| - | `mark_real.py`, `test_marking.py`, `test_mark_tool.py` | marking the real screws in 3D, tested on simulated screws |
| 6 | `prepare_yolo.py`, `train.py`, `evaluate.py`, `test_evaluate.py`, `show_learning.py` | YOLOv8n-pose |
| 7 | `run_experiment.py`, `show_matrix.py` | 24 YOLO models, 4 x 4 matrix (simulated test) |
| 8 | `maskrcnn.py`, `show_comparison.py` | Mask R-CNN as a comparison (simulated test) |
| 9 | `label_objects.py`, `real_test.py`, `real_test_maskrcnn.py`, `real_test_free.py`, `real_test_washer.py`, `real_test_views.py`, `test_real_test_secondary.py`, `test_label_objects.py`, `test_real_test.py` | the one test on real metal |

## Data rules
- The 14 metal CTs (dataset7) are the real test. They are never used for training, validation or tuning.
- Splits are made by patient, after removing the leak described below.
- 16 normal CTs are too short above the sacrum for the view and are not used.
- Real metal CTs 0002 and 0009 need a black border over the cut CT edges and are reported separately.

## Patient leak found and removed
Dataset6 (normal) and dataset7 (metal) contain some of the same people, probably before and after surgery.
Training on them would have put patients of the real test into the training set. These CTs are excluded:

| Normal CT | Same person as |
|---|---|
| 0002 | metal 0001 |
| 0004 | metal 0000 |
| 0023 | metal 0004 |
| 0058 | metal 0005 |
| 0098 | metal 0007 |
| 0090 | normal 0038 |

How found: overlap (Dice) of the aligned sacrum and hip bones between all scans. These pairs reach 0.89-0.98 in at
least one bone, all other pairs stay below 0.88. The dataset does not document this. A strongly displaced fracture
could hide a further match.

## Choice informed by the real metal scans
The **mix of pelvic screws** (about half of the pelvic scenes with screws on one side only, and some with two
nearly parallel screws on the same side) was chosen after looking at the real metal scans. The same mix is used
in train, validation and test. This is a small leak of knowledge from the real test and must be stated with the results.
The step-1 overview of the metal CTs also came before the other design choices.

## Dataset
- `images/<split>/<scene>_<style>.png`: styles `raw`, `processed`, `max`, `average`, 512 x 512, 8 bit.
- `masks/<split>/<scene>.png`: bit mask; screw k is `mask >> k & 1` with k = `mask_bit`. The 4 styles share it.
- `<split>.json`: per scene patient, angle, view, metal and per screw box (x0, y0, x1, y1, inclusive), head and tip
  point with visibility, `use_angle` and `ignore`. `rod_boxes` are distractors, **not** targets.
- Rules for points, visibility, angle error and ignore: see `KEYPOINTS.md`.

| Setting | Value |
|---|---|
| Scenes without screws | 15 % |
| Scenes with 1-3 plain rods (no label) | 30 %, independent of screws |
| Metal attenuation per scene | 0.08-0.34 per mm: CT value capped at 3071 HU (0.081) to titanium at 60 keV (0.345) |
| Blur of the metal | Gaussian, sigma 0-1.2 mm at the isocentre |
| Angle | -90 to 90 deg, 0 = front, beam from back to front |
| Black border | 30 % random, plus wherever a CT edge would be visible |

Steel attenuates more than titanium and is outside this range. All screw sizes are approximate until they are
checked against a datasheet.

## Marking the real screws
`python mark_real.py` suggests head and tip of the 9 real screws from the metal voxels; every point is checked by hand
(`python mark_real.py --demo` to practise on simulated screws). LOCK FILE makes the result final: it stores a SHA-256
checksum, and `load_locked` refuses a file that is not locked or was changed. This must happen before any model result on
real metal is seen.

## Training
YOLOv8n-pose, one class "screw", one model per image style, identical settings in `train.py`.
- `baseline`: geometric augmentation only (flips, shift 10 %, scale 20 %). No rotation, because rotated boxes become too large.
- `contrast`: additionally random gamma, contrast, brightness and noise. No inversion. Black borders stay black.
- Point loss: average of a strict (OKS sigma 0.05) and a loose tolerance (0.5). With the strict one alone, pilot 1 placed both
  points at the same end of 41 % of the pelvic screws, because a point at the wrong end got no gradient. With both, pilot 2 had
  0 % (rule fixed before: below 5 %, box mAP at most 0.01 worse; box mAP50-95 0.896 -> 0.912, all on validation images).
- All runs use 100 epochs, chosen from the validation curve of pilot 2 and the time per run. The last checkpoint is tested.
- "Point mAP" depends on this value; the errors in mm and degrees do not.
- `evaluate.py` reports pelvic and pedicle screws separately. The angle error compares the direction of the line (0-90
  degrees). Swapped head and tip, and both points at the same end (predicted distance below half of the true one),
  are counted separately.

## Real-metal test (protocol)
"Real" means real screws and other metal in patient CTs. All test images are simulated C-arm images, projected from these CTs; no image
comes from a real C-arm. (Wording made clear on 2026-12-30, after the test. No rule or number was changed.)

Fixed on 2026-12-29, before any model has seen an image made from a metal CT. The test is run **once**. Nothing is tuned afterwards:
no model, threshold, view, label or category is changed because of its results.

**What is tested**
- All 14 metal CTs. The 9 marked screws are in 7 of them (0000, 0001, 0002, 0004, 0008, 0009, 0012); the other 7 show only
  false detections.
- 12 angles per patient, -82.5 to 82.5 degrees in steps of 15. Field 160 mm. The view lies near a marked screw with a random
  sideways offset (fixed seed), as in training. Without a marked screw: random offset from the sacrum.
- All 4 styles and all 24 YOLO models (last checkpoint). Images: 14 x 12 x 4 = 672.

**Primary model: `processed` + `contrast`** (mean of 3 seeds). Chosen from the simulated test only, because it has the best
worst case: box mAP50-95 0.74 on its worst style. Its results are given for all 4 tested styles. The other 21 models are
secondary and are not used to replace it.

**What is reported**
- Recall (confidence at least 0.25, box overlap IoU at least 0.5), head error, tip error and angle error (median and worst
  10 %), share below 5 degrees, both points at one end, swapped points. Rules for visibility and angle: `KEYPOINTS.md`.
- False detections, sorted into plates, pins/rods, staples and other. "Other" is shown in two columns, other metal and no
  metal. A second or badly placed box on a marked screw is also a false detection and has its own column.
- All results per patient. 0002 and 0009 (black border) are always separate and in no summary with the other patients.
- Screws marked "uncertain" count like the others; which ones they are is stated with the results.

**How false detections are sorted.** `label_objects.py` finds all connected metal above 2000 HU without the marked screws.
A person names each piece in 3D before the test, and the file is locked like the screws. A false detection belongs to the
type that covers most of its predicted head-tip line, at least 30 % of it, otherwise to "no metal". Other real screws, such
as those in plates, are marked too and are "ignore": a detection that fits them (IoU at least 0.5) is not counted.

**Who made these labels.** The author labelled patient 0000 by hand. For the other 13 patients, Claude Code (an AI assistant)
prepared the piece types and the extra screws on 2026-12-30, from the CT and its geometry only: no trained model was run, and no
real test result existed. They are saved as "open". The author checks each patient, corrects it where needed and confirms it
with DONE; the file can only be locked, and the test only run, after this check of all patients. If the head of an extra
screw is hidden in a plate, its head point is the middle of the plate thickness. Pictures: `progress/10_labels/`.

**Box of a real screw.** Only head and tip are marked. The box comes from a cylinder between them with the standard sizes of
`screw.py` (7.3 mm shaft, 8 mm head, no washer), projected like a simulated screw.

**Order**
1. `python mark_real.py`, then LOCK FILE.
2. `python label_objects.py`, then LOCK FILE (practise with `--demo`).
3. `python real_test.py --run`. It refuses to start if a file is not locked, or if a model or the code differs from the
   checksums in `real_test_frozen.json`. It makes all predictions before any score, and it cannot be run a second time.

**Secondary test: Mask R-CNN.** Added on 2026-12-29, before any real result was seen and while its training was running.
It is tested once on the same images from the metal CTs, with the same labels, scoring and sorting of false detections. The setup is
fixed: the section "Mask R-CNN" below, 4 models (one per style, `baseline`, seed 0), last checkpoint. Nothing about it is
changed after the YOLO real-metal results are known. It cannot replace the primary model. No head error, tip error or
swaps. `real_test_maskrcnn_setup.json` holds the checksums of its code; those of the 4 checkpoints are added to
`real_test_maskrcnn_models.json` when the training ends (`--freeze-models`). Run: `python real_test_maskrcnn.py --run`,
after the YOLO test.

**Secondary result: recall on free extra screws.** Declared on 2026-12-30 01:45:00, after both label files were locked and before
any model has seen an image made from a metal CT. Seven extra screws are not held by a plate or nail: patient 0003 screws 8, 9, 10 and 11,
patient 0006 screw 21, patient 0007 screws 1 and 2 (numbers = order in `annotations/real_objects.json`). Checked in CT slices
through the heads only. 0003 screw 11 and 0006 screw 21 touch a plate screw, but no plate or nail holds them.
- Only recall is reported, per screw and in total, separately from the main result. The main result stays the 9 locked screws.
- Same rules: confidence at least 0.25, box IoU at least 0.5, views with at least 150 px of the screw visible. Primary model
  (mean of 3 seeds), all 4 tested styles. All other extra screws stay neutral.
- It is calculated from the saved predictions of the one run. No model is run again.
- In the main result these seven screws stay "ignore", like all extra screws.

**Known limit: washers.** Written on 2026-12-30 01:52:33, before any model has seen an image made from a metal CT. In training, the box
of a screw included its washer. The boxes of the real screws do not (see "Box of a real screw"). Four of the 9 screws have a washer in
the CT: 0002, both screws of 0008, and 0012 (`progress/12_washers_in_ct.png`). Because of this, even a perfect box around the real
metal reaches only IoU 0.66-1.00 (0002), 0.58-1.00 (0008) and 0.51-0.76 (0012) in the 12 views. A small extra error can then turn a
good detection into a missed screw and a false detection, and mAP50-95 is too low. The code of the main test is not changed for this.

**Secondary result 2: label boxes with washer.** Declared at the same time as the limit above. The saved predictions of the one run are scored again;
only the label boxes of these four screws change. No model is run again.
- Washer as in training, not fitted to the real scans: head diameter + 5 mm (13 mm), 1.5 mm thick, directly under the head.
- Same targets, points, thresholds, false-detection sorting and groups. All 24 YOLO models; the primary model is shown first.
- Both numbers are always reported side by side, whichever is better. The main result stays the one without washer.
- Not declared for Mask R-CNN.

**Scripts of the secondary results.** `real_test_free.py` (free extra screws) and `real_test_washer.py`, with the shared
`real_test_views.py`. Tested on simulated data only (`test_real_test_secondary.py`). Frozen on 2026-12-30 01:52:32, before the test,
in `real_test_secondary_frozen.json`. SHA-256:
- `real_test_views.py`: `84786d3804745579eb53fd059502011b361700d7692b78342aaf243f74a336ad`
- `real_test_free.py`: `c8bfbb284c3cb7cbe2e927a48c323388f79032e19ea587fc1332ede77e35aafc`
- `real_test_washer.py`: `219ed730e2f7460145b22b3bfd32e72b06f0489ed6fd0b9b569a0dd2d7eda14a`

They refuse to start before the main test is finished, if anything was changed, or a second time. They repeat every view and stop if a label
differs from the saved one; the washer script also stops if the main table is not repeated exactly.
Order: `real_test.py --run`, then `real_test_free.py --run` and `real_test_washer.py --run`, then `real_test_maskrcnn.py --run`.

**Change of the Mask R-CNN script before the test.** Made and frozen again on 2026-12-30 01:57:43, before the YOLO real-metal test was
started. Why: the script did not save its predictions, so its result could not have been checked or scored again without running
the models a second time. Now it saves box, confidence and the two end points of the mask axis for every image, style and model in
`results/real_test_maskrcnn/predictions/`, before any score. Only the saving was added: models, scoring and thresholds are the same, and on
the simulated rehearsal the result table is identical. End points exist only from confidence 0.25 (as before); below that they are 0.
Only `real_test_maskrcnn.py` changed: `8af38f0b11791042a16bc72a03eca22de6ebbd5556739609681e2e6f122d688f` (old, kept in
`real_test_maskrcnn_setup_before_saving.json`), `3043eff3f26d8e906b673f64bfcd1f575d3b1492bca68a3de75fc5278e559c15` (new).

`python real_test.py --simulated` is the rehearsal: metal written into three normal CTs, same code from the CT file to the table.

**Limits.** 9 screws in 7 patients are few. The 12 views of one screw are not independent, so no significance is claimed.

## Mask R-CNN
Torchvision, ResNet50-FPN, COCO weights, 512 px. `baseline` only, seed 0, one model per style. Same images, same geometric
augmentation and same scoring as YOLO. Own training settings: SGD, batch 4, 24 epochs (twice the usual COCO schedule, fixed
before the first run). The last checkpoint is tested.
- The screw angle is the main axis of the mask. **A mask cannot tell head from tip**, so Mask R-CNN gives the direction of the
  line (0-90 degrees) but not which end is the head. Head error, tip error and swaps are therefore not reported.
- Both networks use the box filter (NMS) of their library: IoU 0.7 for YOLO, 0.5 for Mask R-CNN.
