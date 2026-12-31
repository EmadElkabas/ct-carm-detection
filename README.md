# Screw detection in simulated C-arm images

Can a detector that is trained only on **simulated** screws find **real** screws, and does it still work when the image style changes?

I calculate C-arm-like images from pelvic CT scans, place simulated screws in patients without metal, and train a network to find each screw with its head and tip. The final test was run once, on real screws in CT scans of other patients.

> **Note on the word "real":** the screws and patients are real, but every image is projected from a CT. No image comes from a real C-arm.

![The four image styles](progress/01_four_styles.png)

## Main results

The main model was trained on `processed` images with contrast augmentation. I chose it from the simulated test, before any result on real metal was known.

**1. It finds most real screws, but less reliably than simulated ones** (`processed` images)

| | Simulated pelvic screws | Real screws |
|---|---|---|
| Recall | 0.98 | **0.89** |
| mAP50 | 0.98 | **0.89** |
| mAP50-95 | 0.86 | **0.63** |
| False detections per image | 0.09 | **0.52** |
| Median angle error | 0.41° | **0.71°** |

**2. Contrast augmentation makes this model more stable when the style changes** (real screws)

| Tested on | Recall, baseline | Recall, contrast | False/image, baseline | False/image, contrast |
|---|---|---|---|---|
| raw | 0.55 | **0.84** | **0.18** | 0.31 |
| processed (own style) | **0.92** | 0.89 | 1.08 | **0.52** |
| max | **0.91** | 0.84 | 5.27 | **1.62** |
| average | 0.61 | **0.85** | **0.22** | 0.32 |
| **Mean** | 0.75 | **0.86** | 1.69 | **0.69** |

The gain is not the same for every training style. Models trained on `max` images fail on the other three styles, with or without contrast augmentation (recall 0.02-0.03).

**3. Where it fails**

- **Other metal:** plates, pins and rods cause 82-89 % of the false detections.
- **Faint or foreshortened screws:** most misses are one faint screw (patient 0012) and steep side views.
- **New screw directions:** seven real screws that do not run from the ilium into the sacrum were almost all missed (recall 0.03-0.16). The model may have learned the usual direction instead of the screw itself. This is a guess that I have not tested.

![Best and worst examples](progress/11_real_results.png)

*The 4 best and 6 worst examples of the main model, picked by a fixed rule. Green = true, orange = predicted.*

## YOLO and Mask R-CNN

A first comparison on the real screws, with one seed each and no contrast augmentation. Values are means over the four models (one per training style), tested on their own style or on the other three styles.

| | YOLOv8n-pose | Mask R-CNN |
|---|---|---|
| Recall, own style | 0.89 | **0.97** |
| Recall, other styles | 0.63 | **0.67** |
| False detections per image, own style | **0.89** | 2.96 |
| Median angle error, own style | 0.77° | **0.40°** |

Both networks lose recall on new styles, so the problem is not specific to YOLO. Mask R-CNN finds more screws but gives about three times as many false detections, and its mask cannot tell the head from the tip.

![YOLO and Mask R-CNN on the same image](progress/12_yolo_vs_maskrcnn.png)

## Method

1. **Projection:** X-ray-like images are calculated from CT by ray casting, from -90° to 90° around the patient, in a 160 mm field.
2. **Screws:** simulated pelvic and pedicle screws with head, thread and optional washer are placed inside the bone. Plain rods are added as distractors.
3. **Four styles of the same scene:** `raw` (line integral), `processed` (with local contrast enhancement), `max` (maximum intensity) and `average` (mean intensity).
4. **Data:** 81 patients, split by patient into 55 for training, 13 for validation and 13 for testing. This gives 1200, 130 and 260 scenes, each in four styles.
5. **Training:** 24 YOLOv8n-pose models (4 styles, with and without contrast augmentation, 3 seeds) and 4 Mask R-CNN models.
6. **Real test:** 14 CT scans with metal, 12 angles, 4 styles.

### Two problems I found on the way

- **Patient leak:** some people appear in the dataset twice, once without and once with metal. I compared the bone shapes and removed these scans from training.
- **Head and tip at the same end:** in the first version, both points landed on the same end of 41 % of the pelvic screws. Combining a strict and a loose point loss reduced this to 0 % on the validation images.

### How the real test was kept fair

The rules, code and models were fixed before the test, and it was run once with no tuning afterwards. I checked and locked the positions of the 9 real screws first. The labels of the other metal were prepared with an AI assistant for 13 of the 14 patients, from the CT only, and I checked each patient. All rules and dates are in [TEST_PROTOCOL.md](TEST_PROTOCOL.md).

## Limits

- **Few screws:** the main tables use 6 real screws in 5 patients. Two more patients (3 screws) needed a black border over the edge of the CT and are reported separately. The 12 views of one screw are not independent, so small differences mean little.
- **Simulated images:** there is no scatter, detector model or patient motion, and no real C-arm image was tested.
- **Known influence:** I chose the mix of simulated screws after looking at the real scans.
- **Washers:** the boxes of the real screws leave out the washer, while the training boxes include it. This lowers some scores, mainly mAP50-95 for patients 0002, 0008 and 0012.
- **Screw sizes** are approximate and were not checked against a datasheet.

## Next steps

- Train with more screw directions and with plates and external fixators as distractors.
- Test on real C-arm images.

## How to run

Python 3.10 and an NVIDIA GPU are needed. `make_dataset.py` downloads the normal CT scans of CTPelvic1K into `data/ct/` by itself.

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
python make_dataset.py                    # projections, screws and labels
python prepare_yolo.py                    # YOLO format
python run_experiment.py --epochs 100     # the 24 YOLO models
python real_test.py --simulated           # rehearsal of the real test, needs the 24 models
```

The CT data, the generated dataset and the trained models are not in this repository because of their size.

## Data and licence

CT scans: [CTPelvic1K](https://huggingface.co/datasets/MedOtter/CTPelvic1K), CC BY 4.0. The figures here are projections and slices calculated from these scans, with my own markings.

P. Liu et al., "Deep learning to segment pelvic bones: large-scale CT datasets and baseline models", *International Journal of Computer Assisted Radiology and Surgery*, 2021.

## Related projects

- [xray-domain-gap](https://github.com/EmadElkabas/xray-domain-gap): the effect of image style on detection, studied step by step
- [c-arm-3d-reconstruction](https://github.com/EmadElkabas/c-arm-3d-reconstruction): 3D reconstruction and calibration from device keypoints

Emad Elkabas, M.Sc. student in Autonomy Technologies, FAU Erlangen-Nürnberg
