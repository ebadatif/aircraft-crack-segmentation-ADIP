# Part 2: crack detection on Innovation Hangar v2

Bounding-box detection of five aircraft-skin defects (crack, dent, missing-head, paint-off,
scratch), with crack as the focus. Validation (642) and test (429) images are the same as the
published baseline on this dataset (Suvittawat et al., MDPI Aerospace 2025, 12(4):356).
Choices are made on validation; test is scored once.

## Pipeline

| step | script | needs |
|---|---|---|
| 1. get the data, repair labels, write yamls + COCO json | `prepare_data.py` | Roboflow API key |
| 2. train YOLO26s, YOLO26m, RF-DETR-M, RF-DETR-L | `train.py <model>` | GPU |
| 3. save val/test predictions of every model | `dump_preds.py` | GPU |
| 4. score every model and fusion, bootstrap intervals | `fuse_eval.py` | CPU |
| 5. error-diversity analysis | `analysis.py` | CPU |
| 6. figures | `figures.py` | CPU |

Steps 4-6 run on the predictions committed in `preds/`, so they reproduce the paper's numbers
without the dataset or a GPU. Retraining (steps 1-3) gives close but not bit-identical
predictions (GPU non-determinism).

## The shared evaluator (`evaluate.py`)

One script scores every model, because ultralytics and RF-DETR ship evaluators that treat
images differently (ultralytics also drops images whose label file mixes polygons and boxes).
Predictions of a class are taken by confidence (>= 0.001). Each prediction is compared with the
same-class ground-truth box it overlaps most, and counts as a true positive if IoU >= 0.5 and
that box is still unmatched. AP50 is reported as VOC all-point and as 101-point (the ultralytics
convention). The paired bootstrap resamples images 1000 times (seed 0) and reports the 95%
percentile interval and P(difference <= 0).

**Fusion** (`evaluate.fuse`): pool every box from the members with its raw confidence, then
class-wise NMS at IoU 0.55. No parameter is fitted.

## Results

Crack AP50 (VOC) with 95% bootstrap intervals; all-class is the mean over the 5 classes.

| model | val crack | test crack | test all-class |
|---|---|---|---|
| YOLO26s + TTA | 0.675 [0.615, 0.745] | 0.729 [0.663, 0.800] | 0.682 |
| RF-DETR-M | 0.649 [0.588, 0.722] | 0.740 [0.672, 0.810] | 0.735 |
| RF-DETR-L | 0.680 [0.623, 0.740] | 0.761 [0.700, 0.819] | 0.722 |
| YOLO26m + TTA | 0.641 [0.577, 0.713] | | |
| **Fusion: YOLO26s + TTA with RF-DETR-L** | **0.703** [0.644, 0.766] | **0.777** [0.723, 0.833] | 0.714 |

Fusion minus its members (crack, paired bootstrap):

| | validation | test |
|---|---|---|
| minus YOLO26s + TTA | +0.028 [+0.009, +0.048], P = 0.002 | +0.049 [+0.014, +0.085], P = 0.003 |
| minus RF-DETR-L | +0.023 [+0.009, +0.040], P = 0.001 | +0.016 [-0.005, +0.041], P = 0.081 |

Full tables (101-point, per class, every fusion) are in `results/scores_val.csv` and
`results/scores_test.csv`.

## Why does fusion help? (`analysis.py`)

For a pair of detectors, *disagreement* is the share of ground-truth crack boxes that exactly
one of the two finds (at confidence >= 0.25). Gain is fused crack AP50 minus the better member.

- Across 9 pairs (3 validation, 6 test), disagreement predicts gain: Spearman rho = 0.83
  (p = 0.005); Yule's Q gives rho = -0.83.
- The relation predicts pairs it was not fitted on: leave-one-pair-out r = 0.74 (mean error
  0.006 AP); a line fitted on the 3 validation pairs predicts the 6 test pairs with r = 0.99.
- CNN x transformer pairs disagree on 12-16% of cracks and gain up to +0.023 (the least
  diverse of them, YOLO26s-TTA x RF-DETR-M on validation, gains nothing). Two transformers
  (7-10%) and YOLO26s with its own TTA (4%) lose slightly.
- Three YOLO26m pairs, not used for any of the above, come out in the predicted order, but
  the line over-predicts their gain by about 0.01.
- Over all 11 fusions of 2, 3 or 4 test models, gain follows mean disagreement (rho = 0.88,
  p = 0.0003). The best fusion is a two-model CNN x transformer pair; adding members lowers it.
- The NMS threshold 0.55 is at the top of a flat range (0.50-0.60 give 0.773-0.777);
  soft-NMS gives 0.773.
- Clutter (non-crack detections on the image) does not explain the gain: on test, fusion gains
  about +0.05 over the CNN member in low, medium and high clutter alike (validation +0.02 to
  +0.06, no trend). The busy-image strata hold only 32-70 cracks, so their intervals are wide.
- The same relation holds over all five classes (39 pair x class points, rho = 0.53, p = 0.0005).

## Ablations (`ablations/`): what did not help

| script | lever | result | runs on |
|---|---|---|---|
| `wbf.py` | weighted boxes fusion instead of max fusion | 1:1 0.715 / 0.673 (all / crack) vs max 0.719 / 0.674; never best | CPU |
| `proben.py` | ProbEn probabilistic fusion, Kalman box fusion | all-class 0.719 -> 0.671; Kalman 0.670 | CPU |
| `cue_auc.py` | classical cues as a verifier of YOLO crack boxes | AUC about 0.50 in the uncertain band | GPU + images |
| `cue_stack.py` | [gray, Frangi, Canny] as YOLO input channels | crack AP50 0.731 -> 0.688 (ultralytics val, vs Arm 0 on the same split) | GPU + images |
| `tuning.py` | 5 YOLO26s hyperparameter configurations | none beat the default | GPU + images |
| `zeroshot.py` | OWLv2, Grounding DINO, YOLOE-26 zero-shot | near-zero AP; they localise but mislabel | GPU + images |

ProbEn here uses the two-class product rule on Platt-calibrated scores,
`p = p1 p2 / (p1 p2 + (1 - p1)(1 - p2))`, with 2-fold cross-fitting on validation.

## Notes

- **Run records.** `configs/` holds the ultralytics `args.yaml` written by each YOLO training
  run of the paper: Arm 0 (`arm0_yolo26s`), YOLO26m (`arm_yolo26m`) and the five tuning runs
  (`tune_cfg0`-`tune_cfg4`; `tune_cfg0-2` is a repeat of `tune_cfg0`). Paths inside them are the
  original Colab paths; `train.py` and `ablations/tuning.py` are the runnable equivalents.
  RF-DETR writes no such file; its settings are in `train.py`.
- **Classical baseline.** The training-free classical detector on the same images is in
  [`../classical/ihv2_detector/`](../classical/ihv2_detector/).
- **Labels.** YOLO26s, the tuning runs and the cue-stack arm were trained on the original
  labels; YOLO26m and RF-DETR on the repaired labels (`prepare_data.py`). All evaluation uses
  the repaired validation and test labels.
- **Prediction files.** `preds/val_preds.pkl` holds `yolo26s_tta`, `yolo26m_tta`, `rfdetr_m`,
  `rfdetr_l`; `preds/test_preds.pkl` holds `yolo26s`, `yolo26s_tta`, `rfdetr_m`, `rfdetr_l`.
  YOLO26m was not run on test.
- **Small classes.** Test has 7 scratch and 23 paint-off boxes, so all-class AP50 moves a lot
  with them; crack (386 test boxes) is the stable comparison.
