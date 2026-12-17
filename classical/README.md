# Part 1: classical crack segmentation

A training-free pipeline (no learned model) that segments cracks at pixel level, scored
against hand-traced masks.

```
classical/
  metrics.py     shared by both folders
  concrete/      DeepCrack control (run from inside: cd classical/concrete)
  aircraft/      aircraft skin, the 138 masks (run from inside: cd classical/aircraft)
```

Run each script from inside its own folder: paths such as `aircraft_crack_gt_v1/` and the
result CSVs are relative to it.

## The pipeline

1. Grayscale, then anisotropic (Perona-Malik) denoising: smooths surface grain without blurring
   thin crack edges.
2. Two crack detectors: the **Frangi** ridge filter (thin dark lines) and **Canny** edges; their
   **union** is the main front end. A **black-hat** front end (closing minus image) is the
   alternative.
3. Hysteresis threshold, small-object removal and closing.
4. **Stage 3**, rivet/seam suppression: removes detections that sit on rivet rows (circular
   fasteners) and on straight panel seams. `s3x` adds a band rule and a group filter
   (more precision, less recall).

All metrics come from `metrics.py`: strict Dice and IoU, precision/recall/F1 with a 2 px
tolerance, and clDice (topology-aware). Aircraft images are processed at a long side of 1024 px.

## Results (from the committed CSVs)

| data | method | Dice | clDice | precision (2 px) | recall (2 px) |
|---|---|---|---|---|---|
| DeepCrack test (237) | union | 0.631 | 0.657 | | |
| DeepCrack test (237) | black-hat | 0.660 | 0.742 | | |
| aircraft (138 masks) | union | 0.147 | 0.154 | 0.222 | 0.365 |
| aircraft (138 masks) | union + Stage 3 | 0.154 | 0.164 | 0.241 | 0.357 |
| aircraft (138 masks) | union + Stage 3x | 0.157 | 0.165 | 0.282 | 0.308 |
| aircraft (138 masks) | union inside oracle crack boxes | 0.247 | 0.261 | 0.494 | 0.365 |

Black-hat wins on concrete but collapses on aircraft (precision 0.077): rivets, seams and glare
light up under it. Statistics are per photo burst (30 bursts), because the 138 images are about
30 physical cracks photographed several times.

## Scripts

**Shared**
- `metrics.py` (in `classical/`): pixel metrics used by every evaluation script in both folders.

**Concrete control (DeepCrack)**, in `concrete/`. Set `CRACK_BASE` to the DeepCrack folder (`train_img/`, `train_lab/`, `test_img/`, `test_lab/`).
- `concrete_pipeline.py`: shows every stage on one image.
- `concrete_evaluation.py`: union vs black-hat; the black-hat threshold is grid-searched on train and reported on test. Writes `concrete_per_image.csv`.
- `concrete_rerun.py`: Frangi and Canny alone on test.
- `concrete_wilcoxon_test.py`: black-hat vs union, Wilcoxon signed-rank (runs on the committed CSV).

**Aircraft, pixel level against the 138 masks**, in `aircraft/` (as are all aircraft scripts below)
- `aircraft_evaluation.py`: every method vs the masks. Writes `aircraft_per_image.csv`.
- `aircraft_wilcoxon_test.py`: per-burst Wilcoxon tests, e.g. union vs union + Stage 3 (runs on the committed CSV).
- `oracle_box_cascade.py`: segmentation restricted to padded ground-truth crack boxes (a perfect detector). Writes `oracle_box_per_image.csv`.
- `aircraft_diagnose.py`: resolution report, tolerance sweep, best/worst overlays.
- `front_end_ablation.py`: CLAHE and denoising variants for faint, low-contrast cracks.
- `fp_reduction.py`: false-positive pixels removed by Stage 3.
- `zero_review.py`: copies the images where union scores Dice < 0.05, for review.
- `runtime.py`: time per image for each method.

**Aircraft, YOLO + classical cascade** (on the merged Roboflow dataset, re-split by burst)
- `stage1_data.py`: downloads the dataset (needs `ROBOFLOW_API_KEY`).
- `resplit.py`: burst-aware re-split; every burst containing a masked image goes to test. Set `ROOT` and `INDEX` at the top.
- `aircraft_oversample.py`: lists crack images several times for oversampled training.
- `aircraft_yolov11.py`, `aircraft_yolov11_oversampled.py`: train YOLO11s (GPU).
- `aircraft_yolo_cascade.py`: YOLO crack boxes, classical segmentation inside them, scored vs the masks. Writes `yolo_box_cascade_per_image.csv`.
- `aircraft_other_defect_firing.py`: how often union + Stage 3 fires inside dent, missing-head, paint-off and scratch boxes.

**Aircraft, box level on the full dataset** (no masks)
- `aircraft_box_eval.py`: per-image box recall and false-positive pixels for each method.
- `aircraft_boxes.py`: boxes drawn around predicted cracks, matched to the dataset's crack boxes (run `aircraft_box_eval.py` first; both share a prediction cache).

## Ground truth

`aircraft/aircraft_crack_gt_v1/` holds the 138 hand-traced crack annotations: per-image shapes
(polygons and polylines), `index.csv` (original file, split, burst id, confidence note) and the
tools that rebuild the masks. No image processing decided any pixel. The images and rendered
masks are not committed; see [`aircraft/aircraft_crack_gt_v1/README.md`](aircraft/aircraft_crack_gt_v1/README.md)
for how to rebuild them.
