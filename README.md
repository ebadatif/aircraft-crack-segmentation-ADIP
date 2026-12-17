# Crack detection on aircraft skin: classical segmentation and detector fusion

Code, labels and saved predictions for our Applied Digital Image Processing project
(Habib University), developed into a paper for *MDPI Aerospace*.

Aircraft skin is hard for crack finders. The metal is a large, dull, unevenly lit surface; a
crack is a thin line only slightly darker than its surroundings; and rivet rows, panel seams,
scratches and paint edges look like cracks. The project has two parts:

| | Part | Data | Question |
|---|---|---|---|
| 1 | [`classical/`](classical/) | 138 hand-traced aircraft crack masks; DeepCrack (concrete) as a control | How far does a classical pixel-segmentation pipeline get, and does rivet/seam suppression (Stage 3) help? |
| 2 | [`detection/`](detection/) | Innovation Hangar v2 (public, 5 defect classes) | Which ways of improving a fine-tuned detector actually help on cracks, and why? |

## Main results

**Classical segmentation** (pixel level, `classical/`)
- On concrete (DeepCrack, 237 test images) the pipeline works: strict Dice 0.631 (Frangi + Canny
  union), 0.660 with a black-hat front end (Wilcoxon p = 0.027; clDice p = 4.7e-12).
- On aircraft skin the same pipeline reaches only Dice 0.147: the hard part is not finding
  edges but rejecting rivets, seams and paint edges.
- Stage 3 rivet/seam suppression raises precision (0.222 -> 0.241; median +0.009 per burst,
  Wilcoxon p = 5e-5 over 30 photo bursts) while recall barely moves (0.365 -> 0.357).
- Restricting the pipeline to perfect (oracle) crack boxes doubles its precision
  (0.222 -> 0.494) at the same recall.
- As a stand-alone crack box detector on Innovation Hangar v2 (no training) it reaches crack
  AP50 0.014 on test, about 50 times below the fine-tuned detectors (`classical/ihv2_detector/`).

**Detection** (bounding boxes, `detection/`, same validation and test images as the published
baseline on this dataset)
- A zero-parameter max fusion of YOLO26s (with test-time augmentation) and RF-DETR-L gives the
  best crack AP50 of every system on both splits: **0.703 validation, 0.777 test**.
- It is significantly above its CNN member on both splits (test +0.049, 95% CI
  [+0.014, +0.085], P = 0.003); over RF-DETR-L it is +0.016 on test (CI [-0.005, +0.041], not
  significant). All-class AP50 0.714 is at par with the published 0.716-0.725.
- Classical cues, extra capacity (YOLO26m), probabilistic fusion (ProbEn), WBF, and zero-shot
  detectors did not help.
- **Why fusion helps:** two detectors gain from fusion in proportion to how differently they
  fail. Across 9 detector pairs, the share of crack boxes found by exactly one detector predicts
  the gain (Spearman rho = 0.83, p = 0.005; a line fitted on validation pairs predicts the test
  pairs with r = 0.99). CNN x transformer pairs disagree most and gain most; two transformers,
  or a model and its own TTA, agree and do not gain. Adding more members does not help
  (`detection/analysis.py`).

## Reproduce the paper's numbers (CPU, about 10 minutes, no dataset needed)

Every detection number comes from the saved predictions in `detection/preds/`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detection/fuse_eval.py      # result tables + bootstrap intervals -> detection/results/
python detection/analysis.py       # error-diversity study
python detection/figures.py        # figures -> detection/figures/
python detection/ablations/wbf.py
python detection/ablations/proben.py

cd classical/aircraft
python aircraft_wilcoxon_test.py   # Stage 3 statistics from aircraft_per_image.csv
cd ../concrete
python concrete_wilcoxon_test.py   # black-hat vs union on concrete
```

Retraining the detectors needs the dataset and a GPU (`pip install -r requirements-gpu.txt`):
`detection/prepare_data.py` -> `train.py` -> `dump_preds.py`. See [`detection/README.md`](detection/README.md).
The classical evaluations need the images, which are not committed; see
[`classical/README.md`](classical/README.md).

## Repository map

```
classical/                  Part 1: classical pixel segmentation (no learned model)
  metrics.py                shared pixel metrics (strict Dice/IoU, 2 px tolerant P/R/F1, clDice)
  concrete/                 DeepCrack control: pipeline, evaluation, Wilcoxon test
  aircraft/                 aircraft skin (run scripts from inside this folder)
    aircraft_evaluation.py  Frangi, Canny, union, black-hat, Stage 3 (s3, s3x) vs the 138 masks
    aircraft_*.py, oracle_box_cascade.py, ...   diagnostics, box-level evaluation, YOLO cascade
    aircraft_crack_gt_v1/   the 138 hand-traced crack annotations (shapes, index, build tools)
    *_per_image.csv         per-image results used by the statistics scripts
  ihv2_detector/            the classical pipeline as a crack box detector on Innovation Hangar v2
detection/                  Part 2: deep-learning detection on Innovation Hangar v2
  configs/                  ultralytics args.yaml of every YOLO training run in the paper
  evaluate.py               the shared evaluator every model is scored with
  preds/                    saved predictions of every model (val and test)
  ablations/                the levers that did not help
docs/                       project proposal
```

## Data

- **Innovation Hangar v2**, Roboflow Universe, CC BY 4.0:
  <https://universe.roboflow.com/innovation-hangar/innovation-hangar-v2/dataset/1>.
  3217 train / 642 validation / 429 test images; crack, dent, missing-head, paint-off, scratch.
- **Aircraft skin defects (merged)**, Roboflow Universe, CC BY 4.0, by Dibya Dillip:
  <https://universe.roboflow.com/dibya-dillip/aircraft-skin-defects-merged-final>.
  Source of the 138 images we traced crack masks for (`classical/aircraft/aircraft_crack_gt_v1/`).
- **DeepCrack** (concrete), used as a control for the classical pipeline.

Images and model weights are not committed. The hand-traced masks are rebuilt from the shapes in
`classical/aircraft/aircraft_crack_gt_v1/` with `tools/build.py`.

## Not in this repository

- The SAM 3 fine-tuning pilot and the Qwen3-VL-8B verifier were run in separate notebooks.
- Trained weights (too large for git), and the saved predictions of the classical detector and
  the zero-shot detectors (rerun with `classical/ihv2_detector/` and `detection/ablations/zeroshot.py`).

## Authors

Ebad Atif, Emaan Asad, Lamia Munir and Imran Naseem, Habib University.

## Citation

Paper in preparation. Please cite the datasets above if you use the labels or predictions.
