# Aircraft skin crack ground truth, draft v1 (hand-traced)

138 images with binary crack masks, from the Roboflow export
`aircraft-skin-defects-merged-final-b8inl` v1 (class 0 = crack, all 3000x3000).
These are DRAFTS. Every mask should be checked and corrected by an author before use.

## Folders
- `images/`        the photo (renamed `NNNN_split.jpg`; original Roboflow name is in `index.csv`)
- `masks/`         binary PNG, same size, crack = 255, background = 0
- `annotations/`   per image: the hand-drawn shapes (polygons and polylines with stroke width),
                   split, burst id, low-confidence notes, boxes that were skipped
- `labelme/`       the same masks as editable polygons (open in LabelMe, or import to CVAT)
- `preview/`       image | mask | overlay sheets; `*` after a name means low confidence
- `index.csv`      one row per image: original file, split, burst, pixel count, confidence note
- `skipped_boxes.csv`  Roboflow crack boxes that were NOT traced, with the reason
- `tools/`         the shape files and the script that rebuilt everything (`build.py`)

## How the masks were made
Each crack was located inside its Roboflow box and traced by hand on zoomed,
coordinate-gridded crops: thin cracks as polylines with a chosen stroke width,
openings, tears and corrosion holes as polygons. The masks are those shapes filled
in (`cv2.fillPoly` / `cv2.polylines`). No image intensities were used anywhere:
no thresholding, filtering, morphology, edge detection or learned model decided
any pixel. So the labels are independent of any image-processing pipeline being evaluated.

Suggested wording for the paper, after your own correction pass:
"Pixel masks were drawn manually as polygons and polylines on 138 images containing
crack annotations, then reviewed and corrected by the authors. No automatic
segmentation was used to produce or refine the labels."

## Labelling rules
- Crack (255): through-cracks, open tears, the dark gap of a split or torn edge,
  corrosion holes and the cracks joining them.
- Background (0): rivets, panel seams and lap-joint edges, scratches, dents with
  no break, lifted paint flaps, peeled paint strips, rust staining around holes, shadows.
- Thin cracks are drawn as bands about 6-16 px wide at 3000 px. This is wider than
  a hairline crack really is, so treat boundary-sensitive metrics with care
  (report a tolerance-based F1, e.g. 2-5 px, alongside Dice/IoU).

## Things to know before reporting numbers
1. **Bursts.** The 138 images come from 30 photo bursts (timestamps <=20 s apart),
   many showing the same crack. Report per-image metrics and also per-burst averages.
2. **Split leakage.** Bursts cross train/valid/test in the Roboflow split. Fine for
   the classical pipeline (no training); for YOLO, re-split by `burst` first.
3. **Low confidence (65 images).** Mostly edge-on torn trailing edges, lifted or split
   skin, and corrosion holes, where "what counts as crack" is a judgement call.
   Check these first; consider reporting results with and without them.
4. **Skipped (12 images, 15 boxes)** listed in `skipped_boxes.csv`: paint flaps,
   blur, panel joints, no visible crack.

## Editing
Either edit the polygons in `labelme/` directly, or change points in
`tools/anno/*.py` and run `python3 tools/build.py` from a folder that has
`raw/images/` and `raw/crack_boxes.csv` (the `crack_only` folder you made).
