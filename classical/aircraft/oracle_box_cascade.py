#!/usr/bin/env python3
"""
oracle_box_cascade.py

Oracle-box cascade diagnostic: does restricting the classical segmentation to the
crack REGIONS (as a perfect detector would) improve precision over running it on
the whole image?

"Oracle box" = a perfect-detection box taken from the GROUND-TRUTH mask itself:
the bounding rectangle of each hand-traced crack, padded a little. Because the box
comes from the GT mask, detection is perfect by construction, so any change in
score is purely the effect of localisation (ignoring predictions far from a crack),
not of a weak detector.

Kept directly comparable to aircraft_evaluation.py / results-log 2a:
  - segment the WHOLE 1024px image with the exact same METHODS (union, union+s3)
  - build an "allowed region" = union of padded GT-crack bounding boxes
  - oracle-box prediction = whole-image prediction AND allowed region
  - score both whole-image and oracle-box vs the GT mask
So the "(whole)" rows should REPRODUCE 2a (a built-in sanity check), and the
"(oracle-box)" rows isolate the localisation effect.

Run:  python3 oracle_box_cascade.py
"""
import glob, os, csv
import numpy as np, cv2
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from aircraft_evaluation import (
    load_pair, burst_of, METHODS, IMG_DIR, INDEX_CSV, LONG_SIDE, TOLERANCE,
)

METHODS_TO_RUN = ["union", "union+s3"]
PAD_FRAC = 0.15        # pad each GT box by 15% of its larger side...
PAD_MIN  = 8           # ...but at least this many px


def allowed_region(gt):
    """Union of padded bounding boxes of each connected crack in the GT mask.
    This is the 'oracle detection' - perfect boxes straight from the ground truth.
    Returns (boolean region mask, number of boxes)."""
    binm = (gt > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    region = np.zeros(binm.shape, bool)
    H, W = binm.shape
    for i in range(1, n):                       # skip background label 0
        x, y, w, h, area = stats[i]
        pad = max(int(round(PAD_FRAC * max(w, h))), PAD_MIN)
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
        region[y0:y1, x0:x1] = True
    return region, n - 1


def main():
    bursts = burst_of(INDEX_CSV)
    img_paths = sorted(glob.glob(f"{IMG_DIR}/*"))
    print(f"found {len(img_paths)} images in {IMG_DIR}")

    variants = []                               # (label, base method, restrict?)
    for m in METHODS_TO_RUN:
        variants += [(f"{m} (whole)", m, False), (f"{m} (oracle-box)", m, True)]
    scores = {v[0]: [] for v in variants}
    rows = []
    nboxes_total = 0

    for i, ip in enumerate(img_paths, 1):
        gray, gt = load_pair(ip)
        if gt is None:
            print("  no mask for", os.path.basename(ip)); continue
        fname = os.path.basename(ip)
        region, nb = allowed_region(gt)
        nboxes_total += nb
        base = {m: (METHODS[m](gray) > 0) for m in METHODS_TO_RUN}   # compute once
        for label_, m, restrict in variants:
            pred = (base[m] & region) if restrict else base[m]
            e = metrics.evaluate(pred.astype(np.uint8) * 255, gt, TOLERANCE)
            scores[label_].append(e)
            rows.append([fname, bursts.get(fname, -1), label_,
                         e["dice_strict"], e["cldice"], e["precision"], e["recall"], e["f1"]])
        print(f"  {i}/{len(img_paths)} {fname}  ({nb} box{'es' if nb != 1 else ''})")

    with open("oracle_box_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "burst", "variant", "dice_strict", "cldice", "precision", "recall", "f1"])
        w.writerows(rows)

    print(f"\nimages: {IMG_DIR}   long_side: {LONG_SIDE}   tolerance: {TOLERANCE}   "
          f"total GT boxes: {nboxes_total}")
    print(f"{'variant':22s} {'diceS':>7} {'clDice':>7} {'prec2':>7} {'rec2':>7} {'f1_2':>7}  (n)")
    print("-" * 72)
    for label_, _, _ in variants:
        s = scores[label_]
        if not s:
            continue
        mm = metrics.evaluate_many(s)
        print(f"{label_:22s} {mm['dice_strict']:7.3f} {mm['cldice']:7.3f} {mm['precision']:7.3f} "
              f"{mm['recall']:7.3f} {mm['f1']:7.3f}  ({len(s)})")


if __name__ == "__main__":
    main()