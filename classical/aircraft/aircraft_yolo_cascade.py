#!/usr/bin/env python3
"""
aircraft_yolo_cascade.py

The REAL (deployable) cascade: the trained YOLO detector proposes crack boxes, the
classical pipeline segments INSIDE those boxes, scored vs the 138 GT masks. This is
the third reference point next to results-log 2g:

    union (whole-image)    no detector            <- lower bound  (Dice 0.147)
    YOLO-box cascade       this script            <- deployable reality
    union (oracle-box)     GT boxes, table 2g     <- ceiling       (Dice 0.247)

Recall-first: YOLO runs at LOW confidence so it proposes crack regions generously;
the box restriction recovers precision. We run YOLO ONCE at a very low conf, then
threshold the boxes in post to sweep several operating points cheaply.

Detector: the CLEAN 2d baseline best.pt (NOT the oversampled one - 2f showed it's
worse on test crack). Everything on the 1024px frame, same as aircraft_evaluation.py
and the oracle script, so all three rows are directly comparable.

Run:  python3 aircraft_yolo_cascade.py
"""
import glob, os, csv
import numpy as np, cv2
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from aircraft_evaluation import (
    load_pair, burst_of, METHODS, IMG_DIR, INDEX_CSV, LONG_SIDE, TOLERANCE,
)
from ultralytics import YOLO

WEIGHTS   = "runs/detect/runs/aircraft_yolo11s/weights/best.pt"   # clean 2d detector
CRACK_ID  = 0                       # crack class id (names=[crack,dent,missing-head,paint-off,scratch])
SCAN_CONF = 0.01                    # run YOLO once this low, then threshold in post (must be <= min CONFS)
CONFS     = [0.03, 0.05, 0.10, 0.15, 0.25]   # low-conf sweep (recall-first)
PAD_FRAC  = 0.15                    # same padding as the oracle script, for fair comparison
PAD_MIN   = 8
METHOD    = "union"                 # 2g showed Stage 3 is ~redundant inside boxes


def region_from_boxes(shape, boxes):
    """boxes: Nx4 xyxy in the 1024 frame. Returns the padded union region (bool)."""
    H, W = shape
    region = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        pad = max(int(round(PAD_FRAC * max(w, h))), PAD_MIN)
        X0, Y0 = max(int(x1) - pad, 0), max(int(y1) - pad, 0)
        X1, Y1 = min(int(x2) + pad, W), min(int(y2) + pad, H)
        region[Y0:Y1, X0:X1] = True
    return region


def main():
    model = YOLO(WEIGHTS)
    bursts = burst_of(INDEX_CSV)
    img_paths = sorted(glob.glob(f"{IMG_DIR}/*"))
    print(f"detector: {WEIGHTS}")
    print(f"found {len(img_paths)} images\n")

    scores = {c: [] for c in CONFS}
    nbox   = {c: 0 for c in CONFS}
    rows   = []                       # per-image per-conf, for Wilcoxon later

    for i, ip in enumerate(img_paths, 1):
        gray, gt = load_pair(ip)
        if gt is None:
            print("  no mask for", os.path.basename(ip)); continue
        fname = os.path.basename(ip)
        # colour image in the exact 1024 frame of gray/gt, so boxes line up with the mask
        bgr = cv2.imread(ip)
        img = cv2.resize(bgr, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
        # one YOLO pass at very low conf -> all candidate crack boxes + their scores
        r = model.predict(img, conf=SCAN_CONF, classes=[CRACK_ID], verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        cf   = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros((0,))
        # classical segmentation once (independent of the conf threshold)
        pred = METHODS[METHOD](gray) > 0
        for c in CONFS:
            sel = xyxy[cf >= c]
            nbox[c] += len(sel)
            region = region_from_boxes(gray.shape, sel)
            e = metrics.evaluate((pred & region).astype(np.uint8) * 255, gt, TOLERANCE)
            scores[c].append(e)
            rows.append([fname, bursts.get(fname, -1), c,
                         e["dice_strict"], e["cldice"], e["precision"], e["recall"], e["f1"]])
        print(f"  {i}/{len(img_paths)} {fname}  (boxes@{SCAN_CONF}: {len(xyxy)})")

    with open("yolo_box_cascade_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "burst", "conf", "dice_strict", "cldice", "precision", "recall", "f1"])
        w.writerows(rows)

    n = len([p for p in img_paths])
    print(f"\ndetector {os.path.basename(WEIGHTS)}  method {METHOD}  long_side {LONG_SIDE}  tol {TOLERANCE}")
    print(f"{'config':20s} {'diceS':>7} {'clDice':>7} {'prec2':>7} {'rec2':>7} {'f1_2':>7}  boxes/img")
    print("-" * 76)
    # reference rows (union) from 2g, so the sweep sits between lower bound and ceiling
    print(f"{'union (whole)':20s} {0.147:7.3f} {0.154:7.3f} {0.222:7.3f} {0.365:7.3f} {0.213:7.3f}      -")
    for c in CONFS:
        m = metrics.evaluate_many(scores[c])
        print(f"{'YOLO-box c='+format(c,'.2f'):20s} {m['dice_strict']:7.3f} {m['cldice']:7.3f} "
              f"{m['precision']:7.3f} {m['recall']:7.3f} {m['f1']:7.3f}   {nbox[c]/n:6.2f}")
    print(f"{'union (oracle-box)':20s} {0.247:7.3f} {0.261:7.3f} {0.494:7.3f} {0.365:7.3f} {0.364:7.3f}      -")


if __name__ == "__main__":
    main()