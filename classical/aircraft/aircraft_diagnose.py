#!/usr/bin/env python3
"""
aircraft_diagnose.py

Is the low aircraft Dice (union ~0.147, oracle ~0.247) a REAL segmentation
failure, or an artifact of resolution / thin-structure metric harshness?
Three quick diagnostics, no tuning:

  1. Resolution report: native image vs native mask size, and the 1024 working
     size. If the GT mask is downscaled hard (e.g. 3000 -> 1024 nearest), thin
     cracks can go dashed and deflate recall/clDice before any method runs.

  2. Tolerance sweep on whole-image union: mean precision/recall/Dice/clDice at
     tolerance 0,1,2,3,5 px. If recall jumps a lot as tolerance grows, the
     pipeline is TRACING cracks but offset by 1-2 px (metric harshness). If
     recall stays flat and low, it is genuinely MISSING cracks (real failure).

  3. Overlays for the best and worst images by strict Dice, saved as PNGs:
     yellow = hit (TP), green = missed crack (FN), red = false positive (FP).
     Look at these - they answer the question faster than any number.

Run:  python3 aircraft_diagnose.py
Then open diagnose_overlays/ and upload a couple (one worst, one best) here.
"""
import glob, os
import numpy as np, cv2
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from aircraft_evaluation import load_pair, METHODS, IMG_DIR, MASK_DIR, LONG_SIDE

METHOD = "union"
TOLS   = [0, 1, 2, 3, 5]
N_SHOW = 6
OUT    = "diagnose_overlays"


def overlay(gray, gt, pred):
    g = gt > 127
    p = pred > 0
    gk = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # thicken for visibility
    pk = cv2.dilate(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    base = cv2.cvtColor((gray * 0.5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    base[gk & ~pk] = (0, 255, 0)     # FN  (missed crack)   -> green
    base[pk & ~gk] = (0, 0, 255)     # FP  (false positive) -> red
    base[gk & pk]  = (0, 255, 255)   # TP  (hit)            -> yellow
    return base


def main():
    os.makedirs(OUT, exist_ok=True)
    img_paths = sorted(glob.glob(f"{IMG_DIR}/*"))

    # ---- 1. resolution report ----
    print("== resolution report ==")
    iw, mw = [], []
    for ip in img_paths:
        im = cv2.imread(ip)
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = glob.glob(f"{MASK_DIR}/{stem}.*")
        mk = cv2.imread(mp[0], cv2.IMREAD_GRAYSCALE) if mp else None
        if im is None or mk is None:
            continue
        iw.append(im.shape[:2]); mw.append(mk.shape[:2])
    iw, mw = np.array(iw), np.array(mw)
    print(f"  native image  H {iw[:,0].min()}-{iw[:,0].max()}   W {iw[:,1].min()}-{iw[:,1].max()}")
    print(f"  native mask   H {mw[:,0].min()}-{mw[:,0].max()}   W {mw[:,1].min()}-{mw[:,1].max()}")
    print(f"  working long side: {LONG_SIDE}")
    mism = int(np.sum(np.any(iw != mw, axis=1)))
    print(f"  image/mask native-size mismatch: {mism}/{len(iw)} images")
    # mean GT crack pixels at native vs 1024 - shows if downscaling erodes thin cracks
    nat_px, w1024_px = [], []
    for ip in img_paths[:30]:
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = glob.glob(f"{MASK_DIR}/{stem}.*")
        if not mp:
            continue
        mk = cv2.imread(mp[0], cv2.IMREAD_GRAYSCALE)
        nat_px.append(int((mk > 127).sum()))
        s = LONG_SIDE / max(mk.shape)
        mk2 = cv2.resize(mk, (round(mk.shape[1]*s), round(mk.shape[0]*s)), interpolation=cv2.INTER_NEAREST)
        w1024_px.append(int((mk2 > 127).sum()) / (s * s))   # rescale count back to native area
    if nat_px:
        keep = np.mean(w1024_px) / np.mean(nat_px)
        print(f"  crack-pixel retention after 1024 downscale (first 30): {keep:.1%} "
              f"(<~85% => thin cracks eroding)")

    # ---- compute union + per-image strict Dice, and the tolerance sweep ----
    per = []
    tol_acc = {t: [] for t in TOLS}
    for ip in img_paths:
        gray, gt = load_pair(ip)
        if gt is None:
            continue
        pred = METHODS[METHOD](gray)
        for t in TOLS:
            tol_acc[t].append(metrics.evaluate(pred, gt, t))
        per.append((metrics.evaluate(pred, gt, 0)["dice_strict"], ip))

    # ---- 2. tolerance sweep ----
    print("\n== tolerance sweep (whole-image union) ==")
    print(f"  {'tol':>4} {'prec':>7} {'recall':>7} {'diceS':>7} {'clDice':>7}")
    for t in TOLS:
        m = metrics.evaluate_many(tol_acc[t])
        print(f"  {t:>4} {m['precision']:7.3f} {m['recall']:7.3f} {m['dice_strict']:7.3f} {m['cldice']:7.3f}")

    # ---- 3. overlays, best + worst ----
    print("\n== overlays ==")
    per.sort(key=lambda x: x[0])
    for tag, grp in [("worst", per[:N_SHOW]), ("best", per[-N_SHOW:][::-1])]:
        for rank, (d, ip) in enumerate(grp, 1):
            gray, gt = load_pair(ip)
            pred = METHODS[METHOD](gray)
            cv2.imwrite(f"{OUT}/{tag}{rank}_dice{d:.3f}_{os.path.basename(ip)}.png",
                        overlay(gray, gt, pred))
            print(f"  {tag} {rank}: Dice {d:.3f}  {os.path.basename(ip)}")
    print(f"\noverlays in {OUT}/   (yellow=hit, green=missed crack, red=false positive)")


if __name__ == "__main__":
    main()