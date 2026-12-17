#!/usr/bin/env python3
"""
front_end_ablation.py

The diagnose overlays showed the low aircraft Dice is BIMODAL: clear cracks trace
well (Dice 0.4-0.7), but faint hairline cracks on DARK, low-contrast surfaces score
~0 - the gradient detectors see no signal there. CLAHE (contrast enhancement) is
currently OFF and anisotropic denoising may be erasing faint cracks. This tests
front-end variants to see if we can rescue the low-contrast cases.

NOTE: it reimplements the union front-end (frangi | canny) with explicit knobs
rather than calling aircraft_evaluation.METHODS, because that module memoizes by
image only and would serve STALE cached results across different settings. The
"baseline (aniso, no CLAHE)" row should reproduce 2a union (diceS 0.147) - that's
the sanity check that the reimplementation is faithful.

Reports, per variant: mean Dice, MEDIAN Dice (the honest centre for a bimodal
spread), clDice, precision, recall, and how many images score ~0 (the "invisible
crack" cases). If CLAHE cuts the zeros and lifts the median, we found a real
improvement; if not, those cracks are fundamentally undetectable by gradients.

Run:  python3 front_end_ablation.py     (takes a while - 5 variants x 138 images)
"""
import glob, statistics
import numpy as np, cv2
from skimage.filters import frangi, threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, closing, dilation, disk
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from aircraft_evaluation import load_pair, IMG_DIR, TOLERANCE


def aniso(img, niter=15, kappa=30, gamma=0.15):
    out = img.astype(np.float32)
    for _ in range(niter):
        dN = np.roll(out, -1, 0) - out; dS = np.roll(out, 1, 0) - out
        dE = np.roll(out, -1, 1) - out; dW = np.roll(out, 1, 1) - out
        cN = 1 / (1 + (dN / kappa) ** 2); cS = 1 / (1 + (dS / kappa) ** 2)
        cE = 1 / (1 + (dE / kappa) ** 2); cW = 1 / (1 + (dW / kappa) ** 2)
        out += gamma * (cN * dN + cS * dS + cE * dE + cW * dW)
    return np.clip(out, 0, 255).astype(np.uint8)


def prep(gray, denoise, clahe, clip):
    if denoise == "aniso":
        g = aniso(gray)
    elif denoise == "bilateral":
        g = cv2.bilateralFilter(gray, 7, 50, 7)
    else:
        g = gray
    if clahe:
        g = cv2.createCLAHE(clip, (8, 8)).apply(g)
    return g


def seg_frangi(g):
    r = frangi(g / 255.0, sigmas=range(1, 4), black_ridges=True)
    t = threshold_otsu(r)
    m = apply_hysteresis_threshold(r, 0.3 * t, 0.7 * t)
    m = remove_small_objects(closing(m, disk(2)), 50)
    return dilation(m, disk(1)).astype(np.uint8) * 255


def seg_canny(g):
    edges = cv2.Canny(g, 50, 150)
    adap = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    m = (adap > 0) & (dilation(edges > 0, disk(3)))
    m = remove_small_objects(closing(m, disk(2)), 200)
    return dilation(m, disk(1)).astype(np.uint8) * 255


def union(gray, denoise, clahe, clip):
    g = prep(gray, denoise, clahe, clip)
    return ((seg_frangi(g) > 0) | (seg_canny(g) > 0)).astype(np.uint8) * 255


VARIANTS = [
    ("baseline (aniso, no CLAHE)", "aniso",     False, 2.0),
    ("aniso + CLAHE 2.0",          "aniso",     True,  2.0),
    ("aniso + CLAHE 4.0",          "aniso",     True,  4.0),
    ("no denoise + CLAHE 2.0",     "none",      True,  2.0),
    ("bilateral + CLAHE 2.0",      "bilateral", True,  2.0),
]


def main():
    pairs = []
    for ip in sorted(glob.glob(f"{IMG_DIR}/*")):
        gray, gt = load_pair(ip)
        if gt is not None:
            pairs.append((gray, gt))
    print(f"{len(pairs)} images\n")
    print(f"{'variant':28s} {'mean':>7} {'median':>7} {'clDice':>7} {'prec':>7} {'rec':>7}  zeros")
    print("-" * 80)
    for name, den, cl, clip in VARIANTS:
        es, dstrict = [], []
        for gray, gt in pairs:
            e = metrics.evaluate(union(gray, den, cl, clip), gt, TOLERANCE)
            es.append(e); dstrict.append(e["dice_strict"])
        m = metrics.evaluate_many(es)
        zeros = sum(1 for d in dstrict if d < 0.05)
        print(f"{name:28s} {m['dice_strict']:7.3f} {statistics.median(dstrict):7.3f} "
              f"{m['cldice']:7.3f} {m['precision']:7.3f} {m['recall']:7.3f}  {zeros:3d}/{len(dstrict)}")


if __name__ == "__main__":
    main()