"""DeepCrack / concrete evaluation: Frangi+Canny union vs a black-hat front-end.

Black-hat's threshold k is grid-searched on TRAIN (by Dice@TOL) and reported on TEST.
All metrics come from metrics.py -- nothing is defined here. Per-image strict-Dice
and clDice are written to concrete_per_image.csv for the Wilcoxon test.

Folder layout:
    {BASE}/train_img/*   {BASE}/train_lab/*
    {BASE}/test_img/*    {BASE}/test_lab/*
Run:
    CRACK_BASE=/path/to/concrete-dataset  python3 concrete_evaluation.py
"""
import glob, os, csv, warnings
import cv2, numpy as np
from skimage.filters import frangi, threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, closing, dilation, disk
from skimage.measure import label, regionprops
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics

warnings.filterwarnings("ignore")

# ------------------------- config -------------------------
BASE = os.environ.get("CRACK_BASE",
                      "/home/ebad-atif/Ebad/Sem5/ADIP/project/concrete-dataset")
TOL        = 2            # tolerance (px) for the boundary metrics
USE_CLAHE  = False
DENOISE    = "aniso"      # "aniso" or "bilateral"
BH_SE      = 15           # black-hat structuring-element size (>= widest crack)
BH_MINSIZE = 60           # drop blobs smaller than this
BH_ROUND   = 0.55         # drop blobs rounder than this (rivets/specks); None = off
K_GRID     = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25)
TRAIN_CAP  = None         # None = tune k on all train images


# ------------------------- front-ends -------------------------
def anisotropic_diffusion(img, niter=15, kappa=30, gamma=0.15):
    out = img.astype(np.float32)
    for _ in range(niter):
        dN = np.roll(out, -1, 0) - out; dS = np.roll(out, 1, 0) - out
        dE = np.roll(out, -1, 1) - out; dW = np.roll(out, 1, 1) - out
        cN = 1.0 / (1.0 + (dN / kappa) ** 2); cS = 1.0 / (1.0 + (dS / kappa) ** 2)
        cE = 1.0 / (1.0 + (dE / kappa) ** 2); cW = 1.0 / (1.0 + (dW / kappa) ** 2)
        out += gamma * (cN * dN + cS * dS + cE * dE + cW * dW)
    return np.clip(out, 0, 255).astype(np.uint8)


def denoise(gray):
    if DENOISE == "aniso":
        return anisotropic_diffusion(gray)
    return cv2.bilateralFilter(gray, 7, 50, 7)


def _base(gray):
    den = denoise(gray)
    return cv2.createCLAHE(2.0, (8, 8)).apply(den) if USE_CLAHE else den


def segment_frangi(gray):
    base = _base(gray)
    ridges = frangi(base / 255.0, sigmas=range(1, 4), black_ridges=True)
    t = threshold_otsu(ridges)
    m = apply_hysteresis_threshold(ridges, 0.3 * t, 0.7 * t)
    m = remove_small_objects(closing(m, disk(2)), 50)
    return (dilation(m, disk(1))).astype(np.uint8) * 255


def segment_canny(gray):
    den = denoise(gray)
    edges = cv2.Canny(den, 50, 150)
    adap = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 15, 8)
    m = (adap > 0) & dilation(edges > 0, disk(3))
    m = remove_small_objects(closing(m, disk(2)), 200)
    return (dilation(m, disk(1))).astype(np.uint8) * 255


def segment_union(gray):
    return ((segment_frangi(gray) > 0) | (segment_canny(gray) > 0)).astype(np.uint8) * 255


def segment_blackhat(gray, k=1.5):
    # black-hat (closing - image) lights up thin dark cracks; threshold at mean + k*std,
    # then drop small and round blobs and bridge 1px gaps
    base = _base(gray)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BH_SE, BH_SE))
    bh = cv2.morphologyEx(base, cv2.MORPH_BLACKHAT, se)
    m = bh > (bh.mean() + k * bh.std())
    m = remove_small_objects(m, BH_MINSIZE)
    if BH_ROUND is not None:
        lab = label(m); keep = np.zeros_like(m)
        for r in regionprops(lab):
            per = r.perimeter if r.perimeter > 0 else 1.0
            if 4 * np.pi * r.area / (per * per) <= BH_ROUND:
                keep[lab == r.label] = True
        m = keep
    return closing(m, disk(1)).astype(np.uint8) * 255


# ------------------------- data -------------------------
def load(ip, lp):
    gray = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2GRAY)
    gt = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
    if gt.shape != gray.shape:
        gt = cv2.resize(gt, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    return gray, gt


def pairs(split):
    out = []
    for ip in sorted(glob.glob(f"{BASE}/{split}_img/*")):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = glob.glob(f"{BASE}/{split}_lab/{stem}.*")
        if lp:
            out.append((ip, lp[0]))
    return out


# ------------------------- run -------------------------
def main():
    train = pairs("train")
    print(f"BASE = {BASE}")
    print(f"train pairs: {len(train)}  |  grid-searching black-hat k on train ...")
    cap = train[:TRAIN_CAP] if TRAIN_CAP else train
    best_k, best = K_GRID[0], -1
    for k in K_GRID:
        sc = [metrics.dice(segment_blackhat(gray, k), gt, TOL) for gray, gt in
              (load(ip, lp) for ip, lp in cap)]
        mean = float(np.mean(sc)) if sc else 0.0
        print(f"   k={k:<5} train dice@{TOL}px = {mean:.3f}")
        if mean > best:
            best_k, best = k, mean
    print(f"   -> chosen k = {best_k}\n")

    test = pairs("test")
    print(f"test pairs: {len(test)}")
    res = {"union": [], "blackhat": []}
    for i, (ip, lp) in enumerate(test):
        gray, gt = load(ip, lp)
        res["union"].append(metrics.evaluate(segment_union(gray), gt, TOL))
        res["blackhat"].append(metrics.evaluate(segment_blackhat(gray, best_k), gt, TOL))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(test)}")

    # per-image scores for the Wilcoxon test (strict Dice and clDice are tolerance-independent)
    with open("concrete_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "union_diceS", "blackhat_diceS", "union_clDice", "blackhat_clDice"])
        for i in range(len(test)):
            w.writerow([i, res["union"][i]["dice_strict"], res["blackhat"][i]["dice_strict"],
                        res["union"][i]["cldice"], res["blackhat"][i]["cldice"]])

    print(f"\n{'method':10} {'dice2':>6} {'iou2':>6} {'prec2':>6} {'rec2':>6} "
          f"{'f1_2':>6} {'diceS':>6} {'clDice':>6}  (n={len(test)})")
    print("-" * 72)
    for name, lst in res.items():
        m = metrics.evaluate_many(lst)
        print(f"{name:10} {m['dice']:6.3f} {m['iou']:6.3f} {m['precision']:6.3f} "
              f"{m['recall']:6.3f} {m['f1']:6.3f} {m['dice_strict']:6.3f} {m['cldice']:6.3f}")


if __name__ == "__main__":
    main()