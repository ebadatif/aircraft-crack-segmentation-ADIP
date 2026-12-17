"""Aircraft pixel-level evaluation against the hand-traced GT masks in aircraft_crack_gt_v1/.

Pipelines compared: Frangi, Canny, their union, the black-hat front end (ported from the
concrete pipeline), and the union / black-hat with Stage 3 rivet-and-seam suppression on top.
Stage 3 is the paper's contribution, so the key question is union vs union+s3.

Images are resized so the long side is LONG_SIDE (1024) before running, because the Stage 3
rivet radii are set for that working size; the GT mask is resized to match. Metrics come from
the shared metrics.py. Per-image scores (with each image's burst id) are written to
aircraft_per_image.csv for the Wilcoxon test.

Run:  python3 aircraft_evaluation.py
"""
import glob, os, csv, warnings
import numpy as np, cv2
from skimage.filters import frangi, threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, closing, dilation, disk, skeletonize
from skimage.measure import label as cc_label, regionprops
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics

warnings.filterwarnings("ignore")

# ===================== global settings =====================
USE_CLAHE = False
DENOISE   = "aniso"       # "aniso" or "bilateral"

# black-hat front end (settings frozen on DeepCrack; BH_K chosen there by grid search)
BH_SE      = 15           # structuring-element size (>= widest crack)
BH_MINSIZE = 60           # drop blobs smaller than this
BH_ROUND   = 0.55         # drop blobs rounder than this (rivets/specks); None = off
BH_K       = 2.0          # threshold = mean + BH_K * std of the black-hat response

# ---------- Stage 3 parameters (all at the 1024 px working size) ----------
# rivet / fastener detection: circular Hough, then a radial-gradient check
RIVET_RMIN       = 10          # smallest rivet radius to look for
RIVET_RMAX       = 45          # largest
RIVET_HOUGH_P1   = 100         # Canny high threshold inside HoughCircles
RIVET_HOUGH_P2   = 18          # permissive; the radial-gradient test does the real filtering
RIVET_RADIAL_THR = 0.7         # min fraction of the ring that looks like a rivet edge
RIVET_DISK_K     = 1.25        # removal disk radius = RIVET_DISK_K * detected radius

# panel-seam suppression: long straight runs the mask follows
SEAM_LEN_FRAC    = 0.18        # min straight run, as a fraction of the long side
SEAM_ANGLE_STEP  = 5           # orientations tried, in degrees
SEAM_HOUGH_THRESH = 40
SEAM_HOUGH_GAP   = 15
SEAM_THICK       = 3
MIN_KEEP         = 60          # drop fragments smaller than this after suppression

# extra rules used ONLY by stage3x (straight-band removal + group filter)
BAND_MERGE       = 12
BAND_LEN_FRAC    = 0.20
BAND_TOL         = 8
BAND_INLIER      = 0.85
FILT_MERGE       = 20
FILT_MIN_PX      = 100
FILT_MIN_SIDE    = 30
FILT_MIN_CONTRAST = 10.0


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# cache the last denoise/segment result so union and the +s3 variants don't recompute it
def _memo(fn):
    last = {}
    def wrapper(gray, *a, **k):
        key = (gray.shape, hash(gray.tobytes()), a, tuple(sorted(k.items())))
        if last.get("key") != key:
            last["key"], last["val"] = key, fn(gray, *a, **k)
        return last["val"]
    wrapper.__name__ = fn.__name__
    return wrapper


# ===================== base segmentation pipelines =====================
def anisotropic_diffusion(img, niter=15, kappa=30, gamma=0.15):
    out = img.astype(np.float32)
    for _ in range(niter):
        dN = np.roll(out, -1, 0) - out
        dS = np.roll(out,  1, 0) - out
        dE = np.roll(out, -1, 1) - out
        dW = np.roll(out,  1, 1) - out
        cN = 1.0 / (1.0 + (dN / kappa) ** 2)
        cS = 1.0 / (1.0 + (dS / kappa) ** 2)
        cE = 1.0 / (1.0 + (dE / kappa) ** 2)
        cW = 1.0 / (1.0 + (dW / kappa) ** 2)
        out += gamma * (cN * dN + cS * dS + cE * dE + cW * dW)
    return np.clip(out, 0, 255).astype(np.uint8)


@_memo
def denoise(gray):
    if DENOISE == "aniso":
        return anisotropic_diffusion(gray)
    return cv2.bilateralFilter(gray, 7, 50, 7)


def _base(gray):
    den = denoise(gray)
    return cv2.createCLAHE(2.0, (8, 8)).apply(den) if USE_CLAHE else den


# Frangi ridge detector on the denoised image
@_memo
def segment_frangi(gray):
    base = _base(gray)
    ridges = frangi(base / 255.0, sigmas=range(1, 4), black_ridges=True)
    t = threshold_otsu(ridges)
    m = apply_hysteresis_threshold(ridges, 0.3 * t, 0.7 * t)
    m = remove_small_objects(closing(m, disk(2)), 50)
    m = dilation(m, disk(1))
    return m.astype(np.uint8) * 255


# Canny edges gated by an inverse adaptive threshold
@_memo
def segment_canny(gray):
    den = denoise(gray)
    edges = cv2.Canny(den, 50, 150)
    adap = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    m = (adap > 0) & dilation(edges > 0, disk(3))
    m = remove_small_objects(closing(m, disk(2)), 200)
    m = dilation(m, disk(1))
    return m.astype(np.uint8) * 255


def segment_union(gray):
    return ((segment_frangi(gray) > 0) | (segment_canny(gray) > 0)).astype(np.uint8) * 255


# black-hat front end, ported from the concrete pipeline (k frozen on DeepCrack)
def segment_blackhat(gray):
    base = _base(gray)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BH_SE, BH_SE))
    bh = cv2.morphologyEx(base, cv2.MORPH_BLACKHAT, se)
    m = bh > (bh.mean() + BH_K * bh.std())
    m = remove_small_objects(m, BH_MINSIZE)
    if BH_ROUND is not None:
        lab = cc_label(m); keep = np.zeros_like(m)
        for r in regionprops(lab):
            per = r.perimeter if r.perimeter > 0 else 1.0
            if 4 * np.pi * r.area / (per * per) <= BH_ROUND:
                keep[lab == r.label] = True
        m = keep
    return closing(m, disk(1)).astype(np.uint8) * 255


# ===================== Stage 3: rivet / seam false-positive suppression =====================
_fastener_cache = {}


def _radial_score(gx, gy, mag, tmag, x, y, r, n=72):
    # fraction of ring points where a strong gradient points along the radius (rivet heads ~1, texture low)
    H, W = mag.shape
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = np.round(x + r * np.cos(ang)).astype(int)
    ys = np.round(y + r * np.sin(ang)).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    if ok.sum() < 0.7 * n:
        return 0.0
    xs, ys, ang = xs[ok], ys[ok], ang[ok]
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    m = mag[ys, xs]
    u = np.stack([np.cos(ang), np.sin(ang)], 1)
    return float(((np.abs((g * u).sum(1)) / (m + 1e-6) > 0.8) & (m > tmag)).mean())


def detect_fasteners(gray):
    # (N,3) x,y,r rivets; cached for the last image so several pipelines share one detection
    key = (gray.shape, hash(gray.tobytes()))
    if _fastener_cache.get("key") == key:
        return _fastener_cache["val"]
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(RIVET_RMIN * 2, 8),
                         param1=RIVET_HOUGH_P1, param2=RIVET_HOUGH_P2,
                         minRadius=RIVET_RMIN, maxRadius=RIVET_RMAX)
    out = np.zeros((0, 3), int)
    if c is not None:
        f = blur.astype(np.float32)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        tmag = np.percentile(mag, 70)
        keep = [(x, y, r) for x, y, r in np.round(np.asarray(c).reshape(-1, 3)).astype(int)
                if _radial_score(gx, gy, mag, tmag, x, y, r) >= RIVET_RADIAL_THR]
        out = np.array(keep, int).reshape(-1, 3)
    _fastener_cache["key"], _fastener_cache["val"] = key, out
    return out


def fastener_disks(shape, circles):
    m = np.zeros(shape, np.uint8)
    for x, y, r in circles:
        cv2.circle(m, (int(x), int(y)), int(np.ceil(r * RIVET_DISK_K)), 1, -1)
    return m > 0


def line_kernel(length, angle_deg):
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx = np.cos(np.deg2rad(angle_deg)) * c
    dy = np.sin(np.deg2rad(angle_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def seam_mask(mask, fill=None):
    own = mask.astype(bool)
    work = own | fill if fill is not None else own
    if not work.any():
        return np.zeros_like(own)
    seam_len = int(SEAM_LEN_FRAC * max(own.shape)) | 1
    sk = skeletonize(work)
    m = (cv2.dilate(sk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)
    # keep only skeleton that survives a long straight opening at some angle
    op = np.zeros_like(m)
    for ang in range(0, 180, SEAM_ANGLE_STEP):
        op |= cv2.morphologyEx(m, cv2.MORPH_OPEN, line_kernel(seam_len, ang))
    seam = cv2.dilate(op, _disk(SEAM_THICK)) > 0
    # plus Hough lines the mask follows for >= 90% of their length
    lines = cv2.HoughLinesP(sk.astype(np.uint8) * 255, 1, np.pi / 180, SEAM_HOUGH_THRESH,
                            minLineLength=seam_len, maxLineGap=SEAM_HOUGH_GAP)
    if lines is not None:
        near = cv2.dilate(m, _disk(SEAM_THICK)) > 0
        hl = np.zeros_like(m)
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4).astype(int).tolist():
            probe = np.zeros_like(m)
            cv2.line(probe, (x1, y1), (x2, y2), 1, 1)
            if near[probe > 0].mean() >= 0.9:
                cv2.line(hl, (x1, y1), (x2, y2), 1, 2 * SEAM_THICK + 1)
        seam |= hl > 0
    seam = cv2.dilate(seam.astype(np.uint8), _disk(2 * SEAM_THICK)) > 0   # recover full seam width
    return seam & own


def _drop_small(m, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def stage3(mask, gray, fasteners=True, seams=True, debug=False):
    # remove rivet disks and panel seams from the mask
    mask = mask.astype(bool)
    circles = detect_fasteners(gray) if fasteners else np.zeros((0, 3), int)
    excl = fastener_disks(mask.shape, circles)
    seam = seam_mask(mask, excl) if seams else np.zeros_like(mask)
    out = mask & ~excl & ~seam
    out = _drop_small(out, MIN_KEEP) if MIN_KEEP else out
    if debug:
        return out, dict(circles=circles, removed_fast=mask & excl, removed_seam=mask & seam & ~excl)
    return out


# ---- stage3x: stage3 plus a straight-band rule and a group filter ----
def _groups(mask, merge):
    # connected groups after dilating by `merge` px; labels mapped back onto the original pixels
    k = _disk(max(int(merge), 1))
    n, lab = cv2.connectedComponents((cv2.dilate(mask.astype(np.uint8), k) > 0).astype(np.uint8), connectivity=8)
    return n, lab * mask.astype(lab.dtype)


def band_mask(mask):
    # remove long straight bands (panel gaps) the skeleton seam test misses; off-axis crack branches survive
    mask = mask.astype(bool)
    out = np.zeros_like(mask)
    if not mask.any():
        return out
    min_len = BAND_LEN_FRAC * max(mask.shape)
    n, lab = _groups(mask, BAND_MERGE)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 50:
            continue
        P = np.stack([xs, ys], 1).astype(np.float64)
        P -= P.mean(0)
        w, v = np.linalg.eigh(np.cov(P.T))
        u = v[:, 1]                       # principal axis
        t = P @ u
        s_ = np.abs(P @ v[:, 0])
        if t.max() - t.min() < min_len:
            continue
        on = s_ <= BAND_TOL
        if on.mean() >= BAND_INLIER:
            out[ys[on], xs[on]] = True
    return cv2.dilate(out.astype(np.uint8), _disk(2)) > 0


def group_filter(mask, gray):
    # mask of pixels to REMOVE: whole groups too small, too boxy-tiny, or not darker than their surroundings
    mask = mask.astype(bool)
    rem = np.zeros_like(mask)
    if not mask.any():
        return rem
    n, lab = _groups(mask, FILT_MERGE)
    g = gray.astype(np.float32)
    for i in range(1, n):
        grp = lab == i
        ys, xs = np.nonzero(grp)
        if len(xs) == 0:
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        drop = len(xs) < FILT_MIN_PX or max(bw, bh) < FILT_MIN_SIDE
        if not drop:
            x0, x1 = max(xs.min() - 16, 0), xs.max() + 17
            y0, y1 = max(ys.min() - 16, 0), ys.max() + 17
            gm = grp[y0:y1, x0:x1].astype(np.uint8)
            ring = (cv2.dilate(gm, _disk(15)) > 0) & ~(cv2.dilate(gm, _disk(4)) > 0)
            win = g[y0:y1, x0:x1]
            if ring.sum() >= 20:
                drop = (win[ring].mean() - win[gm > 0].mean()) < FILT_MIN_CONTRAST
        if drop:
            rem |= grp
    return rem


def stage3x(mask, gray, fasteners=True, seams=True, bands=True, filt=True, debug=False):
    # stage3 + seams found with AND without rivet disks + straight bands, then the group filter
    mask = mask.astype(bool)
    circles = detect_fasteners(gray) if fasteners else np.zeros((0, 3), int)
    excl = fastener_disks(mask.shape, circles)
    seam = np.zeros_like(mask)
    if seams:
        seam = seam_mask(mask, None) | (seam_mask(mask, excl) if fasteners else False)
    band = band_mask(mask & ~excl & ~seam) if bands else np.zeros_like(mask)
    keep = mask & ~excl & ~seam & ~band
    keep = _drop_small(keep, MIN_KEEP) if MIN_KEEP else keep
    filt_rm = group_filter(keep, gray) if filt else np.zeros_like(mask)
    out = keep & ~filt_rm
    if debug:
        return out, dict(circles=circles, removed_fast=mask & excl,
                         removed_seam=mask & (seam | band) & ~excl, removed_filt=filt_rm)
    return out


# ===================== method registry =====================
# each method is a function gray -> binary mask (0/255). +s3 / +s3x wrap a base method in Stage 3.
def _s3wrap(fn, **kw):
    return lambda g: (stage3(fn(g) > 0, g, **kw).astype(np.uint8) * 255)


def _s3xwrap(fn, **kw):
    return lambda g: (stage3x(fn(g) > 0, g, **kw).astype(np.uint8) * 255)


METHODS = {
    # base pipelines
    "frangi":        segment_frangi,
    "canny":         segment_canny,
    "union":         segment_union,
    "blackhat":      segment_blackhat,
    # base + Stage 3 (rivets + seams)
    "union+s3":      _s3wrap(segment_union),
    "blackhat+s3":   _s3wrap(segment_blackhat),
    "union+fast":    _s3wrap(segment_union, seams=False),      # ablation: rivets only
    "union+seam":    _s3wrap(segment_union, fasteners=False),  # ablation: seams only
    # base + Stage 3x (adds straight-band removal and the group filter)
    "union+s3x":     _s3xwrap(segment_union),
    "blackhat+s3x":  _s3xwrap(segment_blackhat),
    "union+band":    _s3xwrap(segment_union, filt=False),
    "union+gfilt":   _s3xwrap(segment_union, bands=False, seams=False, fasteners=False),
}

# which methods to actually run and print
METHODS_TO_RUN = ["frangi", "canny", "union", "blackhat",
                  "union+s3", "blackhat+s3", "union+s3x", "blackhat+s3x"]
DEFAULT_METHODS = METHODS_TO_RUN   # used by aircraft_box_eval.py / aircraft_boxes.py


# ===================== data =====================
IMG_DIR   = "aircraft_crack_gt_v1/images"
MASK_DIR  = "aircraft_crack_gt_v1/masks"
INDEX_CSV = "aircraft_crack_gt_v1/index.csv"   # has 'file' and 'burst' columns
LONG_SIDE = 1024
TOLERANCE = 2


def burst_of(index_csv):
    # file (e.g. 0003_train.jpg) -> burst id, so photos of the same crack can be grouped
    if not os.path.exists(index_csv):
        return {}
    return {r["file"]: int(r["burst"]) for r in csv.DictReader(open(index_csv))}


def load_pair(img_path):
    gray = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2GRAY)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    mp = glob.glob(f"{MASK_DIR}/{stem}.*")
    if not mp:
        return None, None
    gt = cv2.imread(mp[0], cv2.IMREAD_GRAYSCALE)
    if LONG_SIDE:
        s = LONG_SIDE / max(gray.shape)
        gray = cv2.resize(gray, (round(gray.shape[1] * s), round(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if gt.shape != gray.shape:
        gt = cv2.resize(gt, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    return gray, gt


# ===================== run =====================
def main():
    bursts = burst_of(INDEX_CSV)
    img_paths = sorted(glob.glob(f"{IMG_DIR}/*"))
    print(f"found {len(img_paths)} images in {IMG_DIR}")

    scores = {name: [] for name in METHODS_TO_RUN}
    rows = []   # long format: one row per (image, method) for the Wilcoxon test
    for i, ip in enumerate(img_paths, 1):
        gray, gt = load_pair(ip)
        if gt is None:
            print("  no mask for", os.path.basename(ip)); continue
        fname = os.path.basename(ip)
        for name in METHODS_TO_RUN:
            e = metrics.evaluate(METHODS[name](gray), gt, TOLERANCE)
            scores[name].append(e)
            rows.append([fname, bursts.get(fname, -1), name,
                         e["dice_strict"], e["cldice"], e["precision"], e["recall"], e["f1"]])
        print(f"  {i}/{len(img_paths)} {fname}")

    with open("aircraft_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "burst", "method", "dice_strict", "cldice", "precision", "recall", "f1"])
        w.writerows(rows)

    print(f"\nimages: {IMG_DIR}   long_side: {LONG_SIDE}   tolerance: {TOLERANCE}")
    print(f"{'method':14s} {'diceS':>7} {'clDice':>7} {'prec2':>7} {'rec2':>7} {'f1_2':>7}  (n)")
    print("-" * 64)
    for name in METHODS_TO_RUN:
        if not scores[name]:
            continue
        m = metrics.evaluate_many(scores[name])
        print(f"{name:14s} {m['dice_strict']:7.3f} {m['cldice']:7.3f} {m['precision']:7.3f} "
              f"{m['recall']:7.3f} {m['f1']:7.3f}  ({len(scores[name])})")


if __name__ == "__main__":
    main()