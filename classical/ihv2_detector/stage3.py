"""Stage 3: rivet- and seam-aware false-positive suppression, applied to a binary prediction (geometry only).

  stage3(mask, gray)                 fasteners + seams
  stage3(mask, gray, seams=False)    fasteners only      stage3(mask, gray, fasteners=False)   seams only
Lessons baked in (found while testing on synthetic seam+rivet images):
  * seams are detected on the ORIGINAL mask and rivet disks are merged in first - rivets sit on seams and cut them into
    pieces shorter than the opening length, so removing rivets first would let the seam survive;
  * straightness is tested on the mask SKELETON (a thick blob lets a long linear element squeeze through gentle bends and
    clips straight crack runs); a Hough line is accepted only if the mask follows it for >= 90% of its length.
"""
from dataclasses import dataclass
import cv2, numpy as np
from skimage.morphology import skeletonize


@dataclass
class S3Cfg:
    r_min: int = 10              # rivet radius range in pixels at the 1024 px working size  -> TUNE with stage3_preview.py
    r_max: int = 45
    hough_p1: int = 100
    hough_p2: int = 18           # permissive on purpose: the radial-gradient test below does the real filtering
    radial_thr: float = 0.7      # fraction of ring points whose image gradient points along the radius
    fastener_k: float = 1.25     # removal disk = fastener_k * r
    seam_len_frac: float = 0.18  # minimum straight run, as a fraction of the image's long side (longer = safer for cracks)
    seam_angle_step: int = 5
    hough_thresh: int = 40
    hough_gap: int = 15
    seam_thick: int = 3
    min_keep: int = 60           # drop leftover fragments smaller than this many pixels after suppression
    # ---- v2 additions (used by stage3x only) ----
    band_merge: int = 12         # px: dilate before grouping fragments into one candidate band
    band_len_frac: float = 0.20  # a group must span at least this fraction of the long side to count as a band
    band_tol: int = 8            # px: pixels within this distance of the group's principal axis are 'on the line'
    band_inlier: float = 0.85    # fraction of the group's pixels that must be on that line (so branching cracks survive)
    filt_merge: int = 20         # px: grouping distance for the box filter (same idea as box_iou_eval --merge)
    filt_min_px: int = 100       # drop a group with fewer predicted pixels than this
    filt_min_side: int = 30      # drop a group whose box is shorter than this on BOTH sides (px at the working size)
    filt_min_contrast: float = 10.0  # drop a group not darker than its surroundings by this many grey levels (cracks are dark)


CFG = S3Cfg()


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


_last = {}
def _radial_score(gx, gy, mag, tmag, x, y, r, n=72):
    """Fraction of ring points where a strong gradient is aligned (either sign) with the radius.
    Rivet heads: ~1. Foliage / texture / random edges: low. Much more selective than 'an edge exists on the ring'."""
    H, W = mag.shape; ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = np.round(x + r * np.cos(ang)).astype(int), np.round(y + r * np.sin(ang)).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    if ok.sum() < 0.7 * n: return 0.0
    xs, ys, ang = xs[ok], ys[ok], ang[ok]
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1); m = mag[ys, xs]; u = np.stack([np.cos(ang), np.sin(ang)], 1)
    return float(((np.abs((g * u).sum(1)) / (m + 1e-6) > 0.8) & (m > tmag)).mean())


def detect_fasteners(gray, cfg=CFG):
    """(N,3) array of x, y, r. Cached for the last image so several pipelines share one detection."""
    key = (gray.shape, hash(gray.tobytes()), cfg.r_min, cfg.r_max, cfg.hough_p1, cfg.hough_p2, cfg.radial_thr)
    if _last.get("key") == key: return _last["val"]
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(cfg.r_min * 2, 8), param1=cfg.hough_p1,
                         param2=cfg.hough_p2, minRadius=cfg.r_min, maxRadius=cfg.r_max)
    out = np.zeros((0, 3), int)
    if c is not None:
        f = blur.astype(np.float32)
        gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy); tmag = np.percentile(mag, 70)
        keep = [(x, y, r) for x, y, r in np.round(np.asarray(c).reshape(-1, 3)).astype(int) if _radial_score(gx, gy, mag, tmag, x, y, r) >= cfg.radial_thr]
        out = np.array(keep, int).reshape(-1, 3)
    _last["key"], _last["val"] = key, out
    return out


def fastener_disks(shape, circles, cfg=CFG):
    m = np.zeros(shape, np.uint8)
    for x, y, r in circles: cv2.circle(m, (int(x), int(y)), int(np.ceil(r * cfg.fastener_k)), 1, -1)
    return m > 0


def line_kernel(length, angle_deg):
    k = np.zeros((length, length), np.uint8); c = length // 2
    dx, dy = np.cos(np.deg2rad(angle_deg)) * c, np.sin(np.deg2rad(angle_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def seam_mask(mask, fill=None, cfg=CFG):
    own = mask.astype(bool)
    work = own | fill if fill is not None else own
    if not work.any(): return np.zeros_like(own)
    seam_len = int(cfg.seam_len_frac * max(own.shape)) | 1
    sk = skeletonize(work)
    m = (cv2.dilate(sk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)
    op = np.zeros_like(m)
    for ang in range(0, 180, cfg.seam_angle_step):
        op |= cv2.morphologyEx(m, cv2.MORPH_OPEN, line_kernel(seam_len, ang))
    seam = cv2.dilate(op, _disk(cfg.seam_thick)) > 0
    lines = cv2.HoughLinesP(sk.astype(np.uint8) * 255, 1, np.pi / 180, cfg.hough_thresh,
                            minLineLength=seam_len, maxLineGap=cfg.hough_gap)
    if lines is not None:
        near = cv2.dilate(m, _disk(cfg.seam_thick)) > 0; hl = np.zeros_like(m)
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4).astype(int).tolist():   # (N,1,4) or (N,4) depending on OpenCV version
            probe = np.zeros_like(m); cv2.line(probe, (x1, y1), (x2, y2), 1, 1)
            if near[probe > 0].mean() >= 0.9: cv2.line(hl, (x1, y1), (x2, y2), 1, 2 * cfg.seam_thick + 1)
        seam |= hl > 0
    seam = cv2.dilate(seam.astype(np.uint8), _disk(2 * cfg.seam_thick)) > 0      # recover the seam's full width
    return seam & own


def _drop_small(m, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def stage3(mask, gray, cfg=CFG, fasteners=True, seams=True, debug=False):
    mask = mask.astype(bool)
    circles = detect_fasteners(gray, cfg) if fasteners else np.zeros((0, 3), int)
    excl = fastener_disks(mask.shape, circles, cfg)
    seam = seam_mask(mask, excl, cfg) if seams else np.zeros_like(mask)
    out = _drop_small(mask & ~excl & ~seam, cfg.min_keep) if cfg.min_keep else (mask & ~excl & ~seam)
    if debug: return out, dict(circles=circles, removed_fast=mask & excl, removed_seam=mask & seam & ~excl)
    return out


# ======================= v2: double seam pass + straight-band rule + group filter =======================
def _groups(mask, merge):
    """connected groups of mask after dilating by `merge` px; returns (n, labels) with labels on the ORIGINAL mask pixels."""
    k = _disk(max(int(merge), 1))
    n, lab = cv2.connectedComponents((cv2.dilate(mask.astype(np.uint8), k) > 0).astype(np.uint8), connectivity=8)
    return n, lab * mask.astype(lab.dtype)


def band_mask(mask, cfg=CFG):
    """Long straight bands the skeleton-based seam test can miss (e.g. a thick dark panel gap = two parallel edges).
    For each merged group: fit its principal axis; if the group spans >= band_len_frac of the long side and
    >= band_inlier of its pixels lie within band_tol px of that axis, remove those on-axis pixels (off-axis pixels,
    e.g. a crack branching off the seam, are kept)."""
    mask = mask.astype(bool); out = np.zeros_like(mask)
    if not mask.any(): return out
    min_len = cfg.band_len_frac * max(mask.shape)
    n, lab = _groups(mask, cfg.band_merge)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 50: continue
        P = np.stack([xs, ys], 1).astype(np.float64); P -= P.mean(0)
        w, v = np.linalg.eigh(np.cov(P.T)); u = v[:, 1]                     # principal axis
        t, s_ = P @ u, np.abs(P @ v[:, 0])
        if t.max() - t.min() < min_len: continue
        on = s_ <= cfg.band_tol
        if on.mean() >= cfg.band_inlier: out[ys[on], xs[on]] = True
    return cv2.dilate(out.astype(np.uint8), _disk(2)) > 0


def group_filter(mask, gray, cfg=CFG):
    """Drop whole groups that cannot be a crack: too few pixels, a tiny box, or not darker than their surroundings.
    Returns the mask of pixels to REMOVE."""
    mask = mask.astype(bool); rem = np.zeros_like(mask)
    if not mask.any(): return rem
    n, lab = _groups(mask, cfg.filt_merge); g = gray.astype(np.float32)
    for i in range(1, n):
        grp = lab == i; ys, xs = np.nonzero(grp)
        if len(xs) == 0: continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        drop = len(xs) < cfg.filt_min_px or max(bw, bh) < cfg.filt_min_side
        if not drop:
            x0, x1, y0, y1 = max(xs.min() - 16, 0), xs.max() + 17, max(ys.min() - 16, 0), ys.max() + 17   # local window only
            gm = grp[y0:y1, x0:x1].astype(np.uint8)
            ring = (cv2.dilate(gm, _disk(15)) > 0) & ~(cv2.dilate(gm, _disk(4)) > 0)
            win = g[y0:y1, x0:x1]
            if ring.sum() >= 20: drop = (win[ring].mean() - win[gm > 0].mean()) < cfg.filt_min_contrast
        if drop: rem |= grp
    return rem


def stage3x(mask, gray, cfg=CFG, fasteners=True, seams=True, bands=True, filt=True, debug=False):
    """stage3 + (a) seams found with AND without rivet disks merged in (union), (b) straight-band rule, (c) group filter.
    Order: fasteners/seams/bands first, then the group filter on what is left."""
    mask = mask.astype(bool)
    circles = detect_fasteners(gray, cfg) if fasteners else np.zeros((0, 3), int)
    excl = fastener_disks(mask.shape, circles, cfg)
    seam = np.zeros_like(mask)
    if seams: seam = seam_mask(mask, None, cfg) | (seam_mask(mask, excl, cfg) if fasteners else False)
    band = band_mask(mask & ~excl & ~seam, cfg) if bands else np.zeros_like(mask)
    keep = mask & ~excl & ~seam & ~band
    keep = _drop_small(keep, cfg.min_keep) if cfg.min_keep else keep
    filt_rm = group_filter(keep, gray, cfg) if filt else np.zeros_like(mask)
    out = keep & ~filt_rm
    if debug:
        return out, dict(circles=circles, removed_fast=mask & excl, removed_seam=mask & (seam | band) & ~excl,
                         removed_filt=filt_rm)
    return out
