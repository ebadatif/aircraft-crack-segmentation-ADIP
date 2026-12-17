"""Base pipelines used by classical_arm.py (through methods_stage3.py).

  frangi / canny / union      your improved concrete pipeline (anisotropic diffusion), logic copied unchanged
  frangi_bilat / canny_bilat  your original bilateral version (kept for the improved-vs-original comparison)
  <name>+roi                  same method, predictions inside the background mask (foliage / sky / wing-vs-sky edge) removed

Speed: denoise / Frangi / Canny / ROI are each computed ONCE per image (last-result cache), so 'union' and the '+roi'
variants cost almost nothing extra. Add Stage-3 pipelines to METHODS at the bottom later.
"""
import numpy as np, cv2
from skimage.filters import frangi, threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, closing, dilation, disk

USE_CLAHE = False
DENOISE = "aniso"      # "aniso" or "bilateral"


def _memo(fn):
    last = {}
    def wrapper(gray, *a, **k):
        key = (gray.shape, hash(gray.tobytes()), a, tuple(sorted(k.items())))
        if last.get("key") != key:
            last["key"], last["val"] = key, fn(gray, *a, **k)
        return last["val"]
    wrapper.__name__ = fn.__name__
    return wrapper


# ---------------- your improved pipeline (unchanged logic) ----------------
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


@_memo
def segment(gray):
    den = denoise(gray)
    base = cv2.createCLAHE(2.0, (8, 8)).apply(den) if USE_CLAHE else den
    ridges = frangi(base / 255.0, sigmas=range(1, 4), black_ridges=True)
    t = threshold_otsu(ridges)
    m = apply_hysteresis_threshold(ridges, 0.3 * t, 0.7 * t)
    m = remove_small_objects(closing(m, disk(2)), 50)
    m = dilation(m, disk(1))
    return m.astype(np.uint8) * 255


@_memo
def segment_canny(gray):
    den = denoise(gray)
    edges = cv2.Canny(den, 50, 150)
    adap = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    m = (adap > 0) & dilation(edges > 0, disk(3))
    m = remove_small_objects(closing(m, disk(2)), 200)
    m = dilation(m, disk(1))
    return m.astype(np.uint8) * 255


def segment_ensemble(gray, mode="union"):
    a = segment(gray) > 0
    b = segment_canny(gray) > 0
    m = (a | b) if mode == "union" else (a & b)
    return m.astype(np.uint8) * 255


# ---------------- your original bilateral pipeline ----------------
@_memo
def segment_bilat(gray):
    den = cv2.bilateralFilter(gray, 7, 50, 7)
    r = frangi(den / 255.0, sigmas=range(1, 4), black_ridges=True)
    t = threshold_otsu(r)
    m = apply_hysteresis_threshold(r, 0.3 * t, 0.7 * t)
    m = remove_small_objects(closing(m, disk(2)), 50)
    return dilation(m, disk(1)).astype(np.uint8) * 255


@_memo
def canny_bilat(gray):
    den = cv2.bilateralFilter(gray, 7, 50, 7)
    edges = cv2.Canny(den, 50, 150)
    adap = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    m = (adap > 0) & dilation(edges > 0, disk(3))
    m = remove_small_objects(closing(m, disk(2)), 200)
    return dilation(m, disk(1)).astype(np.uint8) * 255


# ---------------- background mask (extension, applied BEFORE Stage 3) ----------------
@_memo
def background_mask(gray, fol_density=0.10, fol_win=41, sky_std=2.0, sky_win=9,
                    min_frac=0.01, sky_min_frac=0.04, grow=12, max_frac=0.6,
                    fol_border_only=True, sky_solidity=0.90, sky_bright_pct=75):
    """True where the pixel is NOT aircraft surface: foliage (dense edges), sky (smooth + bright, touching the border),
    grown by `grow` px so the wing-vs-sky silhouette edge is removed too. Returns all-False if it would remove > max_frac."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    edges = cv2.Canny(g, 40, 100) > 0
    foliage = cv2.blur(edges.astype(np.float32), (fol_win, fol_win)) > fol_density
    f = gray.astype(np.float32); m = cv2.blur(f, (sky_win, sky_win))
    s = np.sqrt(np.maximum(cv2.blur(f * f, (sky_win, sky_win)) - m * m, 0))
    smooth = ((s < sky_std) & (m > np.percentile(gray, sky_bright_pct))).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    H, W = gray.shape; sky = np.zeros((H, W), bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(smooth, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not ((x == 0 or y == 0 or x + w >= W or y + h >= H) and a > sky_min_frac * H * W):
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(comp); cv2.drawContours(filled, cnts, -1, 1, -1)
        if a / max(int(filled.sum()), 1) >= sky_solidity:     # real sky is one clean patch; bright paint is full of holes
            sky |= comp > 0
    fol = cv2.morphologyEx(foliage.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fol, connectivity=8)
    keep = np.zeros((H, W), bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touches = x == 0 or y == 0 or x + w >= W or y + h >= H
        if a > min_frac * H * W and (touches or not fol_border_only):   # textured damage/paint-peel on the metal is usually an interior blob
            keep |= lab == i
    bg = cv2.dilate((keep | sky).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)) > 0
    return np.zeros_like(bg) if bg.mean() > max_frac else bg


def with_roi(fn):
    return lambda g: (((fn(g) > 0) & ~background_mask(g)).astype(np.uint8) * 255)


METHODS = {
    "frangi": segment,
    "canny": segment_canny,
    "union": lambda g: segment_ensemble(g, "union"),
    "frangi_bilat": segment_bilat,
    "canny_bilat": canny_bilat,
    "frangi+roi": with_roi(segment),
    "canny+roi": with_roi(segment_canny),
    "union+roi": with_roi(lambda g: segment_ensemble(g, "union")),
}
# run when --methods is not given (the bilateral originals are opt-in: --methods frangi_bilat canny_bilat ...)
DEFAULT_METHODS = ["frangi", "canny", "union", "frangi+roi", "canny+roi", "union+roi"]