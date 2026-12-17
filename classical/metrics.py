"""Segmentation metrics for binary crack masks.

One definition, shared by every evaluation script (import this; never copy it).

Overlap (Dice, IoU) is reported strict, at tolerance 0.
Boundary metrics (precision, recall, F1) use a pixel tolerance: a predicted pixel
within `tolerance` px of the mask counts as correct, and a mask pixel within
`tolerance` px of a prediction counts as found. Precision and recall are measured
from opposite sides, so at tolerance > 0 F1 does NOT equal Dice -- that is correct,
not a bug.

clDice is the centreline (topology) score.
Empty-case convention: a 0/0 metric returns 1.0.
"""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def _binary(m):
    return np.asarray(m) != 0


def _disk(radius):
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def confusion(pred, gt, tolerance=0):
    # (tp, fp, fn); used by the overlap metrics only
    p, g = _binary(pred), _binary(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred {p.shape} vs gt {g.shape}")
    if tolerance <= 0:
        return int(np.sum(p & g)), int(np.sum(p & ~g)), int(np.sum(~p & g))
    se = _disk(tolerance)
    g_near = ndimage.binary_dilation(g, structure=se)
    p_near = ndimage.binary_dilation(p, structure=se)
    return int(np.sum(p & g_near)), int(np.sum(p & ~g_near)), int(np.sum(g & ~p_near))


def dice(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def iou(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    d = tp + fp + fn
    return 1.0 if d == 0 else tp / d


def precision(pred, gt, tolerance=0):
    # predicted pixels within tolerance of the mask, over all predicted pixels
    p, g = _binary(pred), _binary(gt)
    p_total = int(np.sum(p))
    if p_total == 0:
        return 1.0
    g_near = ndimage.binary_dilation(g, _disk(tolerance)) if tolerance > 0 else g
    return int(np.sum(p & g_near)) / p_total


def recall(pred, gt, tolerance=0):
    # mask pixels within tolerance of a prediction, over all mask pixels
    p, g = _binary(pred), _binary(gt)
    g_total = int(np.sum(g))
    if g_total == 0:
        return 1.0
    p_near = ndimage.binary_dilation(p, _disk(tolerance)) if tolerance > 0 else p
    return int(np.sum(g & p_near)) / g_total


def f1(pred, gt, tolerance=0):
    pr, rc = precision(pred, gt, tolerance), recall(pred, gt, tolerance)
    return 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)


def cldice(pred, gt):
    # skeletonise each mask, measure how much of each centreline lands in the other mask
    p, g = _binary(pred), _binary(gt)
    sp, sg = skeletonize(p), skeletonize(g)
    tprec = 1.0 if sp.sum() == 0 else float((sp & g).sum() / sp.sum())
    tsens = 1.0 if sg.sum() == 0 else float((sg & p).sum() / sg.sum())
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def evaluate(pred, gt, tolerance=2):
    # strict overlap + tolerant boundary metrics + clDice, in one dict
    return {
        "dice": dice(pred, gt, tolerance),
        "iou": iou(pred, gt, tolerance),
        "precision": precision(pred, gt, tolerance),
        "recall": recall(pred, gt, tolerance),
        "f1": f1(pred, gt, tolerance),
        "dice_strict": dice(pred, gt, 0),
        "iou_strict": iou(pred, gt, 0),
        "cldice": cldice(pred, gt),
    }


def evaluate_many(per_image):
    if not per_image:
        raise ValueError("no results to average")
    keys = list(per_image[0].keys())
    return {k: float(np.mean([r[k] for r in per_image])) for k in keys}