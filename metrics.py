"""Segmentation metrics for binary crack masks.

Every function takes two masks (predicted, ground-truth). Any non-zero pixel is
treated as foreground (crack), so 0/255 PNG masks and 0/1 arrays both work.

Empty-case convention: when a metric would be 0/0 it returns 1.0 (two empty masks
agree perfectly; nothing predicted and nothing to find is "correct").

`tolerance` (pixels): thin cracks are penalised harshly by strict pixel overlap
(a 1-px offset, or a thin prediction vs a thick annotation band, zeroes the match
even when the crack is found). With tolerance > 0, a predicted pixel within
`tolerance` px of a GT pixel counts as correct, and a GT pixel within `tolerance`
px of a prediction counts as found. This is standard in crack-segmentation papers.
Always report strict (tolerance=0) alongside tolerant numbers.
"""

import numpy as np
from scipy import ndimage


def _binary(m):
    return np.asarray(m) != 0


def _disk(radius):
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def confusion(pred, gt, tolerance=0):
    """Return (tp, fp, fn) pixel counts.

    tolerance=0 is exact overlap. tolerance>0 forgives offsets up to that many px:
    tp/fp are judged from the prediction side against a dilated GT, fn from the GT
    side against a dilated prediction.
    """
    p, g = _binary(pred), _binary(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred {p.shape} vs gt {g.shape}")

    if tolerance <= 0:
        tp = int(np.sum(p & g))
        fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g))
        return tp, fp, fn

    se = _disk(tolerance)
    g_near = ndimage.binary_dilation(g, structure=se)
    p_near = ndimage.binary_dilation(p, structure=se)
    tp = int(np.sum(p & g_near))      # predicted pixels close to some GT
    fp = int(np.sum(p & ~g_near))     # predicted pixels far from any GT
    fn = int(np.sum(g & ~p_near))     # GT pixels with no prediction nearby
    return tp, fp, fn


def dice(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else 2 * tp / denom


def iou(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    denom = tp + fp + fn
    return 1.0 if denom == 0 else tp / denom


def precision(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    return 1.0 if tp + fp == 0 else tp / (tp + fp)


def recall(pred, gt, tolerance=0):
    tp, fp, fn = confusion(pred, gt, tolerance)
    return 1.0 if tp + fn == 0 else tp / (tp + fn)


def f1(pred, gt, tolerance=0):
    p, r = precision(pred, gt, tolerance), recall(pred, gt, tolerance)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def evaluate(pred, gt, tolerance=0):
    """All five metrics for one image, as a dict."""
    return {
        "dice": dice(pred, gt, tolerance),
        "iou": iou(pred, gt, tolerance),
        "precision": precision(pred, gt, tolerance),
        "recall": recall(pred, gt, tolerance),
        "f1": f1(pred, gt, tolerance),
    }


def evaluate_many(per_image):
    """Mean of each metric over a list of evaluate() dicts."""
    if not per_image:
        raise ValueError("no results to average")
    keys = ["dice", "iou", "precision", "recall", "f1"]
    return {k: float(np.mean([r[k] for r in per_image])) for k in keys}