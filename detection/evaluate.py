"""Shared evaluator for every detection model in this folder.

One script scores every model, so differences come from the models and not from
different evaluators (ultralytics and RF-DETR ship evaluators that handle images
differently, and ultralytics drops images whose label file mixes polygons and boxes).

Prediction files hold (gts, P):
    gts[stem] = [[class, x1, y1, x2, y2], ...]            boxes normalised to 0..1
    P[model][stem] = (boxes[N,4], scores[N], classes[N])   same box format
Class 0 is crack.

Matching (VOC rule): predictions of one class are taken in order of confidence
(>= 0.001); each is compared with the same-class ground-truth box it overlaps most;
it is a true positive if that IoU is >= 0.5 and the box is not already matched.
AP is the area under the monotone precision-recall curve: VOC all-point (mode="voc"),
or 101-point (mode="101": the curve sampled at recall 0, 0.01, ..., 1 and integrated
with the trapezoid rule, the convention ultralytics uses).
"""
import pickle
import numpy as np

NAMES = ["crack", "dent", "missing-head", "paint-off", "scratch"]
OLD_KEYS = {"yolo_tta": "yolo26s_tta", "rf_m": "rfdetr_m", "rf_l": "rfdetr_l"}
EMPTY = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))


def load(path):
    gts, P = pickle.load(open(path, "rb"))
    P = {OLD_KEYS.get(k, k): v for k, v in P.items()}
    return gts, P


def iou(box, boxes):
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def fuse(members, thr=0.55):
    # zero-parameter max fusion: pool every member's boxes, class-wise NMS, raw scores kept
    out = {}
    for s in members[0]:
        B = np.concatenate([np.asarray(m.get(s, EMPTY)[0], float).reshape(-1, 4) for m in members])
        S = np.concatenate([np.asarray(m.get(s, EMPTY)[1], float) for m in members])
        C = np.concatenate([np.asarray(m.get(s, EMPTY)[2]).astype(int) for m in members])
        keep = []
        for c in range(5):
            idx = np.where(C == c)[0]
            idx = idx[np.argsort(-S[idx], kind="stable")]
            while len(idx):
                i = idx[0]
                keep.append(i)
                idx = idx[1:][iou(B[i], B[idx[1:]]) < thr]
        keep = np.array(keep, dtype=int)
        out[s] = (B[keep], S[keep], C[keep])
    return out


def match(gts, preds, c):
    # every prediction of class c, sorted by confidence, with its TP flag and image index
    stems = sorted(gts)
    npos = np.array([sum(1 for g in gts[s] if int(g[0]) == c) for s in stems])
    scores = []
    tp = []
    img = []
    for i, s in enumerate(stems):
        g = np.array([g[1:] for g in gts[s] if int(g[0]) == c], float).reshape(-1, 4)
        b, sc, cl = preds.get(s, EMPTY)
        b = np.asarray(b, float).reshape(-1, 4)
        sc = np.asarray(sc, float)
        cl = np.asarray(cl).astype(int)
        keep = (cl == c) & (sc >= 0.001)
        b = b[keep]
        sc = sc[keep]
        order = np.argsort(-sc, kind="stable")
        used = np.zeros(len(g), bool)
        for j in order:
            hit = 0
            if len(g):
                ov = iou(b[j], g)
                k = int(ov.argmax())
                if ov[k] >= 0.5 and not used[k]:
                    used[k] = True
                    hit = 1
            scores.append(sc[j])
            tp.append(hit)
            img.append(i)
    scores = np.array(scores)
    order = np.argsort(-scores, kind="stable")
    return {"scores": scores[order], "tp": np.array(tp, float)[order], "img": np.array(img, int)[order], "npos": npos}


def ap(m, weights=None, mode="voc"):
    # weights = how many times each image counts (bootstrap); None = every image once
    w = np.ones(len(m["npos"])) if weights is None else weights
    npos = np.sum(w * m["npos"])
    if npos == 0:
        return float("nan")
    dw = w[m["img"]]
    tpc = np.cumsum(m["tp"] * dw)
    fpc = np.cumsum((1 - m["tp"]) * dw)
    rec = tpc / npos
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    if mode == "voc":
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def hits(gts, preds, c, conf=0.25):
    # per ground-truth box of class c: 1 if the model finds it at confidence >= conf
    out = []
    for s in sorted(gts):
        g = np.array([g[1:] for g in gts[s] if int(g[0]) == c], float).reshape(-1, 4)
        if len(g) == 0:
            continue
        hit = np.zeros(len(g), int)
        b, sc, cl = preds.get(s, EMPTY)
        b = np.asarray(b, float).reshape(-1, 4)
        sc = np.asarray(sc, float)
        cl = np.asarray(cl).astype(int)
        keep = (cl == c) & (sc >= conf)
        b = b[keep]
        sc = sc[keep]
        used = np.zeros(len(g), bool)
        for j in np.argsort(-sc, kind="stable"):
            ov = iou(b[j], g)
            k = int(ov.argmax())
            if ov[k] >= 0.5 and not used[k]:
                used[k] = True
                hit[k] = 1
        out.append(hit)
    return np.concatenate(out) if out else np.zeros(0, int)


def boot(ma, mb, n=1000, seed=0, mode="voc"):
    # paired bootstrap over images of AP(a) - AP(b): point, 95% interval, P(diff <= 0)
    rng = np.random.default_rng(seed)
    k = len(ma["npos"])
    point = ap(ma, mode=mode) - ap(mb, mode=mode)
    d = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        d.append(ap(ma, w, mode) - ap(mb, w, mode))
    d = np.array(d)
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())
