"""Probabilistic fusion (ProbEn) and Kalman-style box fusion, on validation.

Pair: YOLO26s-TTA + RF-DETR-M (the pair used in the paper). CPU only, from preds/val_preds.pkl.
Validation images are split into 2 folds (seed 0). For each fold, fitted on the other fold:
  - Platt calibration per model: p = sigmoid(a * logit(score) + b), fitted on TP/FP labels
  - box-error variance per model and class (mean squared, size-normalised edge error of TPs)
Then boxes of the two models are paired (same class, IoU >= 0.55, greedy by confidence) and
  max_calibrated    keeps the more confident box, with the calibrated score
  proben_avgbox     score = p1*p2 / (p1*p2 + (1-p1)*(1-p2)), box = confidence-weighted average
  proben_kalmanbox  same score, box = inverse-variance (Kalman-style) average
Unpaired boxes are kept with their calibrated score; class-wise NMS @ 0.55 at the end.
Note: the score rule is the two-class product with a uniform prior (no class-prior division).
Paper result: ProbEn lowers all-class AP50 0.719 -> 0.671 (crack 0.674 -> 0.648); Kalman 0.670.

Run (from detection/):  python ablations/proben.py      needs: pip install scikit-learn
"""
import os, sys, random
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import evaluate as E

gts, P = E.load(HERE + "/preds/val_preds.pkl")
models = {"yolo_tta": P["yolo26s_tta"], "rfdetr": P["rfdetr_m"]}
stems = sorted(gts)
order = stems[:]
random.seed(0)
random.shuffle(order)
fold = {s: i % 2 for i, s in enumerate(order)}

info = {}
for mname in models:
    info[mname] = {}
    for s in stems:
        b, sc, cl = models[mname][s]
        b = np.array(b, dtype=float).reshape(-1, 4)
        sc = np.array(sc, dtype=float)
        cl = np.array(cl).astype(int)
        tp = np.zeros(len(sc))
        err = np.full(len(sc), np.nan)
        for c in range(5):
            g = np.array([x[1:] for x in gts[s] if x[0] == c], dtype=float).reshape(-1, 4)
            used = np.zeros(len(g), bool)
            idxs = np.where(cl == c)[0]
            idxs = idxs[np.argsort(-sc[idxs])]
            for i in idxs:
                if len(g) == 0:
                    break
                iou = E.iou(b[i], g)
                iou[used] = 0
                j = np.argmax(iou)
                if iou[j] >= 0.5:
                    used[j] = True
                    tp[i] = 1
                    gw = max(g[j, 2] - g[j, 0], 1e-6)
                    gh = max(g[j, 3] - g[j, 1], 1e-6)
                    err[i] = np.mean([((b[i, 0] - g[j, 0]) / gw) ** 2, ((b[i, 2] - g[j, 2]) / gw) ** 2,
                                      ((b[i, 1] - g[j, 1]) / gh) ** 2, ((b[i, 3] - g[j, 3]) / gh) ** 2])
        info[mname][s] = (b, sc, cl, tp, err)

variants = ["max_calibrated", "proben_avgbox", "proben_kalmanbox"]
preds = {v: {} for v in variants}
for k in [0, 1]:
    fit_stems = [s for s in stems if fold[s] != k]
    app_stems = [s for s in stems if fold[s] == k]
    cal = {}
    var = {}
    for mname in models:
        x = np.clip(np.concatenate([info[mname][s][1] for s in fit_stems]), 1e-6, 1 - 1e-6)
        y = np.concatenate([info[mname][s][3] for s in fit_stems])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(x / (1 - x)).reshape(-1, 1), y)
        cal[mname] = (lr.coef_[0][0], lr.intercept_[0])
        pooled = np.nanmean(np.concatenate([info[mname][s][4] for s in fit_stems]))
        for c in range(5):
            e = np.concatenate([info[mname][s][4][info[mname][s][2] == c] for s in fit_stems])
            e = e[~np.isnan(e)]
            var[(mname, c)] = np.mean(e) if len(e) >= 10 else pooled
    print("fold", k, "| Platt (a, b):", {m: (round(float(cal[m][0]), 3), round(float(cal[m][1]), 3)) for m in cal})
    print("       crack box-error variance:", {m: round(float(var[(m, 0)]), 4) for m in models})

    for s in app_stems:
        b1, s1, c1 = info["yolo_tta"][s][:3]
        b2, s2, c2 = info["rfdetr"][s][:3]
        x1 = np.clip(s1, 1e-6, 1 - 1e-6)
        x2 = np.clip(s2, 1e-6, 1 - 1e-6)
        p1 = 1 / (1 + np.exp(-(cal["yolo_tta"][0] * np.log(x1 / (1 - x1)) + cal["yolo_tta"][1])))
        p2 = 1 / (1 + np.exp(-(cal["rfdetr"][0] * np.log(x2 / (1 - x2)) + cal["rfdetr"][1])))
        out = {v: ([], [], []) for v in variants}
        for c in range(5):
            i1 = np.where(c1 == c)[0]
            i1 = i1[np.argsort(-p1[i1])]
            i2 = np.where(c2 == c)[0]
            taken = np.zeros(len(i2), bool)
            for i in i1:
                j = -1
                if len(i2):
                    iou = E.iou(b1[i], b2[i2])
                    iou[taken] = 0
                    if iou.max() >= 0.55:
                        jj = np.argmax(iou)
                        taken[jj] = True
                        j = i2[jj]
                if j == -1:
                    for v in variants:
                        out[v][0].append(b1[i])
                        out[v][1].append(p1[i])
                        out[v][2].append(c)
                else:
                    pa = p1[i]
                    pb = p2[j]
                    out["max_calibrated"][0].append(b1[i] if pa >= pb else b2[j])
                    out["max_calibrated"][1].append(max(pa, pb))
                    out["max_calibrated"][2].append(c)
                    pf = pa * pb / (pa * pb + (1 - pa) * (1 - pb))
                    out["proben_avgbox"][0].append((pa * b1[i] + pb * b2[j]) / (pa + pb))
                    out["proben_avgbox"][1].append(pf)
                    out["proben_avgbox"][2].append(c)
                    w1 = 1 / var[("yolo_tta", c)]
                    w2 = 1 / var[("rfdetr", c)]
                    out["proben_kalmanbox"][0].append((w1 * b1[i] + w2 * b2[j]) / (w1 + w2))
                    out["proben_kalmanbox"][1].append(pf)
                    out["proben_kalmanbox"][2].append(c)
            for jj in range(len(i2)):
                if not taken[jj]:
                    for v in variants:
                        out[v][0].append(b2[i2[jj]])
                        out[v][1].append(p2[i2[jj]])
                        out[v][2].append(c)
        for v in variants:
            preds[v][s] = E.fuse([{s: (np.array(out[v][0]).reshape(-1, 4), np.array(out[v][1]), np.array(out[v][2]))}])[s]

preds["max_fusion_raw"] = E.fuse([P["yolo26s_tta"], P["rfdetr_m"]])
print("\n%-18s %6s %6s %6s %6s %6s %6s %6s" % ("val, VOC AP50", "all", "crack", "dent", "m-head", "paint", "scratch", "4cls"))
for v in ["max_fusion_raw"] + variants:
    aps = [E.ap(E.match(gts, preds[v], c)) for c in range(5)]
    print("%-18s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f" % (v, np.mean(aps), *aps, np.mean(aps[:4])))
