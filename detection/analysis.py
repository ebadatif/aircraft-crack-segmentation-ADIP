"""Why does fusion help? Error diversity between detectors, on the saved predictions.

All on CPU from preds/*.pkl, crack class unless stated. Single models are scored raw;
fusions are zero-parameter max fusion (evaluate.fuse).

 1. Per pair of detectors: fusion gain over the better member, and how differently the two
    fail on crack boxes (found / missed at confidence >= 0.25): disagreement rate,
    Yule's Q, correlation of the hit vectors.
 2. Across the 9 pairs: Spearman correlation of gain with each diversity measure.
 3. Out of sample: leave-one-pair-out, and a line fitted on validation pairs only used to
    predict the test pairs.
 4. Held-out check: the 3 YOLO26m pairs (validation) were not used above; predict their
    gain from the 9-pair line and compare.
 5. Multi-member fusion on test: every 2-, 3- and 4-member subset.
 6. Fusion operator: NMS IoU sweep and Gaussian soft-NMS for the final pair (test).
 7. Clutter: crack AP50 in tertiles of a clutter proxy (non-crack detections >= 0.25 on
    the image), with a paired bootstrap of fusion minus its CNN member.
 8. All five classes: gain vs disagreement over every pair x class with >= 10 boxes.

Run:  python analysis.py
"""
import os
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr, pearsonr
import evaluate as E

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

gv, Pv = E.load("preds/val_preds.pkl")
gt, Pt = E.load("preds/test_preds.pkl")
data = {"val": (gv, Pv), "test": (gt, Pt)}
CRACK = 0

PAIRS = [("val", "yolo26s_tta", "rfdetr_l", "CNN x transformer"),
         ("val", "yolo26s_tta", "rfdetr_m", "CNN x transformer"),
         ("val", "rfdetr_m", "rfdetr_l", "transformer x transformer"),
         ("test", "yolo26s_tta", "rfdetr_l", "CNN x transformer"),
         ("test", "yolo26s_tta", "rfdetr_m", "CNN x transformer"),
         ("test", "yolo26s", "rfdetr_l", "CNN x transformer"),
         ("test", "yolo26s", "rfdetr_m", "CNN x transformer"),
         ("test", "rfdetr_m", "rfdetr_l", "transformer x transformer"),
         ("test", "yolo26s", "yolo26s_tta", "CNN x same CNN + TTA")]
HELD_OUT = [("val", "yolo26m_tta", "rfdetr_l", "CNN x transformer"),
            ("val", "yolo26m_tta", "rfdetr_m", "CNN x transformer"),
            ("val", "yolo26s_tta", "yolo26m_tta", "CNN x CNN (bigger)")]

print("### 1. fusion gain vs error diversity, per pair (crack AP50, VOC)")
rows = []
for split, a, b, kind in PAIRS + HELD_OUT:
    g, P = data[split]
    ap_a = E.ap(E.match(g, P[a], CRACK))
    ap_b = E.ap(E.match(g, P[b], CRACK))
    ap_f = E.ap(E.match(g, E.fuse([P[a], P[b]]), CRACK))
    ha = E.hits(g, P[a], CRACK)
    hb = E.hits(g, P[b], CRACK)
    n11 = int(((ha == 1) & (hb == 1)).sum())
    n00 = int(((ha == 0) & (hb == 0)).sum())
    n10 = int(((ha == 1) & (hb == 0)).sum())
    n01 = int(((ha == 0) & (hb == 1)).sum())
    dis = (n10 + n01) / len(ha)
    q = (n11 * n00 - n01 * n10) / max(n11 * n00 + n01 * n10, 1)
    r = np.corrcoef(ha, hb)[0, 1]
    gain = ap_f - max(ap_a, ap_b)
    rows.append((split, a, b, kind, gain, dis, q, r))
    tag = " (held out)" if (split, a, b, kind) in HELD_OUT else ""
    print("  %-4s %-12s x %-12s %-26s A=%.3f B=%.3f fused=%.3f gain=%+.3f | disagree=%.3f Q=%.3f r=%.3f both-miss=%.3f%s" % (
        split, a, b, kind, ap_a, ap_b, ap_f, gain, dis, q, r, n00 / len(ha), tag))

main = rows[:len(PAIRS)]
held = rows[len(PAIRS):]
G = np.array([x[4] for x in main])
D = np.array([x[5] for x in main])
Q = np.array([x[6] for x in main])
R = np.array([x[7] for x in main])
SP = np.array([x[0] for x in main])

print("\n### 2. across the %d pairs (Spearman)" % len(main))
print("  gain vs disagreement: rho=%+.3f p=%.4f" % spearmanr(G, D))
print("  gain vs Yule's Q    : rho=%+.3f p=%.4f" % spearmanr(G, Q))
print("  gain vs correlation : rho=%+.3f p=%.4f" % spearmanr(G, R))

print("\n### 3. does the line predict pairs it was not fitted on?")
pred = np.zeros(len(G))
for i in range(len(G)):
    keep = np.arange(len(G)) != i
    s, c = np.polyfit(D[keep], G[keep], 1)
    pred[i] = s * D[i] + c
for i, x in enumerate(main):
    print("  LOO %-4s %-12s x %-12s actual=%+.3f predicted=%+.3f" % (x[0], x[1], x[2], G[i], pred[i]))
print("  leave-one-pair-out: Pearson(pred, actual)=%+.3f  mean abs error=%.3f" % (pearsonr(pred, G)[0], np.abs(pred - G).mean()))
s, c = np.polyfit(D[SP == "val"], G[SP == "val"], 1)
pt = s * D[SP == "test"] + c
print("  line fitted on the %d validation pairs: gain = %+.3f * disagreement %+.3f" % ((SP == "val").sum(), s, c))
print("  predicting the %d test pairs: Pearson=%+.3f  mean abs error=%.3f" % ((SP == "test").sum(), pearsonr(pt, G[SP == "test"])[0], np.abs(pt - G[SP == "test"]).mean()))

print("\n### 4. held-out YOLO26m pairs (never used above), predicted from the %d-pair line" % len(main))
s, c = np.polyfit(D, G, 1)
for x in held:
    print("  %-12s x %-12s disagree=%.3f predicted=%+.3f actual=%+.3f" % (x[1], x[2], x[5], s * x[5] + c, x[4]))
hp = np.array([s * x[5] + c for x in held])
ha_ = np.array([x[4] for x in held])
print("  mean abs error=%.3f | predicted and actual gain have the same sign in %d of %d" % (np.abs(hp - ha_).mean(), int((np.sign(hp) == np.sign(ha_)).sum()), len(held)))

print("\n### 5. multi-member fusion on test (gain over the best single member)")
models = ["yolo26s", "yolo26s_tta", "rfdetr_m", "rfdetr_l"]
single = {m: E.ap(E.match(gt, Pt[m], CRACK)) for m in models}
hv = {m: E.hits(gt, Pt[m], CRACK) for m in models}
res = []
for k in [2, 3, 4]:
    for combo in combinations(models, k):
        ap_f = E.ap(E.match(gt, E.fuse([Pt[m] for m in combo]), CRACK))
        md = np.mean([(hv[x] != hv[y]).mean() for x, y in combinations(combo, 2)])
        res.append((combo, ap_f, ap_f - max(single[m] for m in combo), md))
for combo, ap_f, gain, md in sorted(res, key=lambda x: -x[1]):
    print("  %-44s fused=%.3f gain=%+.3f mean disagreement=%.3f" % (" + ".join(combo), ap_f, gain, md))
print("  across %d subsets: Spearman(gain, mean disagreement) rho=%+.3f p=%.4f" % (len(res), *spearmanr([x[2] for x in res], [x[3] for x in res])))

print("\n### 6. fusion operator, final pair on test (yolo26s_tta + rfdetr_l)")
for thr in [0.40, 0.50, 0.55, 0.60, 0.70]:
    print("  max + class-wise NMS @ %.2f : %.3f" % (thr, E.ap(E.match(gt, E.fuse([Pt["yolo26s_tta"], Pt["rfdetr_l"]], thr), CRACK))))
soft = {}
for s_ in gt:
    B = np.concatenate([np.asarray(Pt[m][s_][0], float).reshape(-1, 4) for m in ["yolo26s_tta", "rfdetr_l"]])
    S = np.concatenate([np.asarray(Pt[m][s_][1], float) for m in ["yolo26s_tta", "rfdetr_l"]])
    C = np.concatenate([np.asarray(Pt[m][s_][2]).astype(int) for m in ["yolo26s_tta", "rfdetr_l"]])
    ob = []
    os_ = []
    oc = []
    for c_ in range(5):
        idx = list(np.where(C == c_)[0])
        sc = S.copy()
        while idx:
            i = max(idx, key=lambda t: sc[t])
            idx.remove(i)
            ob.append(B[i])
            os_.append(sc[i])
            oc.append(c_)
            if idx:
                ov = E.iou(B[i], B[idx])
                for t, j in enumerate(idx):
                    sc[j] *= np.exp(-(ov[t] ** 2) / 0.5)
    soft[s_] = (np.array(ob).reshape(-1, 4), np.array(os_), np.array(oc, dtype=int))
print("  max + Gaussian soft-NMS (sigma 0.5): %.3f" % E.ap(E.match(gt, soft, CRACK)))

print("\n### 7. clutter-stratified crack AP50 (tertiles of non-crack detections >= 0.25)")
for split, cnn, tr in [("test", "yolo26s_tta", "rfdetr_l"), ("val", "yolo26s_tta", "rfdetr_l")]:
    g, P = data[split]
    fused = E.fuse([P[cnn], P[tr]])
    stems = sorted(g)
    clutter = np.array([sum(int(((np.asarray(P[m][s_][2]).astype(int) != CRACK) & (np.asarray(P[m][s_][1]) >= 0.25)).sum()) for m in [cnn, tr]) for s_ in stems])
    q1, q2 = np.quantile(clutter, [1 / 3, 2 / 3])
    band = np.where(clutter <= q1, 0, np.where(clutter <= q2, 1, 2))
    print("  %s (cuts <= %.0f, <= %.0f non-crack detections)" % (split, q1, q2))
    for b_, name in [(0, "low"), (1, "medium"), (2, "high")]:
        sub = {stems[i]: g[stems[i]] for i in range(len(stems)) if band[i] == b_}
        ncr = sum(1 for s_ in sub for x in sub[s_] if int(x[0]) == CRACK)
        m_c = E.match(sub, P[cnn], CRACK)
        m_t = E.match(sub, P[tr], CRACK)
        m_f = E.match(sub, fused, CRACK)
        d, lo, hi, p = E.boot(m_f, m_c)
        print("    %-6s images=%3d cracks=%3d CNN=%.3f transformer=%.3f fused=%.3f | fused-CNN %+.3f [%+.3f, %+.3f]" % (
            name, len(sub), ncr, E.ap(m_c), E.ap(m_t), E.ap(m_f), d, lo, hi))

print("\n### 8. all five classes: gain vs disagreement over every pair x class with >= 10 boxes")
GG = []
DD = []
for split, a, b, kind in PAIRS:
    g, P = data[split]
    fused = E.fuse([P[a], P[b]])
    for c in range(5):
        ha = E.hits(g, P[a], c)
        hb = E.hits(g, P[b], c)
        if len(ha) < 10:
            continue
        GG.append(E.ap(E.match(g, fused, c)) - max(E.ap(E.match(g, P[a], c)), E.ap(E.match(g, P[b], c))))
        DD.append(float((ha != hb).mean()))
GG = np.array(GG)
DD = np.array(DD)
print("  %d points: Spearman rho=%+.3f p=%.4f" % (len(GG), *spearmanr(GG, DD)))
print("  mean gain when disagreement is above the median %+.3f, at or below %+.3f" % (GG[DD > np.median(DD)].mean(), GG[DD <= np.median(DD)].mean()))
