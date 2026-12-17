"""Weighted boxes fusion (WBF) instead of max fusion, on validation.

WBF averages the coordinates and scores of overlapping boxes. Tested for YOLO26s-TTA with
RF-DETR-M (as in the paper's validation table) and with RF-DETR-L, weights 1:1, 2:1, 1:2,
IoU 0.55, against the zero-parameter max fusion. CPU only, from preds/val_preds.pkl.
Paper result: WBF was never best (1:1 with RF-DETR-M: all-class 0.715, crack 0.673, against
max fusion 0.719 / 0.674).

Run (from detection/):  python ablations/wbf.py      needs: pip install ensemble-boxes
"""
import os, sys, warnings
import numpy as np
from ensemble_boxes import weighted_boxes_fusion

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import evaluate as E

warnings.filterwarnings("ignore")   # ensemble-boxes warns on every zero-area box

gts, P = E.load(HERE + "/preds/val_preds.pkl")
print("%-34s %6s %6s %6s %6s %6s %6s %6s" % ("val, VOC AP50", "all", "crack", "dent", "m-head", "paint", "scratch", "4cls"))
for a, b in [("yolo26s_tta", "rfdetr_m"), ("yolo26s_tta", "rfdetr_l")]:
    runs = [("max fusion " + a + " + " + b, E.fuse([P[a], P[b]]))]
    for wts in [[1, 1], [2, 1], [1, 2]]:
        fused = {}
        for s in gts:
            b1, s1, c1 = P[a][s]
            b2, s2, c2 = P[b][s]
            bw, sw, cw = weighted_boxes_fusion([np.clip(b1, 0, 1).tolist(), np.clip(b2, 0, 1).tolist()],
                                               [s1.tolist(), s2.tolist()], [c1.tolist(), c2.tolist()],
                                               weights=wts, iou_thr=0.55, skip_box_thr=0.001)
            fused[s] = (bw, sw, np.asarray(cw).astype(int))
        runs.append(("WBF %d:%d %s + %s" % (wts[0], wts[1], a, b), fused))
    for name, pr in runs:
        aps = [E.ap(E.match(gts, pr, c)) for c in range(5)]
        print("%-34s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f" % (name[:34], np.mean(aps), *aps, np.mean(aps[:4])))
    print()
