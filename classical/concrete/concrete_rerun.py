import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared metrics.py lives in classical/
import metrics
from concrete_evaluation import segment_frangi, segment_canny, pairs, load, TOL

test = pairs("test")
print("test pairs:", len(test))
fr = []
cn = []
inter = []
for i, (ip, lp) in enumerate(test):
    gray, gt = load(ip, lp)
    f = segment_frangi(gray) > 0
    c = segment_canny(gray) > 0
    fr.append(metrics.evaluate(f.astype(np.uint8) * 255, gt, TOL))
    cn.append(metrics.evaluate(c.astype(np.uint8) * 255, gt, TOL))
    inter.append(metrics.evaluate((f & c).astype(np.uint8) * 255, gt, TOL))
    if (i + 1) % 25 == 0:
        print(" ", i + 1, "/", len(test))

print("\nmethod        dice2  iou2  prec2  rec2  f1_2  diceS  clDice")
for name, lst in [("frangi", fr), ("canny", cn), ("intersection", inter)]:
    m = metrics.evaluate_many(lst)
    print(f"{name:13} {m['dice']:.3f} {m['iou']:.3f} {m['precision']:.3f} "
          f"{m['recall']:.3f} {m['f1']:.3f} {m['dice_strict']:.3f} {m['cldice']:.3f}")