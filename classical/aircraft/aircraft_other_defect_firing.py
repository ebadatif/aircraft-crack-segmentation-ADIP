"""How often the classical union+s3 pipeline fires inside boxes of the OTHER defect classes
(dent, missing-head, paint-off, scratch) on aircraft images that contain no crack.
Reads the burst re-split dataset from resplit.py; at most 40 boxes per class.

Run:  python3 aircraft_other_defect_firing.py
"""
import glob, os
import numpy as np, cv2
from aircraft_evaluation import METHODS

names = ["crack", "dent", "missing-head", "paint-off", "scratch"]
cap = 40
root = "yolo_resplit"
paths = sorted(glob.glob(root + "/*/images/*.jpg"))

frac = {1: [], 2: [], 3: [], 4: []}
fire = {1: [], 2: [], 3: [], 4: []}
done = {1: 0, 2: 0, 3: 0, 4: 0}

for ip in paths:
    lp = ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    if not os.path.exists(lp):
        continue
    boxes = []
    has_crack = False
    for line in open(lp):
        p = line.split()
        if not p:
            continue
        c = int(p[0])
        if c == 0:
            has_crack = True
        boxes.append((c, float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    if has_crack:
        continue
    want = set(c for c, *_ in boxes if c in frac and done[c] < cap)
    if not want:
        continue
    bgr = cv2.imread(ip)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 1024 / max(gray.shape)
    gray = cv2.resize(gray, (round(gray.shape[1] * s), round(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    pred = METHODS["union+s3"](gray) > 0
    for c, cx, cy, w, h in boxes:
        if c not in frac or done[c] >= cap:
            continue
        x1 = max(int((cx - w / 2) * W), 0); x2 = min(int((cx + w / 2) * W), W)
        y1 = max(int((cy - h / 2) * H), 0); y2 = min(int((cy + h / 2) * H), H)
        area = max((x2 - x1) * (y2 - y1), 1)
        inside = int(pred[y1:y2, x1:x2].sum())
        frac[c].append(inside / area)
        fire[c].append(1 if inside > 0 else 0)
        done[c] += 1
    if all(done[c] >= cap for c in frac):
        break

print("class          boxes   mean crack-px frac   fire rate")
for c in [1, 2, 3, 4]:
    n = len(frac[c])
    if n == 0:
        print(f"{names[c]:13}      0")
        continue
    print(f"{names[c]:13} {n:5d}   {np.mean(frac[c]):16.3f}   {100 * np.mean(fire[c]):6.1f}%")