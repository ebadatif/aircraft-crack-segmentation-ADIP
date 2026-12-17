"""Classical cues as a post-hoc verifier for YOLO26s crack boxes (validation).

For every YOLO26s crack box, seven cue maps are computed on the image (Frangi ridge, Canny
edges, a 4-orientation Gabor bank, black-hat, phase congruency, and the union and intersection
of the normalised Frangi and Canny maps). A cue's evidence for a box is the 90th percentile of
the cue inside the box. ROC AUC measures how well the evidence separates true crack boxes
(IoU >= 0.5 with a ground-truth crack) from false ones, in the uncertain band
(confidence 0.05-0.25) where a verifier could change a decision.
Paper result: all seven cues AUC about 0.50 in the band.

Run (from detection/):  python ablations/cue_auc.py
Needs: ihv2/ (prepare_data.py), runs/arm0_yolo26s/weights/best.pt, a GPU for YOLO,
       pip install ultralytics scikit-image scikit-learn phasepack
"""
import glob, os
import numpy as np
from skimage.filters import frangi, gabor
from skimage.feature import canny
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.morphology import black_tophat, disk
from phasepack import phasecong
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # paths below are relative to detection/

DATA = "ihv2"
model = YOLO("runs/arm0_yolo26s/weights/best.pt")
cues = ["frangi", "canny", "gabor", "blackhat", "phasecong", "union", "inter"]
tp = {c: [] for c in cues}
fp = {c: [] for c in cues}

for ip in sorted(glob.glob(DATA + "/valid/images/*.jpg")):
    r = model.predict(ip, conf=0.001, iou=0.6, verbose=False)[0]
    h, w = r.orig_shape
    preds = [[float(v) for v in b.xyxy[0]] + [float(b.conf[0])] for b in r.boxes if int(b.cls[0]) == 0]
    gts = []
    lp = DATA + "/valid/labels/" + os.path.splitext(os.path.basename(ip))[0] + ".txt"
    if os.path.exists(lp):
        for line in open(lp):
            p = line.split()
            if len(p) == 5 and int(float(p[0])) == 0:
                xc, yc, bw, bh = [float(v) for v in p[1:]]
                gts.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    if not preds:
        continue

    im = imread(ip)
    g = rgb2gray(im) if im.ndim == 3 else im.astype(float) / 255.0
    fr = frangi(g, sigmas=[1, 2, 3], black_ridges=True)
    cn = canny(g, sigma=2.0).astype(float)
    gb = np.zeros_like(g)
    for th in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
        rr, ii = gabor(g, frequency=0.3, theta=th)
        gb = np.maximum(gb, np.sqrt(rr ** 2 + ii ** 2))
    bh_ = black_tophat(g, disk(5))
    try:
        pc = phasecong(g, nscale=4, norient=4)[0]
    except Exception:
        pc = np.zeros_like(g)
    frn = fr / (fr.max() + 1e-9)
    maps = {"frangi": fr, "canny": cn, "gabor": gb, "blackhat": bh_, "phasecong": pc,
            "union": np.maximum(frn, cn), "inter": np.minimum(frn, cn)}
    H, W = g.shape
    for p in preds:
        x1 = max(0, int(p[0]))
        y1 = max(0, int(p[1]))
        x2 = min(W, int(p[2]))
        y2 = min(H, int(p[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        best = 0.0
        for gt in gts:
            iw = max(0, min(p[2], gt[2]) - max(p[0], gt[0]))
            ih = max(0, min(p[3], gt[3]) - max(p[1], gt[1]))
            inter = iw * ih
            ua = (p[2] - p[0]) * (p[3] - p[1]) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - inter
            best = max(best, inter / ua if ua > 0 else 0)
        for c in cues:
            ev = float(np.percentile(maps[c][y1:y2, x1:x2], 90))
            (tp[c] if best >= 0.5 else fp[c]).append((p[4], ev))

print("uncertain band (confidence 0.05-0.25): ROC AUC of each cue, true vs false crack boxes")
for c in cues:
    lt = [e for cf, e in tp[c] if 0.05 <= cf < 0.25]
    lf = [e for cf, e in fp[c] if 0.05 <= cf < 0.25]
    if lt and lf:
        y = np.concatenate([np.ones(len(lt)), np.zeros(len(lf))])
        print("  %-10s AUC %.3f   (%d true, %d false boxes)" % (c, roc_auc_score(y, np.array(lt + lf)), len(lt), len(lf)))
