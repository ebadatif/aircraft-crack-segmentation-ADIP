"""Run every trained model on validation and test and save the predictions for evaluate.py.

For each split, saves preds/{val,test}_preds.pkl = (gts, P):
    gts[stem] = [[class, x1, y1, x2, y2], ...]            from the REPAIRED labels, normalised
    P[model][stem] = (boxes[N,4], scores[N], classes[N])   normalised x1 y1 x2 y2
Models (each skipped if its weights are missing):
    yolo26s       YOLO26s, no test-time augmentation
    yolo26s_tta   YOLO26s with ultralytics TTA (augment=True: flipped and rescaled copies)
    yolo26m_tta   YOLO26m with TTA
    rfdetr_m      RF-DETR-M
    rfdetr_l      RF-DETR-L
All at confidence >= 0.001 so the evaluator sees the whole precision-recall curve.
RF-DETR's class ids are checked: if no confident box has id 0, the ids are 1-based (the COCO
file has a supercategory at id 0) and are shifted down by one.

Run:  python dump_preds.py      (after prepare_data.py and train.py)
"""
import os, pickle
import numpy as np
from PIL import Image

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

DATA = "ihv2"
RUNS = "runs"
os.makedirs("preds", exist_ok=True)

yolo = None
yolo_m = None
rf = {}
if os.path.exists(RUNS + "/arm0_yolo26s/weights/best.pt"):
    from ultralytics import YOLO
    yolo = YOLO(RUNS + "/arm0_yolo26s/weights/best.pt")
if os.path.exists(RUNS + "/arm_yolo26m/weights/best.pt"):
    from ultralytics import YOLO
    yolo_m = YOLO(RUNS + "/arm_yolo26m/weights/best.pt")
if os.path.exists(RUNS + "/rfdetr_m/checkpoint_best_total.pth"):
    from rfdetr import RFDETRMedium
    rf["rfdetr_m"] = RFDETRMedium(pretrain_weights=RUNS + "/rfdetr_m/checkpoint_best_total.pth")
if os.path.exists(RUNS + "/rfdetr_l/checkpoint_best_total.pth"):
    from rfdetr import RFDETRLarge
    rf["rfdetr_l"] = RFDETRLarge(pretrain_weights=RUNS + "/rfdetr_l/checkpoint_best_total.pth")

for split, out in [("valid", "val"), ("test", "test")]:
    img_dir = DATA + "/" + split + "/images"
    lbl_dir = DATA + "/" + split + "/labels"
    gts = {}
    P = {}
    if yolo is not None:
        P["yolo26s"] = {}
        P["yolo26s_tta"] = {}
    if yolo_m is not None:
        P["yolo26m_tta"] = {}
    for key in rf:
        P[key] = {}

    for f in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(f)[0]
        ip = os.path.join(img_dir, f)
        g = []
        lp = os.path.join(lbl_dir, stem + ".txt")
        if os.path.exists(lp):
            for line in open(lp).read().strip().splitlines():
                v = [float(x) for x in line.split()]
                if len(v) == 5:
                    g.append([int(v[0]), v[1] - v[3] / 2, v[2] - v[4] / 2, v[1] + v[3] / 2, v[2] + v[4] / 2])
        gts[stem] = g

        if yolo is not None:
            r = yolo.predict(ip, conf=0.001, verbose=False)[0]
            P["yolo26s"][stem] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
            r = yolo.predict(ip, conf=0.001, augment=True, verbose=False)[0]
            P["yolo26s_tta"][stem] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
        if yolo_m is not None:
            r = yolo_m.predict(ip, conf=0.001, augment=True, verbose=False)[0]
            P["yolo26m_tta"][stem] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
        if rf:
            im = Image.open(ip).convert("RGB")
            w, h = im.size
            for key, model in rf.items():
                d = model.predict(im, threshold=0.001)
                if len(d):
                    b = d.xyxy.astype(float).copy()
                    b[:, [0, 2]] /= w
                    b[:, [1, 3]] /= h
                    P[key][stem] = (np.clip(b, 0, 1), np.array(d.confidence), np.array(d.class_id).astype(int))
                else:
                    P[key][stem] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

    for key in rf:
        ids = np.concatenate([P[key][s][2][P[key][s][1] > 0.3] for s in P[key]])
        if len(ids) and (ids == 0).sum() == 0:
            print(key, "class ids are 1-based; shifting down by one")
            P[key] = {s: (b, sc, cl - 1) for s, (b, sc, cl) in P[key].items()}

    pickle.dump((gts, P), open("preds/" + out + "_preds.pkl", "wb"))
    print(out, len(gts), "images, models:", list(P))
