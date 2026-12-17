"""Zero-shot open-vocabulary detectors on validation: OWLv2, Grounding DINO, YOLOE-26.

Each model gets one text prompt per class ("a crack in metal", "a dent in metal",
"a missing rivet", "peeling paint", "a scratch"), keeps its top 300 boxes per image, and is
scored with the shared evaluator. A localisation check then asks: does any of the top 100
boxes overlap each real defect with IoU >= 0.5, whatever its label?
Paper result: near-zero AP; boxes have the right size and Grounding DINO puts a box on 67%
of defects, so they localise but cannot name the defect.

Run (from detection/):  python ablations/zeroshot.py
Needs: ihv2/ (prepare_data.py), a GPU, pip install torch transformers ultralytics
"""
import os, sys, pickle
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import evaluate as E

gts, P = E.load(HERE + "/preds/val_preds.pkl")
img_dir = "ihv2/valid/images"
files = sorted(os.listdir(img_dir))
prompts = ["a crack in metal", "a dent in metal", "a missing rivet", "peeling paint", "a scratch"]
zs = {}

from transformers import Owlv2Processor, Owlv2ForObjectDetection
proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
owl = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to("cuda").eval()
zs["owlv2"] = {}
for f in files:
    stem = os.path.splitext(f)[0]
    im = Image.open(os.path.join(img_dir, f)).convert("RGB")
    w, h = im.size
    inputs = proc(text=[prompts], images=im, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = owl(**inputs)
    target = torch.tensor([[max(w, h), max(w, h)]]).to("cuda")   # OWLv2 pads the image to a square
    try:
        r = proc.post_process_grounded_object_detection(outputs=out, target_sizes=target, threshold=0.001)[0]
    except Exception:
        r = proc.post_process_object_detection(outputs=out, target_sizes=target, threshold=0.001)[0]
    b = r["boxes"].cpu().numpy().astype(float).reshape(-1, 4)
    sc = r["scores"].cpu().numpy()
    lb = r["labels"].cpu().numpy().astype(int)
    o = np.argsort(-sc)[:300]
    b = b[o]
    if len(b):
        b[:, [0, 2]] /= w
        b[:, [1, 3]] /= h
    zs["owlv2"][stem] = (np.clip(b, 0, 1), sc[o], lb[o])
print("owlv2 done")

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to("cuda").eval()
text = "a crack in metal. a dent in metal. a missing rivet. peeling paint. a scratch."
keys = ["crack", "dent", "rivet", "paint", "scratch"]
zs["grounding_dino"] = {}
for f in files:
    stem = os.path.splitext(f)[0]
    im = Image.open(os.path.join(img_dir, f)).convert("RGB")
    w, h = im.size
    inputs = gp(images=im, text=text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = gd(**inputs)
    try:
        r = gp.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.01, text_threshold=0.01, target_sizes=[(h, w)])[0]
    except Exception:
        r = gp.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=0.01, text_threshold=0.01, target_sizes=[(h, w)])[0]
    labs = r["text_labels"] if "text_labels" in r else r["labels"]
    b = r["boxes"].cpu().numpy().astype(float).reshape(-1, 4)
    sc = r["scores"].cpu().numpy()
    cl = []
    ok = []
    for i, t in enumerate(labs):
        found = [k for k, kw in enumerate(keys) if kw in str(t)]
        if found:
            cl.append(found[0])
            ok.append(i)
    b = b[ok]
    sc = sc[ok]
    cl = np.array(cl, dtype=int)
    o = np.argsort(-sc)[:300]
    b = b[o]
    if len(b):
        b[:, [0, 2]] /= w
        b[:, [1, 3]] /= h
    zs["grounding_dino"][stem] = (np.clip(b, 0, 1).reshape(-1, 4), sc[o], cl[o])
print("grounding dino done")

from ultralytics import YOLOE
ye = YOLOE("yoloe-26l-seg.pt")
try:
    ye.set_classes(prompts, ye.get_text_pe(prompts))
except Exception:
    ye.set_classes(prompts)
zs["yoloe26"] = {}
for f in files:
    stem = os.path.splitext(f)[0]
    r = ye.predict(os.path.join(img_dir, f), conf=0.001, verbose=False)[0]
    zs["yoloe26"][stem] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
print("yoloe-26 done")

pickle.dump(zs, open(HERE + "/preds/zeroshot_val_preds.pkl", "wb"))

fusion = E.fuse([P["yolo26s_tta"], P["rfdetr_l"]])
print("\n%-16s %8s %9s | %s" % ("val", "VOC all", "VOC crack", "localisation (top-100 boxes, any label)"))
for name, pr in list(zs.items()) + [("fusion (final)", fusion)]:
    aps = [E.ap(E.match(gts, pr, c)) for c in range(5)]
    best_ious = []
    sizes = []
    for s in gts:
        b, sc, cl = pr[s]
        bb = np.array(b).reshape(-1, 4)[np.argsort(-np.array(sc))[:100]]
        if len(bb):
            sizes += list(np.sqrt(np.clip((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]), 0, None)))
        for g in gts[s]:
            best_ious.append(E.iou(np.array(g[1:]), bb).max() if len(bb) else 0)
    best_ious = np.array(best_ious)
    print("%-16s %8.3f %9.3f | defects hit %.3f, median best IoU %.3f, median box size %.3f" % (
        name, np.mean(aps), aps[0], (best_ious >= 0.5).mean(), np.median(best_ious), np.median(sizes)))
print("real defects: median box size %.3f" % np.median([np.sqrt((g[3] - g[1]) * (g[4] - g[2])) for s in gts for g in gts[s]]))
