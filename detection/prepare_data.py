"""Get Innovation Hangar v2 and prepare it exactly as the paper used it.

Innovation Hangar v2 (Roboflow Universe, CC BY 4.0), 5 classes: crack, dent, missing-head,
paint-off, scratch. Standard split: 3217 train / 642 valid / 429 test images.
https://universe.roboflow.com/innovation-hangar/innovation-hangar-v2/dataset/1

Makes:
  innovation_hangar_v2/   the download, untouched          -> data_original.yaml
  ihv2/                   label-repaired copy              -> data_repaired.yaml
  ihv2_coco/              COCO json of ihv2/ for RF-DETR

Label repair (paper, Section "Label repair"):
  1. 298 label files mix polygon rows (> 5 numbers) with box rows; ultralytics silently drops
     such images (63 of them). Every polygon becomes its tightest enclosing box (all splits).
  2. Train only: a box is dropped when another box of the same class overlaps it with
     IoU > 0.6 (the conversion created near-duplicates; 19 boxes). Validation and test labels
     only get step 1, so the evaluation images stay identical to the baseline's.
YOLO26s (Arm 0), the tuning runs and the cue-stack arm used the ORIGINAL labels;
RF-DETR and YOLO26m used the REPAIRED labels; all evaluation uses the repaired val/test labels.

Run:  ROBOFLOW_API_KEY=your_key  python prepare_data.py
      (skips the download if innovation_hangar_v2/ already exists)
"""
import os, glob, shutil, json
from PIL import Image

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

SRC = os.path.abspath("innovation_hangar_v2")
DST = os.path.abspath("ihv2")
COCO = os.path.abspath("ihv2_coco")
NAMES = ["crack", "dent", "missing-head", "paint-off", "scratch"]
EXPECTED = {"train": 3217, "valid": 642, "test": 429}

if not os.path.isdir(SRC):
    from roboflow import Roboflow
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    rf.workspace("innovation-hangar").project("innovation-hangar-v2").version(1).download("yolov8", location=SRC)

for split in ["train", "valid", "test"]:
    n = len(glob.glob(SRC + "/" + split + "/images/*"))
    print(split, "images:", n, "(expected", EXPECTED[split], ")")

for name, root in [("data_original.yaml", SRC), ("data_repaired.yaml", DST)]:
    text = "path: " + root + "\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 5\n"
    text += "names: ['crack','dent','missing-head','paint-off','scratch']\n"
    open(name, "w").write(text)
    print("wrote", name)

for split in ["train", "valid", "test"]:
    shutil.copytree(SRC + "/" + split, DST + "/" + split, dirs_exist_ok=True)
for c in glob.glob(DST + "/**/*.cache", recursive=True):
    os.remove(c)

fixed = 0
for lp in glob.glob(DST + "/*/labels/*.txt"):
    out = []
    changed = False
    for line in open(lp).read().strip().splitlines():
        v = line.split()
        if len(v) > 5:
            xs = [float(a) for a in v[1::2]]
            ys = [float(a) for a in v[2::2]]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            out.append("%s %.6f %.6f %.6f %.6f" % (v[0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            changed = True
        elif len(v) == 5:
            out.append(line)
    if changed:
        open(lp, "w").write("\n".join(out) + "\n")
        fixed += 1
print("label files with polygon rows converted:", fixed)

for split in ["train", "valid", "test"]:
    removed = 0
    for lp in glob.glob(DST + "/" + split + "/labels/*.txt"):
        rows = [l.split() for l in open(lp).read().strip().splitlines() if len(l.split()) == 5]
        keep = []
        for r in rows:
            x, y, w, h = [float(a) for a in r[1:]]
            dup = False
            for k in keep:
                if k[0] != r[0]:
                    continue
                kx, ky, kw, kh = [float(t) for t in k[1:]]
                iw = max(0, min(x + w / 2, kx + kw / 2) - max(x - w / 2, kx - kw / 2))
                ih = max(0, min(y + h / 2, ky + kh / 2) - max(y - h / 2, ky - kh / 2))
                inter = iw * ih
                union = w * h + kw * kh - inter
                if union > 0 and inter / union > 0.6:
                    dup = True
            if not dup:
                keep.append(r)
        if len(keep) < len(rows):
            removed += len(rows) - len(keep)
            if split == "train":
                open(lp, "w").write("\n".join(" ".join(r) for r in keep) + "\n")
    print(split, "near-duplicate boxes:", removed, "(removed)" if split == "train" else "(counted only, not changed)")

cats = [{"id": 0, "name": "aircraft-defects", "supercategory": "none"}]
cats += [{"id": i + 1, "name": n, "supercategory": "aircraft-defects"} for i, n in enumerate(NAMES)]
for split in ["train", "valid", "test"]:
    out_dir = COCO + "/" + split
    os.makedirs(out_dir, exist_ok=True)
    images = []
    anns = []
    aid = 0
    for iid, f in enumerate(sorted(os.listdir(DST + "/" + split + "/images"))):
        ip = DST + "/" + split + "/images/" + f
        shutil.copy(ip, out_dir + "/" + f)
        w, h = Image.open(ip).size
        images.append({"id": iid, "file_name": f, "width": w, "height": h})
        lp = DST + "/" + split + "/labels/" + os.path.splitext(f)[0] + ".txt"
        if os.path.exists(lp):
            for line in open(lp).read().strip().splitlines():
                v = line.split()
                if len(v) != 5:
                    continue
                c = int(v[0])
                x, y, bw, bh = [float(a) for a in v[1:]]
                anns.append({"id": aid, "image_id": iid, "category_id": c + 1,
                             "bbox": [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h],
                             "area": bw * w * bh * h, "iscrowd": 0})
                aid += 1
    json.dump({"info": {}, "licenses": [], "images": images, "annotations": anns, "categories": cats},
              open(out_dir + "/_annotations.coco.json", "w"))
    print("COCO", split, len(images), "images", len(anns), "boxes")
