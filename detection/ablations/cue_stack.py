"""Cue-stack arm: replace the RGB input of YOLO26s with three classical channels.

Each image becomes [grayscale, Frangi ridge response, Canny edges] saved as a 3-channel PNG,
labels copied unchanged (original labels, as in the paper), and YOLO26s is retrained with the
Arm 0 recipe (150 epochs, imgsz 640, batch 16, seed 0, patience 30).
Paper result (ultralytics validation, 631 images, against Arm 0 on the same split): crack AP50
drops 0.731 -> 0.688 (-0.043), and dent, missing-head and paint-off also drop; all-class mAP50
rises 0.692 -> 0.707 only through scratch (0.549 -> 0.723, 16 boxes).

Run (from detection/):  python ablations/cue_stack.py
Needs: innovation_hangar_v2/ (prepare_data.py), a GPU, pip install ultralytics scikit-image opencv-python
"""
import glob, os, shutil
import numpy as np
import cv2
from skimage.filters import frangi
from skimage.feature import canny
from skimage.io import imread
from skimage.color import rgb2gray
from ultralytics import YOLO

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # paths below are relative to detection/

SRC = "innovation_hangar_v2"
OUT = os.path.abspath("ihv2_cue")

for split in ["train", "valid", "test"]:
    os.makedirs(OUT + "/" + split + "/images", exist_ok=True)
    os.makedirs(OUT + "/" + split + "/labels", exist_ok=True)
    n = 0
    for ip in glob.glob(SRC + "/" + split + "/images/*.jpg"):
        im = imread(ip)
        g = rgb2gray(im) if im.ndim == 3 else im / 255.0
        fr = frangi(g, sigmas=[1, 2, 3], black_ridges=True)
        cn = canny(g, sigma=2.0).astype(float)
        stack = [(255 * g).astype(np.uint8), (255 * fr / (fr.max() + 1e-9)).astype(np.uint8), (255 * cn).astype(np.uint8)]
        stem = os.path.splitext(os.path.basename(ip))[0]
        cv2.imwrite(OUT + "/" + split + "/images/" + stem + ".png", cv2.merge(stack))
        lp = SRC + "/" + split + "/labels/" + stem + ".txt"
        if os.path.exists(lp):
            shutil.copy(lp, OUT + "/" + split + "/labels/" + stem + ".txt")
        n += 1
    print(split, n, "cue-stack images")

text = "path: " + OUT + "\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 5\n"
text += "names: ['crack','dent','missing-head','paint-off','scratch']\n"
open(OUT + "/data_cue.yaml", "w").write(text)

model = YOLO("yolo26s.pt")
model.train(data=OUT + "/data_cue.yaml", epochs=150, imgsz=640, batch=16, seed=0, patience=30,
            project="runs", name="arm_cue")
