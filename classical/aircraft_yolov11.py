"""Train YOLOv11 on the burst-resplit aircraft dataset (all 5 classes, all images).

Trains from COCO-pretrained weights on train/, validates on val/, and reports detection
mAP on the held-out test/ split (the images with masks + their burst siblings). Images with
no label file are background negatives and are used automatically.

Run first:  python3 resplit_by_burst.py   (makes yolo_resplit/data.yaml)
Then:       python3 train_yolo11.py
Needs:      pip install ultralytics
"""
import csv, collections
from pathlib import Path
from ultralytics import YOLO

DATA   = "yolo_resplit/data.yaml"
WEIGHTS = "yolo11s.pt"      # yolo11n.pt is faster/smaller; yolo11s.pt a bit stronger
EPOCHS = 100
IMGSZ  = 640
BATCH  = 4
NAMES  = ["crack", "dent", "missing-head", "paint-off", "scratch"]


def class_balance():
    # count instances per class in the training split, so we can see if crack is a minority
    counts = collections.Counter()
    for lf in Path("yolo_resplit/train/labels").glob("*.txt"):
        for line in lf.read_text().split("\n"):
            if line.split():
                counts[int(float(line.split()[0]))] += 1
    total = sum(counts.values()) or 1
    print("train-split class balance:")
    for c in range(len(NAMES)):
        print(f"  {NAMES[c]:14s} {counts[c]:5d}  ({100*counts[c]/total:.1f}%)")
    if counts[0] / total < 0.15:
        print("  NOTE: crack < 15% — consider oversampling crack images or class weights.")


def main():
    class_balance()
    model = YOLO(WEIGHTS)
    model.train(data=DATA, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                patience=20, project="runs", name="aircraft_yolo11s")
    # detection metrics on the held-out test split
    m = model.val(split="test", project="runs", name="aircraft_yolo11s_test")
    print(f"\nTEST mAP50 = {m.box.map50:.3f}   mAP50-95 = {m.box.map:.3f}")
    print("per-class mAP50:")
    for i, c in enumerate(NAMES):
        try:
            print(f"  {c:14s} {m.box.maps[i]:.3f}")
        except Exception:
            pass


if __name__ == "__main__":
    main()