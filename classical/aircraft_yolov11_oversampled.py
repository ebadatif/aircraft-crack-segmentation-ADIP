#!/usr/bin/env python3
"""
aircraft_yolov11_oversampled.py

Trains YOLO11s on the crack-oversampled aircraft data, then evaluates the best
checkpoint on the held-out TEST split.

Identical to the clean baseline EXCEPT:
  - data points at data_oversampled.yaml  (crack images listed 4x in the train list)
  - epochs 150 + patience 20              (baseline was still improving at 100)
  - seed fixed, cache on
Everything else (imgsz 640, batch 4) is held equal so the baseline-vs-oversampled
comparison isolates the effect of oversampling and nothing else.

Run:
  python3 aircraft_yolov11_oversampled.py
"""
import os, glob, yaml
from collections import Counter
from ultralytics import YOLO

# ------------------------- config -----------------------------------------
DATA     = "yolo_resplit/data_oversampled.yaml"   # <- the only data change
WEIGHTS  = "yolo11s.pt"                            # COCO-pretrained
EPOCHS   = 150         # ceiling; patience stops early if it converges
PATIENCE = 20
IMGSZ    = 640
BATCH    = 4           # kept at 4 to match the baseline (clean ablation)
SEED     = 0
CACHE    = True        # RAM cache; if it errors at startup, set to False
PROJECT  = "runs"
NAME     = "aircraft_yolo11s_oversampled"
# --------------------------------------------------------------------------


def img_to_label(p):
    """ultralytics convention: last /images/ -> /labels/, ext -> .txt"""
    sa, sb = os.sep + "images" + os.sep, os.sep + "labels" + os.sep
    lp = sb.join(p.rsplit(sa, 1))
    return os.path.splitext(lp)[0] + ".txt"


def effective_class_balance(data_yaml):
    """Count the classes the model will ACTUALLY see per epoch (honours the
    oversampled list, so crack shows its post-oversampling share)."""
    with open(data_yaml) as f:
        d = yaml.safe_load(f)
    names = d["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    root = os.path.dirname(os.path.abspath(data_yaml))

    train = d["train"]
    if not os.path.isabs(train):
        train = os.path.join(root, train)

    if train.endswith(".txt"):                        # oversampled image list
        with open(train) as f:
            imgs = [ln.strip() for ln in f if ln.strip()]
    else:                                             # plain image folder
        imgs = [p for p in glob.glob(os.path.join(train, "*.*"))
                if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]

    boxes, img_has = Counter(), Counter()
    for p in imgs:
        lp = img_to_label(p)
        if not os.path.exists(lp):
            continue
        seen = set()
        with open(lp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                c = int(float(line.split()[0]))
                boxes[c] += 1
                seen.add(c)
        for c in seen:
            img_has[c] += 1

    n = len(imgs)
    print("\nEffective training balance (what the model sees per epoch):")
    print(f"  {'class':14s} {'boxes':>8s} {'imgs':>8s} {'img share':>10s}")
    for i, nm in enumerate(names):
        share = img_has[i] / n if n else 0
        print(f"  {nm:14s} {boxes[i]:8d} {img_has[i]:8d} {share:10.1%}")
    print(f"  (total list entries: {n})\n")


def main():
    effective_class_balance(DATA)

    model = YOLO(WEIGHTS)
    model.train(
        data=DATA,
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH,
        seed=SEED,
        deterministic=True,
        cache=CACHE,
        project=PROJECT,
        name=NAME,
    )

    # -------- evaluate best.pt on the held-out TEST split --------
    print("\n==== TEST evaluation (best.pt) ====")
    metrics = model.val(
        data=DATA, split="test",
        project=PROJECT, name=NAME + "_test",
        verbose=True,            # prints the full per-class table
    )
    # Defensive summary: never let a print bug swallow a 7-hour run's result.
    try:
        print(f"\nTEST mAP50    = {metrics.box.map50:.3f}")
        print(f"TEST mAP50-95 = {metrics.box.map:.3f}")
        names = model.names
        print("per-class mAP50:")
        for i, ap in zip(metrics.box.ap_class_index, metrics.box.ap50):
            print(f"  {names[int(i)]:14s} {ap:.3f}")
    except Exception as e:
        print("summary print failed (the per-class table above is still valid):", e)


if __name__ == "__main__":
    main()