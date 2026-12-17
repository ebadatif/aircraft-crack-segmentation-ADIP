"""Train the four detectors with the exact settings used in the paper.

  yolo26s   YOLO26s (Arm 0), COCO-pretrained, ORIGINAL labels: 150 epochs, imgsz 640, batch 16,
            seed 0, patience 30, optimizer auto (ultralytics picks AdamW, lr about 0.0011)
  yolo26m   YOLO26m, same recipe, REPAIRED labels
  rfdetr_m  RF-DETR-M, COCO-pretrained, REPAIRED labels: 40 epochs, batch 8 x grad-accum 2,
            lr 1e-4, early stopping
  rfdetr_l  RF-DETR-L, same, batch 4 x grad-accum 4

Run prepare_data.py first. Each run fits on one Colab GPU (T4/L4); RF-DETR-L is the slowest.
Retraining gives close but not bit-identical weights (GPU non-determinism), so the saved
predictions in preds/ are what the paper's numbers come from.

Run:  python train.py yolo26s        (or yolo26m, rfdetr_m, rfdetr_l, all)
"""
import os, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

which = sys.argv[1] if len(sys.argv) > 1 else "all"
RUNS = "runs"

if which in ["yolo26s", "all"]:
    from ultralytics import YOLO
    model = YOLO("yolo26s.pt")
    model.train(data="data_original.yaml", epochs=150, imgsz=640, batch=16, seed=0, patience=30,
                project=RUNS, name="arm0_yolo26s")

if which in ["yolo26m", "all"]:
    from ultralytics import YOLO
    model = YOLO("yolo26m.pt")
    model.train(data="data_repaired.yaml", epochs=150, imgsz=640, batch=16, seed=0, patience=30,
                project=RUNS, name="arm_yolo26m")

if which in ["rfdetr_m", "all"]:
    from rfdetr import RFDETRMedium
    model = RFDETRMedium()
    model.train(dataset_dir="ihv2_coco", epochs=40, batch_size=8, grad_accum_steps=2, lr=1e-4,
                output_dir=RUNS + "/rfdetr_m", early_stopping=True)

if which in ["rfdetr_l", "all"]:
    from rfdetr import RFDETRLarge
    model = RFDETRLarge()
    model.train(dataset_dir="ihv2_coco", epochs=40, batch_size=4, grad_accum_steps=4, lr=1e-4,
                output_dir=RUNS + "/rfdetr_l", early_stopping=True)
