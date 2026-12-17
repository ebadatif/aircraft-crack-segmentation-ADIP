"""Manual hyperparameter tuning of YOLO26s (5 configurations, 50 epochs each, original labels).

Each configuration is trained and scored on validation mAP50 (ultralytics). Paper result:
no configuration beat the default Arm 0 recipe.

Run (from detection/):  python ablations/tuning.py      Needs: data_original.yaml, a GPU
"""
from ultralytics import YOLO
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # paths below are relative to detection/

configs = [
    {"lr0": 0.01, "box": 7.5, "cls": 0.5},
    {"lr0": 0.005, "box": 9.0, "cls": 0.7},
    {"lr0": 0.008, "box": 6.0, "cls": 0.5, "mosaic": 0.8},
    {"lr0": 0.012, "box": 8.0, "cls": 0.4, "mixup": 0.1},
    {"lr0": 0.006, "box": 10.0, "cls": 0.6, "scale": 0.4},
]
results = []
for i, cfg in enumerate(configs):
    model = YOLO("yolo26s.pt")
    model.train(data="data_original.yaml", epochs=50, imgsz=640, batch=16, seed=0, patience=15,
                verbose=False, project="runs/manualtune", name="tune_cfg" + str(i), **cfg)
    m = model.val(data="data_original.yaml", split="val", verbose=False)
    results.append((i, cfg, float(m.box.map50)))
    print("config", i, cfg, "-> val mAP50", round(float(m.box.map50), 4))

results.sort(key=lambda x: -x[2])
print("best:", results[0])
