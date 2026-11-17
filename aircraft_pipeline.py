"""Run the concrete pipeline (bilateral -> Frangi / Canny+adaptive, unchanged) on the pulled aircraft dataset.
No labels, no YOLO parsing: it just reads every image in <dataset>/<split>/images.

Run from the repo root (same folder as baseline_methods.py):
    python run_on_aircraft.py                         # 12 images from valid
    python run_on_aircraft.py --split train --n 30
    python run_on_aircraft.py --split valid --n 0     # n=0 -> all images
Output: out_aircraft/<split>/<name>.png  =  [ raw | Frangi (red) | Canny (red) ]
"""
import argparse, glob, os
import cv2, numpy as np
from methods_all import METHODS

DATASET = "aircraft-skin-defects-merged-final-1"
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_gray(path, long_side):
    img = cv2.imread(path)
    if img is None:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if long_side:
        s = long_side / max(g.shape)
        if abs(s - 1) > 1e-6:
            g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--split", default="valid", help="train / valid / test (whichever folders exist)")
    ap.add_argument("--n", type=int, default=12, help="how many images (0 = all)")
    ap.add_argument("--long-side", type=int, default=1024, help="resize long side; 0 = native size")
    ap.add_argument("--out", default="out_aircraft")
    a = ap.parse_args()

    folder = os.path.join(a.dataset, a.split, "images")
    if not os.path.isdir(folder):
        have = [d for d in os.listdir(a.dataset) if os.path.isdir(os.path.join(a.dataset, d))] if os.path.isdir(a.dataset) else []
        raise SystemExit(f"Not found: {folder}\nFolders available in '{a.dataset}': {have}")
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(EXTS))
    print(f"{len(paths)} images in {folder}")
    if a.n:
        paths = paths[:a.n]
    out_dir = os.path.join(a.out, a.split); os.makedirs(out_dir, exist_ok=True)

    cover = {k: [] for k in METHODS}
    for i, p in enumerate(paths, 1):
        g = load_gray(p, a.long_side)
        if g is None:
            print("skip (unreadable):", p); continue
        panels = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)]
        for name, fn in METHODS.items():
            pred = fn(g) > 0
            o = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); o[pred] = (0, 0, 255)
            cv2.putText(o, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            panels.append(o); cover[name].append(pred.mean())
        stem = os.path.splitext(os.path.basename(p))[0][:60]
        cv2.imwrite(os.path.join(out_dir, stem + ".png"), np.hstack(panels))
        print(f"[{i}/{len(paths)}] {stem}  " + "  ".join(f"{k}={cover[k][-1]:.3%}" for k in METHODS))

    print("\nmean fraction of image marked as crack:",
          {k: f"{np.mean(v):.2%}" for k, v in cover.items() if v})
    print("saved to", out_dir)


if __name__ == "__main__":
    main()