"""Re-split the Roboflow aircraft dataset so no crack leaks from train into the cascade test.

A "burst" = photos of the same crack taken seconds apart. Any burst that contains one of our
138 masked images is sent WHOLE to the test split; everything else goes to train/val. This
stops YOLO from training on a near-duplicate of a mask we evaluate the cascade on.

Inputs:
  ROOT  = the Roboflow export (has train/ valid/ test/, each with images/ and labels/)
  INDEX = aircraft_crack_gt_v1/index.csv  (columns: file, original_file, burst, ...)
Output:
  OUT   = a new dataset folder (train/ val/ test/ + data.yaml) ready for YOLO.
Images with no label file are kept as-is (they are background negatives — good for YOLO).

Run:  python3 resplit_by_burst.py
"""
import csv, re, shutil, random
from pathlib import Path
from datetime import datetime

ROOT     = Path("/home/ebad-atif/Ebad/Sem5/ADIP/project/aircraft-skin-defects-merged-final-1")   # <-- set to your Roboflow export folder
INDEX    = Path("/home/ebad-atif/Ebad/Sem5/ADIP/project/aircraft_crack_gt_v1/index.csv")
OUT      = Path("yolo_resplit")
VAL_FRAC = 0.10
BURST_GAP = 20          # seconds; photos closer than this are the same burst
NAMES = ["crack", "dent", "missing-head", "paint-off", "scratch"]
random.seed(0)

ts_pat = re.compile(r"IMG[_-]?(\d{8})[_-]?(\d{6})")


def all_images(root):
    out = []
    for split in ["train", "valid", "test"]:
        d = root / split / "images"
        if d.exists():
            out += sorted(d.glob("*"))
    return out


def stamp(name):
    m = ts_pat.search(name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def label_path(img):
    return img.parent.parent / "labels" / (img.stem + ".txt")


def put(img, split):
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy(img, OUT / split / "images" / img.name)
    lp = label_path(img)
    if lp.exists():                       # no label = background negative; nothing to copy
        shutil.copy(lp, OUT / split / "labels" / lp.name)


def main():
    imgs = all_images(ROOT)
    # assign a burst id to every image, by timestamp; images with no timestamp are their own burst
    with_ts = sorted([p for p in imgs if stamp(p.name)], key=lambda p: stamp(p.name))
    no_ts   = [p for p in imgs if not stamp(p.name)]
    burst = {}; b = -1; prev = None
    for p in with_ts:
        t = stamp(p.name)
        if prev is None or (t - prev).total_seconds() > BURST_GAP:
            b += 1
        burst[p.name] = b; prev = t
    for p in no_ts:
        b += 1; burst[p.name] = b

    masked_orig = {r["original_file"] for r in csv.DictReader(open(INDEX))}
    held = {burst[p.name] for p in imgs if p.name in masked_orig}
    matched = sum(p.name in masked_orig for p in imgs)
    print(f"images {len(imgs)} | bursts {b + 1} | masked matched {matched}/{len(masked_orig)} "
          f"| held-out bursts {len(held)}")
    if matched < len(masked_orig):
        print("  WARNING: some masked originals weren't found in ROOT — check ROOT path / names")

    if OUT.exists():
        shutil.rmtree(OUT)
    train_pool = []
    for p in imgs:
        if burst[p.name] in held:
            put(p, "test")
        else:
            train_pool.append(p)
    random.shuffle(train_pool)
    n_val = int(len(train_pool) * VAL_FRAC)
    for p in train_pool[:n_val]:
        put(p, "val")
    for p in train_pool[n_val:]:
        put(p, "train")

    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(NAMES)}\nnames: {NAMES}\n")

    def count(split):
        return len(list((OUT / split / "images").glob("*")))
    print(f"-> train {count('train')}  val {count('val')}  test {count('test')}  ({OUT}/data.yaml)")


if __name__ == "__main__":
    main()
