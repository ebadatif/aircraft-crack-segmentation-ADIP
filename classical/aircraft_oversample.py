#!/usr/bin/env python3
"""
aircraft_oversample.py - oversample the crack class for YOLO training WITHOUT
copying any image files.

How it works
------------
ultralytics lets `train:` be a .txt file that lists image paths, one per line.
If an image path appears N times in that list, the trainer sees it N times per
epoch. So to oversample crack we list every training image once, then list the
crack-containing images a few extra times. Result: crack is seen more often,
zero extra disk used, val/test are left completely untouched, fully reproducible.

Usage
-----
  python3 aircraft_oversample.py <dataset_dir> [factor]
    dataset_dir : folder with data.yaml + train/ val/ test/   (e.g. yolo_resplit)
    factor      : how many times TOTAL each crack image appears (default 4)

Writes
------
  <dataset_dir>/train_oversampled.txt    the image list (crack images repeated)
  <dataset_dir>/data_oversampled.yaml    copy of data.yaml, train -> the list

Then train with  data="<dataset_dir>/data_oversampled.yaml"  and keep every other
setting identical to the clean baseline (epochs 100, imgsz 640, batch 4) so the
baseline-vs-oversampled comparison isolates oversampling and nothing else.
"""
import sys, os, glob, yaml


def label_for(img_path):
    # ultralytics convention: replace the last /images/ with /labels/, ext -> .txt
    sa, sb = os.sep + "images" + os.sep, os.sep + "labels" + os.sep
    lp = sb.join(img_path.rsplit(sa, 1))
    return os.path.splitext(lp)[0] + ".txt"


def has_crack(label_path, crack_id):
    if not os.path.exists(label_path):
        return False
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if int(float(line.split()[0])) == crack_id:
                return True
    return False


def main():
    if len(sys.argv) < 2:
        print("usage: python3 aircraft_oversample.py <dataset_dir> [factor]")
        sys.exit(1)
    root = os.path.abspath(sys.argv[1])
    factor = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if factor < 1:
        print("factor must be >= 1")
        sys.exit(1)

    with open(os.path.join(root, "data.yaml")) as f:
        data = yaml.safe_load(f)

    names = data["names"]
    if isinstance(names, dict):                       # {0: 'crack', ...} form
        names = [names[k] for k in sorted(names)]
    if "crack" not in names:
        print("ERROR: no 'crack' class in data.yaml names:", names)
        sys.exit(1)
    crack_id = names.index("crack")
    print(f"crack class id = {crack_id}   (names = {names})")

    train_img_dir = os.path.join(root, "train", "images")
    imgs = sorted(
        p for p in glob.glob(os.path.join(train_img_dir, "*.*"))
        if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    )
    if not imgs:
        print("ERROR: no training images under", train_img_dir)
        sys.exit(1)

    crack_imgs = [p for p in imgs if has_crack(label_for(p), crack_id)]
    print(f"train images: {len(imgs)} total, "
          f"{len(crack_imgs)} contain crack, {len(imgs) - len(crack_imgs)} do not")
    if not crack_imgs:
        print("ERROR: found no crack images - check the class id / label paths")
        sys.exit(1)

    # every image once, crack images `factor` times total
    lines = list(imgs) + crack_imgs * (factor - 1)

    out_txt = os.path.join(root, "train_oversampled.txt")
    with open(out_txt, "w") as f:
        f.write("\n".join(lines) + "\n")

    before = len(crack_imgs) / len(imgs)
    after = (len(crack_imgs) * factor) / (len(imgs) + len(crack_imgs) * (factor - 1))
    print(f"crack image share: {before:.1%} -> {after:.1%}   (factor {factor})")
    print(f"list length: {len(lines)} entries "
          f"({len(lines) - len(imgs)} duplicates added, 0 bytes of images copied)")

    newdata = dict(data)                 # keep nc, names, path, val, test as-is
    newdata["train"] = out_txt           # only train changes
    out_yaml = os.path.join(root, "data_oversampled.yaml")
    with open(out_yaml, "w") as f:
        yaml.safe_dump(newdata, f, sort_keys=False)

    print("\nwrote:")
    print("  ", out_txt)
    print("  ", out_yaml)
    print(f'\ntrain with:  data="{out_yaml}"   '
          f"(keep epochs/imgsz/batch identical to the baseline)")


if __name__ == "__main__":
    main()