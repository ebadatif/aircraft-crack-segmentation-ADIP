"""Look at what Stage 3 removes, on YOUR images, and check it is not eating cracks.

    python -W ignore stage3_preview.py --split valid --n 24                 # crack images first
    python -W ignore stage3_preview.py --split valid --n 24 --method frangi # which base pipeline to suppress

Colours:  red = kept prediction | orange = removed as SEAM/band | magenta = removed by group filter (v2) | blue = removed as FASTENER | cyan circle = detected rivet
          green box = dataset crack label | yellow box = other defect label
Printed per image: how many pixels each part removed and how many of those fell INSIDE a crack box
(that last number is the recall you pay for the suppression - it should be small).
Tune in stage3.S3Cfg:  r_min / r_max (rivet size), radial_thr (higher = fewer circles), seam_len_frac (higher = safer for cracks).
"""
import argparse, glob, os
import cv2, numpy as np
import box_eval as B
import methods_all as M
import stage3 as S

BASES = {"frangi": M.segment, "canny": M.segment_canny, "union": lambda g: M.segment_ensemble(g, "union")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=B.DATASET); ap.add_argument("--split", default="valid")
    ap.add_argument("--method", default="union", choices=list(BASES)); ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=4); ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--s3", default="x", choices=["1", "x"], help="1 = original Stage 3, x = v2 (double seam pass + bands + group filter)")
    ap.add_argument("--margin", type=int, default=8); ap.add_argument("--out", default="stage3_preview")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    names = B.class_names(a.dataset); crack = {i for i, n in names.items() if "crack" in n.lower()}
    imgs = sorted(p for p in glob.glob(f"{a.dataset}/{a.split}/images/*") if p.lower().endswith(B.EXTS))
    lab = lambda ip: f"{a.dataset}/{a.split}/labels/{os.path.splitext(os.path.basename(ip))[0]}.txt"
    imgs = [p for p in imgs if B.has_crack_label(lab(p), crack)]
    if len(imgs) > a.n: imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, a.n).round().astype(int)]
    mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.margin + 1,) * 2)
    tiles, tot = [], dict(pred=0, seam=0, fast=0, seam_in=0, fast_in=0, filt=0, filt_in=0)
    for ip in imgs:
        H0, W0 = cv2.imread(ip).shape[:2]; gray, s = B.load(ip, a.long_side)
        pred = BASES[a.method](gray) > 0
        out, d = (S.stage3x if a.s3 == "x" else S.stage3)(pred, gray, debug=True)
        d.setdefault("removed_filt", np.zeros_like(pred))
        polys = B.read_polys(lab(ip), W0, H0); crack_m = np.zeros(gray.shape, np.uint8)
        o = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        o[d["removed_filt"]] = (255, 0, 255); o[d["removed_seam"]] = (0, 165, 255); o[d["removed_fast"]] = (255, 0, 0); o[out] = (0, 0, 255)
        for x, y, r in d["circles"]: cv2.circle(o, (int(x), int(y)), int(r), (255, 255, 0), 2)
        for c, p in polys:
            q = (p * s).astype(np.int32); cv2.polylines(o, [q], True, (0, 255, 0) if c in crack else (0, 255, 255), 3)
            if c in crack: cv2.fillPoly(crack_m, [q], 1)
        crack_m = cv2.dilate(crack_m, mk) > 0
        rs, rf = int(d["removed_seam"].sum()), int(d["removed_fast"].sum())
        si, fi = int((d["removed_seam"] & crack_m).sum()), int((d["removed_fast"] & crack_m).sum())
        rg = int(d["removed_filt"].sum()); gi = int((d["removed_filt"] & crack_m).sum())
        for k, v in zip(tot, (int(pred.sum()), rs, rf, si, fi, rg, gi)): tot[k] += v
        print(f"{os.path.basename(ip)[:40]:40s} pred {int(pred.sum()):6d} | seam -{rs:6d} (in crack box {si:5d}) | fastener -{rf:5d} (in crack box {fi:4d}) | filter -{rg:5d} (in crack box {gi:4d}) | rivets {len(d['circles'])}")
        t = cv2.resize(o, (400, 400)); tiles.append(t)
    while len(tiles) % a.cols: tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
    cv2.imwrite(f"{a.out}/sheet_{a.split}_{a.method}.png", sheet)
    print(f"\nTOTAL over {len(imgs)} crack images: predicted {tot['pred']} px | removed by seam {tot['seam']} "
          f"({tot['seam'] / max(tot['pred'], 1):.1%}), of which inside crack boxes {tot['seam_in']} | removed by fastener {tot['fast']} "
          f"({tot['fast'] / max(tot['pred'], 1):.1%}), inside crack boxes {tot['fast_in']} | removed by group filter {tot['filt']}, inside crack boxes {tot['filt_in']}")
    print("saved", f"{a.out}/sheet_{a.split}_{a.method}.png")


if __name__ == "__main__":
    main()
