"""Check the background mask by eye BEFORE trusting it.  Saves a contact sheet + prints how much each image loses.

    python -W ignore roi_preview.py --split valid --n 36            # 36 images spread evenly over the split
Colours: green = foliage, blue = sky, red outline = everything the mask removes (after the safety margin).
Look for: (1) tree/sky images fully cleaned, (2) metal-only images with NOTHING outlined, (3) any outline on real metal.
Tune in methods_all.background_mask:  fol_density (lower = more foliage), sky_std / sky_min_frac, grow (margin at wing edge).
"""
import argparse, glob, os
import cv2, numpy as np
from methods_all import background_mask
import methods_all as M

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parts(gray):
    """Re-derive foliage / sky separately for colouring only (same rules as background_mask)."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    fol = cv2.blur((cv2.Canny(g, 40, 100) > 0).astype(np.float32), (41, 41)) > 0.10
    f = gray.astype(np.float32); m = cv2.blur(f, (9, 9)); s = np.sqrt(np.maximum(cv2.blur(f * f, (9, 9)) - m * m, 0))
    sky = (s < 2.0) & (m > np.percentile(gray, 75))
    return fol, sky


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aircraft-skin-defects-merged-final-1"); ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=36); ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--cols", type=int, default=6); ap.add_argument("--out", default="roi_preview")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    imgs = sorted(p for p in glob.glob(f"{a.dataset}/{a.split}/images/*") if p.lower().endswith(EXTS))
    if a.n and len(imgs) > a.n: imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, a.n).round().astype(int)]
    tiles, stats = [], []
    for ip in imgs:
        g = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2GRAY); s = a.long_side / max(g.shape)
        g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
        bg = background_mask(g); fol, sky = parts(g)
        o = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        o[fol & bg] = (0, 255, 0); o[sky & bg] = (255, 128, 0)
        cnts, _ = cv2.findContours(bg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cnts, -1, (0, 0, 255), 4)
        t = cv2.resize(o, (320, 320)); cv2.putText(t, f"{bg.mean():.0%}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles.append(t); stats.append((bg.mean(), os.path.basename(ip)[:48]))
    while len(tiles) % a.cols: tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
    cv2.imwrite(f"{a.out}/sheet_{a.split}.png", sheet)
    fr = np.array([s[0] for s in stats])
    print(f"{len(stats)} images: mask removes 0% on {(fr == 0).sum()}, >0-30% on {((fr > 0) & (fr <= .3)).sum()}, >30% on {(fr > .3).sum()}")
    print("largest removals (check these first):")
    for f, n in sorted(stats, reverse=True)[:8]: print(f"  {f:.0%}  {n}")
    print("saved", f"{a.out}/sheet_{a.split}.png")


if __name__ == "__main__":
    main()