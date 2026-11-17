"""Image-level evaluation + bootstrap confidence intervals, from the same prediction cache as box_eval / box_iou_eval.
No pixel masks needed.

    python -W ignore image_level_eval.py --split valid --module methods_stage3
    python -W ignore image_level_eval.py --split test  --module methods_stage3 --boot 5000

Per method (all numbers are over IMAGES, so they do not depend on how tight the dataset's boxes are):
  crack_img_recall      crack images where >=1 predicted box sits inside (IoP >= --iop) a crack box          [localised detection]
  crack_img_flagged     crack images with >=1 predicted box at all                                           [weak: any alarm]
  gtbox_recall          crack boxes found (some predicted box inside them)                                  [same as the IoP recall]
  nocrack_clean_rate    no-crack images with ZERO predicted boxes                                            [higher = better]
  fp_boxes_per_nocrack  predicted boxes per no-crack image                                                   [lower = better]
  fp_boxes_total        predicted boxes NOT inside any crack box, over ALL images                            [lower = better]
  box_precision         predicted boxes inside a crack box / all predicted boxes (all images)
  pix_in_label          predicted pixels inside a (margin-widened) crack box / all predicted pixels, all images.
                        A loose PROXY for pixel precision - NOT comparable to concrete pixel precision.
Each is reported with a 95% bootstrap CI (images resampled with replacement).
PAIRED deltas vs the base method (same resamples for both) are printed and written too: this is how to tell a real gain
from a one-box wobble.  A delta whose CI includes 0 is not a demonstrated difference.
"""
import argparse, csv, glob, importlib, os
import cv2, numpy as np
import box_eval as B
import boxes as X

METRICS = ["crack_img_recall", "crack_img_flagged", "gtbox_recall", "nocrack_clean_rate", "fp_boxes_per_nocrack",
           "fp_boxes_total", "box_precision", "pix_in_label"]
LOWER_BETTER = {"fp_boxes_per_nocrack", "fp_boxes_total"}


def metrics_from_sums(S):
    """S: dict of per-resample sums (arrays or scalars) -> dict of metric values."""
    d = lambda a, b: a / np.maximum(b, 1)
    nan = lambda v, n: np.where(np.asarray(n) > 0, v, np.nan)      # n/a when the denominator group is empty
    return dict(
        crack_img_recall=d(S["hit_img"], S["crack_img"]), crack_img_flagged=d(S["flag_img"], S["crack_img"]),
        gtbox_recall=d(S["gt_found"], S["gt"]), nocrack_clean_rate=nan(d(S["nc_clean"], S["nc_img"]), S["nc_img"]),
        fp_boxes_per_nocrack=nan(d(S["nc_boxes"], S["nc_img"]), S["nc_img"]), fp_boxes_total=S["pred"] - S["pred_hit"],
        box_precision=d(S["pred_hit"], S["pred"]), pix_in_label=d(S["px_in"], S["px"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=B.DATASET); ap.add_argument("--split", default="valid")
    ap.add_argument("--module", default="methods_stage3"); ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--long-side", type=int, default=1024); ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--merge", type=int, default=20); ap.add_argument("--min-px", type=int, default=50)
    ap.add_argument("--max-box-frac", type=float, default=0.10); ap.add_argument("--iop", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true"); ap.add_argument("--out", default="results_image")
    ap.add_argument("--drop-empty", action="store_true", help="drop images with a missing/empty label file (keeps dent-only etc.)")
    ap.add_argument("--only-crack", action="store_true", help="drop every image without a crack label (unlabeled or other-defect-only) from the evaluation")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    mod = importlib.import_module(a.module)
    wanted = a.methods or getattr(mod, "DEFAULT_METHODS", list(mod.METHODS)); methods = {m: mod.METHODS[m] for m in wanted}
    names = B.class_names(a.dataset); crack = {i for i, n in names.items() if "crack" in n.lower()}
    B.G["cache_dir"] = None if a.no_cache else B.cache_key(mod, a.long_side)
    mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.margin + 1,) * 2)
    imgs = sorted(p for p in glob.glob(f"{a.dataset}/{a.split}/images/*") if p.lower().endswith(B.EXTS))
    if a.drop_empty:
        n0 = len(imgs); imgs = [p for p in imgs if B.has_any_label(f"{a.dataset}/{a.split}/labels/{os.path.splitext(os.path.basename(p))[0]}.txt")]
        print(f"--drop-empty: kept {len(imgs)} of {n0} images")
    if a.only_crack:
        n0 = len(imgs)
        imgs = [p for p in imgs if B.has_crack_label(f"{a.dataset}/{a.split}/labels/{os.path.splitext(os.path.basename(p))[0]}.txt", crack)]
        print(f"--only-crack: kept {len(imgs)} of {n0} images; no-crack metrics are n/a")
    keys = ["crack_img", "hit_img", "flag_img", "gt", "gt_found", "nc_img", "nc_clean", "nc_boxes", "pred", "pred_hit", "px", "px_in"]
    R = {m: np.zeros((len(imgs), len(keys))) for m in methods}          # one row of per-image counts per method
    for k, ip in enumerate(imgs):
        stem = os.path.splitext(os.path.basename(ip))[0]; lp = f"{a.dataset}/{a.split}/labels/{stem}.txt"
        H0, W0 = cv2.imread(ip).shape[:2]; polys = B.read_polys(lp, W0, H0) if os.path.exists(lp) else []
        gray, s = B.load(ip, a.long_side)
        gt_boxes = [X.poly_box(p * s) for c, p in polys if c in crack]; has = len(gt_boxes) > 0
        cm = np.zeros(gray.shape, np.uint8)
        for c, p in polys:
            if c in crack: cv2.fillPoly(cm, [(p * s).astype(np.int32)], 1)
        cm = cv2.dilate(cm, mk) > 0
        for name, fn in methods.items():
            pred = B.get_pred(name, fn, gray, stem); pb = X.pred_boxes(pred, a.merge, a.min_px, a.max_box_frac)
            Pm = X.iop_matrix(pb, gt_boxes); r = dict.fromkeys(keys, 0)
            r["pred"] = len(pb); r["px"] = int(pred.sum()); r["px_in"] = int((pred & cm).sum())
            if len(pb) and len(gt_boxes): r["pred_hit"] = int((Pm.max(1) >= a.iop).sum())
            if has:
                r["crack_img"] = 1; r["flag_img"] = int(len(pb) > 0); r["gt"] = len(gt_boxes)
                if len(pb): r["gt_found"] = int((Pm.max(0) >= a.iop).sum())
                r["hit_img"] = int(r["gt_found"] > 0)
            else:
                r["nc_img"] = 1; r["nc_clean"] = int(len(pb) == 0); r["nc_boxes"] = len(pb)
            R[name][k] = [r[q] for q in keys]
        if (k + 1) % 20 == 0: print(f"  {k + 1}/{len(imgs)}", flush=True)
    n = len(imgs); rng = np.random.default_rng(a.seed); idx = rng.integers(0, n, size=(a.boot, n))   # SAME resamples for every method
    print(f"{int(R[wanted[0]][:, 0].sum())} crack images, {int(R[wanted[0]][:, 5].sum())} no-crack images, "
          f"{int(R[wanted[0]][:, 3].sum())} crack boxes | bootstrap {a.boot}x | IoP >= {a.iop}\n")

    def sums(m, ix=None):
        M = R[m] if ix is None else R[m][ix]
        return {q: (M[..., j].sum(-1)) for j, q in enumerate(keys)}
    point, ci, boots = {}, {}, {}
    for m in methods:
        point[m] = {k: float(v) for k, v in metrics_from_sums(sums(m)).items()}
        boots[m] = metrics_from_sums(sums(m, idx))
        ci[m] = {k: (float(np.nanpercentile(v, 2.5)) if not np.all(np.isnan(v)) else float("nan"), float(np.nanpercentile(v, 97.5)) if not np.all(np.isnan(v)) else float("nan")) for k, v in boots[m].items()}
    rows = []
    for m in methods:
        row = dict(method=m)
        for k in METRICS: row[k] = round(point[m][k], 4); row[k + "_lo"] = round(ci[m][k][0], 4); row[k + "_hi"] = round(ci[m][k][1], 4)
        rows.append(row)
    hdr = f"{'method':13s}" + "".join(f"{k[:16]:>26s}" for k in METRICS[:4])
    print(hdr)
    for r in rows: print(f"{r['method']:13s}" + "".join(f"{r[k]:>9.3f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]" .rjust(26) for k in METRICS[:4]))
    print(f"\n{'method':13s}" + "".join(f"{k[:16]:>26s}" for k in METRICS[4:]))
    for r in rows: print(f"{r['method']:13s}" + "".join(f"{r[k]:>9.3f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]".rjust(26) for k in METRICS[4:]))

    pairs = [(b, m) for m in methods for b in methods if m.startswith(b + "+")]
    drows = []
    if pairs:
        print("\nPAIRED DELTAS vs base (method - base; 95% CI over the same resamples; '*' = CI excludes 0)")
        for b, m in pairs:
            line = f"  {m:12s} vs {b:7s}:"
            for k in METRICS:
                dv = boots[m][k] - boots[b][k]
                if np.all(np.isnan(dv)): continue
                lo, hi = np.percentile(dv, [2.5, 97.5]); pt = point[m][k] - point[b][k]
                sig = "*" if (lo > 0 or hi < 0) else " "
                good = (pt < 0) if k in LOWER_BETTER else (pt > 0)
                drows.append(dict(method=m, base=b, metric=k, delta=round(pt, 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                                  significant=bool(sig == "*"), direction=("better" if good else "worse" if pt != 0 else "same")))
                if k in ("gtbox_recall", "nocrack_clean_rate", "fp_boxes_total", "pix_in_label"):
                    line += f" {k[:10]} {pt:+.3f} [{lo:+.3f},{hi:+.3f}]{sig} |"
            print(line)
    for fn_, data in ((f"{a.split}_image_level.csv", rows), (f"{a.split}_paired_deltas.csv", drows)):
        if data:
            with open(f"{a.out}/{fn_}", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f"\nwrote {a.out}/")


if __name__ == "__main__":
    main()
