"""Box-vs-box evaluation: draw a box around each predicted crack and compare with the dataset's crack boxes.

    python -W ignore aircraft_boxes.py --split valid                       # default methods
    python -W ignore aircraft_boxes.py --split valid --merge 25 --save 10
    python -W ignore aircraft_boxes.py --split valid --methods union union+s3

How predicted boxes are made: the binary prediction is dilated by --merge px so fragments of one crack join up, each
connected group becomes ONE box (tight around the real predicted pixels, not the dilated blob); groups with fewer than
--min-px predicted pixels are ignored.  Ground truth = the dataset's crack boxes (tight box around each label polygon).

Reported per method (see also the CONTAINMENT table at the end, the better headline for loose labels):
  Detection (greedy one-to-one matching by IoU, at IoU >= 0.1 / 0.3 / 0.5):
      precision, recall, F1 over boxes   (TP = predicted box matched to a crack box)
      mean_IoU / mean_Dice of the matched pairs  (box Dice = 2*IoU / (1+IoU))
  Box-mask overlap, on crack images: all predicted boxes filled vs all crack boxes filled -> Dice, IoU (mean over images)
  False alarms: predicted boxes per image on images with NO crack label, and how many unmatched boxes sit on other defect classes
Run aircraft_box_eval.py first on the same split: both scripts share the .pred_cache/, so this one is then nearly instant.
"""
import argparse, csv, glob, hashlib, importlib, os, sys
from collections import Counter
import cv2, numpy as np
import aircraft_box_eval as B

THRS = (0.1, 0.3, 0.5)
IOP_THRS = (0.5, 0.8)


def pred_boxes(pred, merge, min_px, max_frac=0.10):
    """[(x0, y0, x1, y1)] half-open, tight around predicted pixels of each merged group.
    A group whose box covers more than max_frac of the image (e.g. a seam fused with its rivet row) is re-split with a
    smaller merge distance, down to 3 px, so one giant box does not swamp the metrics. max_frac=1 disables this."""
    H, W = pred.shape
    def groups(mask, mg):
        if not mask.any(): return []
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1,) * 2)
        n, lab = cv2.connectedComponents((cv2.dilate(mask.astype(np.uint8), k) > 0).astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            comp = mask & (lab == i); ys, xs = np.nonzero(comp)
            if len(xs) < min_px: continue
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            if (box[2] - box[0]) * (box[3] - box[1]) > max_frac * H * W and mg > 3: out.extend(groups(comp, max(mg // 2, 3)))
            else: out.append(box)
        return out
    return groups(pred, merge)


def poly_box(p):
    return (int(np.floor(p[:, 0].min())), int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 0].max())), int(np.ceil(p[:, 1].max())))


def iou_matrix(P, Gt):
    if not P or not Gt: return np.zeros((len(P), len(Gt)))
    p = np.array(P, float)[:, None, :]; g = np.array(Gt, float)[None, :, :]
    iw = np.clip(np.minimum(p[..., 2], g[..., 2]) - np.maximum(p[..., 0], g[..., 0]), 0, None)
    ih = np.clip(np.minimum(p[..., 3], g[..., 3]) - np.maximum(p[..., 1], g[..., 1]), 0, None)
    inter = iw * ih
    ap = (p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1]); ag = (g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1])
    return inter / (ap + ag - inter + 1e-9)


def iop_matrix(P, Gt):
    """intersection / area of the PREDICTED box: 1.0 when a tight prediction sits fully inside a loose label."""
    if not P or not Gt: return np.zeros((len(P), len(Gt)))
    p = np.array(P, float)[:, None, :]; g = np.array(Gt, float)[None, :, :]
    iw = np.clip(np.minimum(p[..., 2], g[..., 2]) - np.maximum(p[..., 0], g[..., 0]), 0, None)
    ih = np.clip(np.minimum(p[..., 3], g[..., 3]) - np.maximum(p[..., 1], g[..., 1]), 0, None)
    return iw * ih / ((p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1]) + 1e-9)


def greedy_match(M, thr):
    pairs = sorted(((M[i, j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1]) if M[i, j] >= thr), reverse=True)
    up, ug, out = set(), set(), []
    for v, i, j in pairs:
        if i in up or j in ug: continue
        up.add(i); ug.add(j); out.append((i, j, v))
    return out


def fill(boxes, shape):
    m = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in boxes: m[y0:y1, x0:x1] = 1
    return m > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=B.DATASET); ap.add_argument("--split", default="valid")
    ap.add_argument("--module", default="aircraft_evaluation"); ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--merge", type=int, default=20, help="px: dilate prediction before grouping fragments into one box")
    ap.add_argument("--min-px", type=int, default=50, help="ignore predicted groups smaller than this many pixels")
    ap.add_argument("--max-box-frac", type=float, default=0.10, help="re-split groups whose box exceeds this fraction of the image (1 = off)")
    ap.add_argument("--drop-empty", action="store_true", help="drop images with a missing/empty label file")
    ap.add_argument("--only-crack", action="store_true", help="drop images without a crack label (same as --max-nocrack 0)")
    ap.add_argument("--max-nocrack", type=int, default=-1); ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--save", type=int, default=0); ap.add_argument("--out", default="results_boxiou")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    mod = importlib.import_module(a.module)
    wanted = a.methods or getattr(mod, "DEFAULT_METHODS", list(mod.METHODS))
    methods = {m: mod.METHODS[m] for m in wanted}
    names = B.class_names(a.dataset); crack = {i for i, n in names.items() if "crack" in n.lower()}
    B.G["cache_dir"] = None if a.no_cache else B.cache_key(mod, a.long_side)
    imgs = sorted(p for p in glob.glob(f"{a.dataset}/{a.split}/images/*") if p.lower().endswith(B.EXTS))
    if a.n: imgs = imgs[:a.n]
    if a.drop_empty:
        n0 = len(imgs); imgs = [p for p in imgs if B.has_any_label(f"{a.dataset}/{a.split}/labels/{os.path.splitext(os.path.basename(p))[0]}.txt")]
        print(f"--drop-empty: kept {len(imgs)} of {n0} images")
    items = []
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]; lp = f"{a.dataset}/{a.split}/labels/{stem}.txt"
        items.append((ip, lp, B.has_crack_label(lp, crack)))
    if a.only_crack: a.max_nocrack = 0
    nc = [t for t in items if not t[2]]
    if a.max_nocrack >= 0 and len(nc) > a.max_nocrack:
        keep = set(np.linspace(0, len(nc) - 1, a.max_nocrack).round().astype(int)) if a.max_nocrack else set()
        drop = {id(t) for i, t in enumerate(nc) if i not in keep}; items = [t for t in items if id(t) not in drop]
    print(f"{sum(t[2] for t in items)} crack images, {sum(not t[2] for t in items)} no-crack images | methods: {list(methods)}")

    S = {m: dict(pairs={t: [] for t in THRS}, iop_tp=Counter(), iop_pred=Counter(), iop_found=Counter(), iop_gt=Counter(), tp=Counter(), fp=Counter(), fn=Counter(), fp_other=Counter(),
                 mdice=[], miou=[], nocrack_boxes=0, nocrack_imgs=0, pred_boxes_crack=0, rows=[]) for m in methods}
    saved = 0
    for k, (ip, lp, has) in enumerate(items, 1):
        stem = os.path.splitext(os.path.basename(ip))[0]
        H0, W0 = cv2.imread(ip).shape[:2]; polys = B.read_polys(lp, W0, H0) if os.path.exists(lp) else []
        gray, s = B.load(ip, a.long_side)
        sc = lambda p: poly_box(p * s)
        gt_boxes = [sc(p) for c, p in polys if c in crack]; other = [sc(p) for c, p in polys if c not in crack]
        panels = [cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)]
        for name, fn in methods.items():
            pb = pred_boxes(B.get_pred(name, fn, gray, stem), a.merge, a.min_px, a.max_box_frac); st = S[name]
            if not has:
                st["nocrack_imgs"] += 1; st["nocrack_boxes"] += len(pb); continue
            st["pred_boxes_crack"] += len(pb)
            M = iou_matrix(pb, gt_boxes); Mo = iou_matrix(pb, other)
            for thr in THRS:
                mt = greedy_match(M, thr); st["tp"][thr] += len(mt)
                st["fp"][thr] += len(pb) - len(mt); st["fn"][thr] += len(gt_boxes) - len(mt)
                matched = {i for i, _, _ in mt}
                st["fp_other"][thr] += sum(1 for i in range(len(pb)) if i not in matched and Mo.shape[1] and Mo[i].max() >= thr)
                st["pairs"][thr].extend(v for _, _, v in mt)
            Pm = iop_matrix(pb, gt_boxes)
            for tp_ in IOP_THRS:
                st["iop_pred"][tp_] += len(pb); st["iop_gt"][tp_] += len(gt_boxes)
                if len(pb) and len(gt_boxes):
                    st["iop_tp"][tp_] += int((Pm.max(1) >= tp_).sum()); st["iop_found"][tp_] += int((Pm.max(0) >= tp_).sum())
            fp_m, gt_m = fill(pb, gray.shape), fill(gt_boxes, gray.shape); inter = (fp_m & gt_m).sum()
            st["mdice"].append(2 * inter / max(fp_m.sum() + gt_m.sum(), 1)); st["miou"].append(inter / max((fp_m | gt_m).sum(), 1))
            st["rows"].append(dict(image=stem, method=name, gt_boxes=len(gt_boxes), pred_boxes=len(pb),
                                   mask_dice=round(st["mdice"][-1], 4), mask_iou=round(st["miou"][-1], 4)))
            if a.save and saved < a.save:
                o = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                for x0, y0, x1, y1 in other: cv2.rectangle(o, (x0, y0), (x1, y1), (0, 255, 255), 2)
                for x0, y0, x1, y1 in gt_boxes: cv2.rectangle(o, (x0, y0), (x1, y1), (0, 255, 0), 3)
                for x0, y0, x1, y1 in pb: cv2.rectangle(o, (x0, y0), (x1, y1), (0, 0, 255), 2)
                cv2.putText(o, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2); panels.append(o)
        if a.save and saved < a.save and has and len(panels) > 1:
            cv2.imwrite(f"{a.out}/{a.split}_{stem[:50]}.png", np.hstack(panels)); saved += 1
        if k % 20 == 0: print(f"  {k}/{len(items)}", flush=True)

    summ = []
    for name, st in S.items():
        for thr in THRS:
            tp, fp, fn = st["tp"][thr], st["fp"][thr], st["fn"][thr]
            pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1); ious = st["pairs"][thr]
            summ.append(dict(method=name, iou_thr=thr, tp=tp, fp=fp, fn=fn, precision=round(pr, 4), recall=round(rc, 4),
                             f1=round(2 * pr * rc / max(pr + rc, 1e-9), 4), fp_on_other_defect=st["fp_other"][thr],
                             matched_mean_iou=round(float(np.mean(ious)), 4) if ious else float("nan"),
                             matched_mean_dice=round(float(np.mean([2 * v / (1 + v) for v in ious])), 4) if ious else float("nan"),
                             boxmask_dice=round(float(np.mean(st["mdice"])), 4) if st["mdice"] else float("nan"),
                             boxmask_iou=round(float(np.mean(st["miou"])), 4) if st["miou"] else float("nan"),
                             pred_boxes_per_nocrack_img=round(st["nocrack_boxes"] / max(st["nocrack_imgs"], 1), 2)))
    iop = []
    for name, st in S.items():
        for tp_ in IOP_THRS:
            pr = st["iop_tp"][tp_] / max(st["iop_pred"][tp_], 1); rc = st["iop_found"][tp_] / max(st["iop_gt"][tp_], 1)
            iop.append(dict(method=name, iop_thr=tp_, pred_boxes=st["iop_pred"][tp_], pred_in_crack_box=st["iop_tp"][tp_],
                            gt_boxes=st["iop_gt"][tp_], gt_found=st["iop_found"][tp_], precision=round(pr, 4), recall=round(rc, 4),
                            f1=round(2 * pr * rc / max(pr + rc, 1e-9), 4),
                            pred_boxes_per_nocrack_img=round(st["nocrack_boxes"] / max(st["nocrack_imgs"], 1), 2)))
    print("\nCONTAINMENT metric (a predicted box is a hit if >= iop_thr of ITS area lies inside a crack box; a crack box is found if such a box exists):")
    for r in iop: print(r)
    with open(f"{a.out}/{a.split}_summary_iop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(iop[0])); w.writeheader(); w.writerows(iop)
    print("\nIoU-based:")
    for r in summ: print(r)
    with open(f"{a.out}/{a.split}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    rows = [r for st in S.values() for r in st["rows"]]
    if rows:
        with open(f"{a.out}/{a.split}_per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
