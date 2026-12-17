"""Purely classical arm for Innovation Hangar v2 (no training, no learned parameters).

  anisotropic diffusion -> Frangi / Canny / union -> (optional) Stage 3 (rivets, seams, bands, group filter)
  -> group the mask into boxes -> score each box with a hand-made formula -> 'crack' detections

It only knows how to look for thin dark ridges, so it can only output class 'crack'. Other classes are not addressed.

Sub-commands
  predict  run one configuration, write predictions (pickle) and per-image timing
  eval     score a predictions pickle: per-class AP50 (VOC all-point + 101-point), crack CI, hit-rate diagnostic
  sweep    choose the configuration on VAL only (method x merge x pad x score) by crack AP50, then print the winner
Typical use
  python -W ignore classical_arm.py sweep   --root <dataset> --split val
  python -W ignore classical_arm.py predict --root <dataset> --split val  --method union+s3x --merge 20 --pad 0.25 --score combo --out runs/classical_val.pkl
  python -W ignore classical_arm.py eval    --root <dataset> --split val  --pred runs/classical_val.pkl
  (then, ONCE, with the frozen config)  ... --split test ...
Prediction format: dict  image_stem -> float32 array (n, 6) = [x1, y1, x2, y2, score, class] in ORIGINAL pixel coordinates.
"""
import argparse, glob, itertools, os, pickle, time
import cv2, numpy as np
from skimage.filters import frangi

import methods_all as MA
import methods_stage3 as MS

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CLASSES = ["crack", "dent", "missing-head", "paint-off", "scratch"]   # Innovation Hangar v2 order; overridden by data.yaml
SCORES = ["len", "contrast", "ridge", "combo"]


# ----------------------------------------------------------------------------------------------- dataset
def class_names(root):
    p = os.path.join(root, "data.yaml")
    if os.path.exists(p):
        try:
            import yaml
            n = yaml.safe_load(open(p)).get("names")
            if isinstance(n, dict): n = [n[k] for k in sorted(n)]
            if n: return [str(x) for x in n]
        except Exception: pass
    return CLASSES


def read_gt(label_path, W, H):
    """YOLO rows -> (n, 5) [cls, x1, y1, x2, y2] in pixels. Polygon rows (>5 numbers) become their tightest box,
    the same rule as the label repair. No duplicate removal (val/test are left as-is, like the shared evaluator)."""
    out = []
    if os.path.exists(label_path):
        for ln in open(label_path).read().splitlines():
            v = ln.split()
            if len(v) < 5: continue
            c = int(float(v[0])); a = np.array(v[1:], np.float64)
            if len(v) == 5:
                cx, cy, w, h = a; x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            else:
                xs, ys = a[0::2] * W, a[1::2] * H; x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            out.append([c, x1, y1, x2, y2])
    return np.array(out, np.float64).reshape(-1, 5)


def resolve_split(root, split):
    """Roboflow exports call the validation folder 'valid'; accept 'val' too."""
    if os.path.isdir(os.path.join(root, split)): return split
    alt = {"val": "valid", "valid": "val"}.get(split)
    return alt if alt and os.path.isdir(os.path.join(root, alt)) else split


def list_images(root, split):
    split = resolve_split(root, split)
    return sorted(p for p in glob.glob(os.path.join(root, split, "images", "*")) if p.lower().endswith(EXTS))


def load_gray(path, long_side):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE); H, W = g.shape
    s = 1.0
    if long_side:
        s = long_side / max(H, W)
        g = cv2.resize(g, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return g, s, (W, H)


# ----------------------------------------------------------------------------------------------- per-image artefacts
def _memo_last(fn):
    last = {}
    def wrapper(arr, **k):
        key = (arr.shape, hash(arr.tobytes()), tuple(sorted(k.items())))
        if last.get("key") != key: last["key"], last["val"] = key, fn(arr, **k)
        return last["val"]
    return wrapper
MA.frangi = _memo_last(MA.frangi)        # segment() and ridge_map() ask for the same Frangi response: compute it once per image


def ridge_map(gray):
    """Frangi vesselness on the denoised image, scaled by its own 99.5th percentile and stored as uint8 (0..255)."""
    r = MA.frangi(MA.denoise(gray) / 255.0, sigmas=range(1, 4), black_ridges=True)
    p = np.percentile(r, 99.5) + 1e-12
    return (np.clip(r / p, 0, 1) * 255).astype(np.uint8)


def artefacts(path, method, long_side, cache_dir):
    """gray, scale, (W,H), mask(bool), ridge(uint8). Mask and ridge are cached on disk so a sweep only pays once."""
    stem = os.path.splitext(os.path.basename(path))[0]
    g, s, wh = load_gray(path, long_side)
    mp = rp = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        mp = os.path.join(cache_dir, f"{stem}.{method}.{long_side}.npy"); rp = os.path.join(cache_dir, f"{stem}.ridge.{long_side}.npy")
    t_mask = None
    if mp and os.path.exists(mp): mask = np.unpackbits(np.load(mp), axis=None)[: g.size].reshape(g.shape).astype(bool)
    else:
        t0 = time.perf_counter(); mask = MS.METHODS[method](g) > 0; t_mask = time.perf_counter() - t0
        if mp: np.save(mp, np.packbits(mask))
    if rp and os.path.exists(rp): ridge = np.load(rp)
    else:
        ridge = ridge_map(g)
        if rp: np.save(rp, ridge)
    return g, s, wh, mask, ridge, t_mask


# ----------------------------------------------------------------------------------------------- mask -> scored boxes
def boxes_from_mask(mask, gray, ridge, scale, wh, merge, pad, min_px, max_box_frac):
    """Group mask pixels (dilate by `merge` px, connected components), then box + score each group.
    Returns (n, 4+len(SCORES)): x1,y1,x2,y2 in ORIGINAL pixels, then the raw evidence terms (len, contrast, ridge, combo)."""
    if not mask.any(): return np.zeros((0, 4 + len(SCORES)))
    H, Wd = mask.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(int(merge), 1) + 1,) * 2)
    n, lab = cv2.connectedComponents((cv2.dilate(mask.astype(np.uint8), k) > 0).astype(np.uint8), connectivity=8)
    g = gray.astype(np.float32); out = []
    for i in range(1, n):
        grp = (lab == i) & mask; ys, xs = np.nonzero(grp)
        if len(xs) < min_px: continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if (x2 - x1) * (y2 - y1) > max_box_frac * H * Wd: continue
        # evidence terms (fixed formulas, nothing fitted)
        sk_len = float(len(xs)) / 3.0                                  # ~ crack length in px: mask is ~3 px wide after dilation
        y0, y3, x0, x3 = max(y1 - 16, 0), min(y2 + 16, H), max(x1 - 16, 0), min(x2 + 16, Wd)
        gm = grp[y0:y3, x0:x3].astype(np.uint8)
        ring = (cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & ~(cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0)
        win = g[y0:y3, x0:x3]
        contrast = max(float(win[ring].mean() - win[gm > 0].mean()), 0.0) / 255.0 if ring.sum() >= 20 else 0.0
        rid = float(ridge[ys, xs].mean()) / 255.0
        combo = contrast * rid * np.log1p(sk_len)
        # box: group extent, padded by a fraction of its own side (>= 2 px), mapped back to original pixels
        px_, py_ = max(pad * (x2 - x1), 2), max(pad * (y2 - y1), 2)
        bx1, by1, bx2, by2 = [(x1 - px_) / scale, (y1 - py_) / scale, (x2 + px_) / scale, (y2 + py_) / scale]
        out.append([max(bx1, 0), max(by1, 0), min(bx2, wh[0]), min(by2, wh[1]), sk_len, contrast, rid, combo])
    return np.array(out, np.float64).reshape(-1, 4 + len(SCORES))


def to_detections(B, score_name):
    """Pick the evidence term, squash monotonically into (0.001, 1] (ranking is all AP uses), emit class 0 = crack."""
    if len(B) == 0: return np.zeros((0, 6), np.float32)
    f = np.maximum(B[:, 4 + SCORES.index(score_name)], 0)
    s = 0.001 + 0.999 * f / (f + 1.0 if score_name != "len" else f + 100.0)
    return np.column_stack([B[:, :4], s, np.zeros(len(B))]).astype(np.float32)


# ----------------------------------------------------------------------------------------------- evaluator (same recipe as the shared one)
def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ua = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :] - inter
    return inter / np.maximum(ua, 1e-9)


def tag_class(preds, gts, cls, thr=0.5, conf_floor=0.001):
    """Greedy matching by confidence for one class. Returns score, tp flag, image index per prediction, and GT count per image.
    A prediction matches the highest-IoU same-class GT in its image; it is a TP if IoU >= thr and that GT is still unused."""
    keys = list(gts)
    sc, tp, im = [], [], []
    n_gt = np.zeros(len(keys), int)
    for j, k in enumerate(keys):
        g = gts[k]; g = g[g[:, 0] == cls][:, 1:5]; n_gt[j] = len(g)
        p = preds.get(k, np.zeros((0, 6))); p = p[(p[:, 5] == cls) & (p[:, 4] >= conf_floor)]
        p = p[np.argsort(-p[:, 4], kind="stable")]
        used = np.zeros(len(g), bool); M = iou_mat(p[:, :4], g) if len(p) and len(g) else None
        for i in range(len(p)):
            ok = False
            if M is not None:
                m = int(M[i].argmax())
                if M[i, m] >= thr and not used[m]: used[m] = True; ok = True
            sc.append(p[i, 4]); tp.append(ok); im.append(j)
    return np.array(sc), np.array(tp, bool), np.array(im, int), n_gt


def ap_from(sc, tp, im, n_gt, w=None):
    """w = per-image weights (bootstrap). Returns (VOC all-point AP, 101-point AP)."""
    w = np.ones(len(n_gt)) if w is None else w
    npos = float((n_gt * w).sum())
    if npos == 0 or len(sc) == 0: return 0.0, 0.0
    o = np.argsort(-sc, kind="stable"); ww = w[im[o]]; t = tp[o]
    ctp = np.cumsum(ww * t); cfp = np.cumsum(ww * ~t)
    rec = ctp / npos; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    voc = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    r101 = np.linspace(0, 1, 101); pi = np.array([mpre[np.searchsorted(mrec, r, side="left")] if r <= mrec[-2] else 0.0 for r in r101])
    return voc, float(pi.mean())


def pr_curve(sc, tp, ng):
    """Cumulative precision/recall by descending confidence, plus the best-F1 operating point (the convention ultralytics
    uses for the P and R it reports, and the one the paper's tables use): P, R, F1, the confidence, and how many boxes are kept."""
    npos = float(ng.sum())
    if npos == 0 or len(sc) == 0: return np.zeros(0), np.zeros(0), dict(P=0.0, R=0.0, F1=0.0, conf=0.0, n_pred=0)
    o = np.argsort(-sc, kind="stable"); t = tp[o]; ctp = np.cumsum(t); cfp = np.cumsum(~t)
    rec = ctp / npos; prec = ctp / np.maximum(ctp + cfp, 1e-12); f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12); i = int(f1.argmax())
    return rec, prec, dict(P=float(prec[i]), R=float(rec[i]), F1=float(f1[i]), conf=float(sc[o][i]), n_pred=i + 1)


def evaluate(preds, gts, names, thr=0.5, n_boot=1000, seed=0):
    res = {}
    for c, nm in enumerate(names):
        sc, tp, im, ng = tag_class(preds, gts, c, thr)
        res[nm] = dict(zip(("voc", "p101"), ap_from(sc, tp, im, ng)), n_gt=int(ng.sum()), n_pred=int(len(sc)), _tag=(sc, tp, im, ng),
                       **{"op_" + k: v for k, v in pr_curve(sc, tp, ng)[2].items()})
    # crack bootstrap (image resampling with replacement, seed 0, same re-weighting trick as the shared bootstrap)
    sc, tp, im, ng = res[names[0]]["_tag"]; rng = np.random.default_rng(seed); n = len(ng); bs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); bs.append(ap_from(sc, tp, im, ng, w))
    bs = np.array(bs); res["_crack_ci"] = dict(voc=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), p101=np.percentile(bs[:, 1], [2.5, 97.5]).tolist())
    # diagnostic used for the zero-shot detectors: class ignored, top-100 boxes per image, real defects only
    best, size, cont = [], [], []
    for k, g in gts.items():
        gg = g[:, 1:5]; p = preds.get(k, np.zeros((0, 6))); p = p[np.argsort(-p[:, 4])][:100]
        for b in gg:
            best.append(iou_mat(b[None], p[:, :4]).max() if len(p) else 0.0)
            if len(p):
                ix = np.clip(np.minimum(p[:, 2], b[2]) - np.maximum(p[:, 0], b[0]), 0, None) * np.clip(np.minimum(p[:, 3], b[3]) - np.maximum(p[:, 1], b[1]), 0, None)
                cont.append(float((ix / np.maximum((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]), 1e-9)).max()))
            else: cont.append(0.0)
    best = np.array(best); cont = np.array(cont)
    res["_diag"] = dict(n_defects=len(best), hit_iou50=float((best >= 0.5).mean()) if len(best) else 0.0, median_best_iou=float(np.median(best)) if len(best) else 0.0,
                        hit_contained50=float((cont >= 0.5).mean()) if len(cont) else 0.0,
                        boxes_per_image=float(np.mean([len(v) for v in preds.values()])) if preds else 0.0)
    # same diagnostic restricted to real CRACKS (the only class this arm addresses), still class-ignoring on the prediction side
    bc, cc, sz = [], [], []
    for k, g in gts.items():
        p = preds.get(k, np.zeros((0, 6))); p = p[np.argsort(-p[:, 4])][:100]
        for b in g[g[:, 0] == 0][:, 1:5]:
            bc.append(iou_mat(b[None], p[:, :4]).max() if len(p) else 0.0)
            if len(p):
                ix = np.clip(np.minimum(p[:, 2], b[2]) - np.maximum(p[:, 0], b[0]), 0, None) * np.clip(np.minimum(p[:, 3], b[3]) - np.maximum(p[:, 1], b[1]), 0, None)
                cc.append(float((ix / np.maximum((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]), 1e-9)).max()))
            else: cc.append(0.0)
    bc, cc = np.array(bc), np.array(cc)
    res["_diag_crack"] = dict(n_defects=len(bc), hit_iou50=float((bc >= 0.5).mean()) if len(bc) else 0.0, median_best_iou=float(np.median(bc)) if len(bc) else 0.0,
                              hit_contained50=float((cc >= 0.5).mean()) if len(cc) else 0.0)
    return res


def print_report(res, names, tag=""):
    print(f"\n=== {tag} AP50 (IoU >= 0.5) ===")
    print(f"{'class':14s} {'n_gt':>6s} {'n_pred':>7s} {'VOC':>7s} {'101pt':>7s}")
    for nm in names:
        r = res[nm]; print(f"{nm:14s} {r['n_gt']:6d} {r['n_pred']:7d} {r['voc']:7.3f} {r['p101']:7.3f}")
    cr = res[names[0]]
    print(f"crack at best-F1 operating point (ultralytics / paper convention): P {cr['op_P']:.3f}  R {cr['op_R']:.3f}  F1 {cr['op_F1']:.3f}  (conf {cr['op_conf']:.3f}, {cr['op_n_pred']} boxes)")
    allv = np.mean([res[n]["voc"] for n in names]); all101 = np.mean([res[n]["p101"] for n in names])
    four = [n for n in names if n != "scratch"]
    print(f"{'All*':14s} {'':6s} {'':7s} {allv:7.3f} {all101:7.3f}   * mean over all classes with the unaddressed ones scored 0 (not comparable to the other arms)")
    print(f"{'4cls*':14s} {'':6s} {'':7s} {np.mean([res[n]['voc'] for n in four]):7.3f} {np.mean([res[n]['p101'] for n in four]):7.3f}")
    c = res["_crack_ci"]; print(f"crack AP50 95% CI (image bootstrap, 1000x):  VOC [{c['voc'][0]:.3f}, {c['voc'][1]:.3f}]   101pt [{c['p101'][0]:.3f}, {c['p101'][1]:.3f}]")
    dc = res["_diag_crack"]
    print(f"diagnostic, CRACKS only (class ignored on predictions, top-100/img): hit at IoU>=0.5 {dc['hit_iou50']:.1%} | contained (IoP>=0.5) {dc['hit_contained50']:.1%} | median best IoU {dc['median_best_iou']:.3f}   ({dc['n_defects']} cracks)")
    d = res["_diag"]
    print(f"diagnostic (class ignored, top-100/img): defects hit at IoU>=0.5: {d['hit_iou50']:.1%} | contained (IoP>=0.5): {d['hit_contained50']:.1%} | "
          f"median best IoU {d['median_best_iou']:.3f} | boxes/img {d['boxes_per_image']:.1f}   ({d['n_defects']} defects)")


# ----------------------------------------------------------------------------------------------- commands
def run_predictions(a, root, split, method, merge, pad, score, cache_dir, names=None):
    imgs = list_images(root, split); preds, gts, times = {}, {}, []
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        t0 = time.perf_counter()
        g, s, wh, mask, ridge, _ = artefacts(ip, method, a.long_side, cache_dir)
        B = boxes_from_mask(mask, g, ridge, s, wh, merge, pad, a.min_px, a.max_box_frac)
        preds[stem] = to_detections(B, score)
        times.append(time.perf_counter() - t0)
        gts[stem] = read_gt(os.path.join(root, resolve_split(root, split), "labels", stem + ".txt"), *wh)
    return preds, gts, times


def cmd_predict(a):
    names = class_names(a.root)
    # no on-disk cache unless --use-cache, so the reported ms/image covers the whole pipeline
    preds, gts, times = run_predictions(a, a.root, a.split, a.method, a.merge, a.pad, a.score, a.cache_dir if a.use_cache else None)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pickle.dump(dict(preds=preds, config={k: v for k, v in vars(a).items() if k != "fn"}, classes=names, sec_per_image=float(np.mean(times))), open(a.out, "wb"))
    print(f"wrote {a.out}  ({len(preds)} images, mean {1000 * np.mean(times):.0f} ms/image on CPU = {1 / np.mean(times):.1f} img/s)")
    res = evaluate(preds, gts, names); print_report(res, names, f"{a.split} | {a.method} merge={a.merge} pad={a.pad} score={a.score}")


def cmd_eval(a):
    names = class_names(a.root); d = pickle.load(open(a.pred, "rb")); preds = d["preds"] if "preds" in d else d
    gts = {os.path.splitext(os.path.basename(p))[0]: read_gt(os.path.join(a.root, resolve_split(a.root, a.split), "labels", os.path.splitext(os.path.basename(p))[0] + ".txt"),
                                                            *cv2.imread(p, cv2.IMREAD_GRAYSCALE).shape[::-1]) for p in list_images(a.root, a.split)}
    res = evaluate(preds, gts, names); print_report(res, names, f"{a.split}")
    if isinstance(d, dict) and "sec_per_image" in d: print(f"speed: {1000 * d['sec_per_image']:.0f} ms/image CPU ({1 / d['sec_per_image']:.1f} img/s)")


def cmd_sweep(a):
    if a.split != "val": print("NOTE: the protocol is to choose on val only; you passed --split", a.split)
    names = class_names(a.root); cache = a.cache_dir; rows = []
    methods = a.methods; print(f"sweep on {a.split}: {len(methods)} methods x {len(a.merges)} merges x {len(a.pads)} pads x {len(a.scores)} scores")
    imgs = list_images(a.root, a.split)
    # image-outer pass: denoise / Frangi / Canny are memoised per image, so all methods of one image share them
    for k, p in enumerate(imgs):
        for method in methods: artefacts(p, method, a.long_side, cache)
        if (k + 1) % 50 == 0: print(f"  prepared {k + 1}/{len(imgs)} images", flush=True)
    for method in methods:
        # artefacts are cached per (image, method); every grouping variant below reuses them
        art = [(os.path.splitext(os.path.basename(p))[0],) + artefacts(p, method, a.long_side, cache)[:5] for p in imgs]
        for merge, pad in itertools.product(a.merges, a.pads):
            Bs = {st: boxes_from_mask(m, g, r, s, wh, merge, pad, a.min_px, a.max_box_frac) for st, g, s, wh, m, r in art}
            gts = {st: read_gt(os.path.join(a.root, resolve_split(a.root, a.split), "labels", st + ".txt"), *wh) for st, g, s, wh, m, r in art}
            for score in a.scores:
                preds = {st: to_detections(B, score) for st, B in Bs.items()}
                sc, tp, im, ng = tag_class(preds, gts, 0, 0.5); voc, p101 = ap_from(sc, tp, im, ng)
                rows.append((voc, p101, method, merge, pad, score, int(len(sc))))
                print(f"  {method:11s} merge={merge:<3d} pad={pad:<4} score={score:8s} crack AP50 VOC {voc:.3f}  101pt {p101:.3f}  boxes {len(sc)}", flush=True)
    rows.sort(reverse=True); print("\nTOP 5 on", a.split)
    for r in rows[:5]: print(f"  VOC {r[0]:.3f} | 101pt {r[1]:.3f} | {r[2]} merge={r[3]} pad={r[4]} score={r[5]} | {r[6]} boxes")
    b = rows[0]; print(f"\nFREEZE THIS (chosen on {a.split}):  --method {b[2]} --merge {b[3]} --pad {b[4]} --score {b[5]}")
    import csv
    os.makedirs(os.path.dirname(a.sweep_csv) or ".", exist_ok=True)
    with open(a.sweep_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["crack_ap50_voc", "crack_ap50_101", "method", "merge", "pad", "score", "n_boxes"]); w.writerows(rows)
    print("wrote", a.sweep_csv)


# ----------------------------------------------------------------------------------------------- compare against your other arms + the paper
PAPER = [  # Aerospace 2025, 12, 356, Table 6 (Innovation Hangar v2 = their 'Dataset II'), ALL-class, tuned; speed from Sec. 5.1 (A100 GPU)
    ("MDPI YOLOv9, tuned (published)", 0.809, 0.637, 0.725, "66 FPS (A100)"),
    ("MDPI RT-DETR, tuned (published)", 0.794, 0.664, 0.716, "41 FPS (A100)"),
    ("MDPI YOLOv9, default (published)", 0.755, 0.587, 0.679, ""),
    ("MDPI RT-DETR, default (published)", 0.749, 0.693, 0.716, ""),
]


def hardware():
    import platform
    return f"{platform.processor() or platform.machine()} x{os.cpu_count()} cores, CPU only"


def _norm_stem(k): return os.path.splitext(os.path.basename(str(k)))[0]


def load_arm(path, key, sizes):
    """Read another arm's predictions into stem -> (n, 6) [x1, y1, x2, y2, score, class] in ORIGINAL pixels.
    Understood layouts per image: an (n,6) array in that order; a dict with boxes/scores/labels (aliases below);
    a list of [x1,y1,x2,y2,score,cls] rows. A pickle may wrap everything in {'preds': ...} or hold several models
    ({'model_name': {stem: ...}}; pick one with --arm name=path::model_name). Boxes with max value <= 1.5 are taken as
    normalised xyxy and scaled by the image size. If your pickle looks different, send me type(p), list(p)[:2], p[first_key]."""
    d = pickle.load(open(path, "rb"))
    if isinstance(d, tuple) and len(d) == 2: d = d[1]      # detection/preds/*.pkl = (gts, {model: {stem: (boxes, scores, classes)}})
    if isinstance(d, dict) and "preds" in d: d = d["preds"]
    if key:
        if key not in d: raise SystemExit(f"{path}: no key '{key}'. Keys: {list(d)[:12]}")
        d = d[key]
    out, warned = {}, False
    A = {"boxes": ("boxes", "bboxes", "xyxy", "box"), "scores": ("scores", "conf", "confidence", "score"), "cls": ("labels", "classes", "cls", "class_ids", "category_ids", "label")}
    for k, v in d.items():
        st = _norm_stem(k)
        if isinstance(v, dict):
            g = lambda names: next((v[n] for n in names if n in v), None)
            b, sc, c = g(A["boxes"]), g(A["scores"]), g(A["cls"])
            if b is None or sc is None or c is None: raise SystemExit(f"{path}: image '{k}' is a dict with keys {list(v)}; expected boxes/scores/labels (or aliases)")
            a = np.column_stack([np.asarray(b, float).reshape(-1, 4), np.asarray(sc, float).reshape(-1), np.asarray(c, float).reshape(-1)]) if len(np.asarray(sc).reshape(-1)) else np.zeros((0, 6))
        elif isinstance(v, tuple) and len(v) == 3:          # (boxes, scores, classes), the detection/ format
            b, sc, c = (np.asarray(x, float) for x in v)
            a = np.column_stack([b.reshape(-1, 4), sc.reshape(-1), c.reshape(-1)]) if sc.size else np.zeros((0, 6))
        else:
            a = np.asarray(v, float).reshape(-1, 6) if len(v) else np.zeros((0, 6))
        if len(a) and a[:, :4].max() <= 1.5 and st in sizes:
            a = a.copy(); W, H = sizes[st]; a[:, [0, 2]] *= W; a[:, [1, 3]] *= H
            if not warned: print(f"  [{os.path.basename(path)}] boxes look normalised (max <= 1.5): scaled by image size"); warned = True
        out[st] = a.astype(np.float32)
    miss = [st for st in sizes if st not in out]
    if len(miss) > 0.5 * len(sizes): raise SystemExit(f"{path}: only {len(sizes) - len(miss)}/{len(sizes)} images matched by file stem (e.g. dataset has '{next(iter(sizes))}', pickle has '{next(iter(out), None)}')")
    if miss: print(f"  [{os.path.basename(path)}] {len(miss)} images have no entry: treated as no detections")
    return out


def cmd_compare(a):
    names = class_names(a.root); imgs = list_images(a.root, a.split); sp = resolve_split(a.root, a.split)
    sizes, gts = {}, {}
    for p in imgs:
        st = _norm_stem(p); H, W = cv2.imread(p, cv2.IMREAD_GRAYSCALE).shape; sizes[st] = (W, H); gts[st] = read_gt(os.path.join(a.root, sp, "labels", st + ".txt"), W, H)
    arms = []   # (label, preds, sec_per_image or None)
    d = pickle.load(open(a.classical, "rb")); arms.append(("Classical (this work)", d["preds"], d.get("sec_per_image")))
    for spec in a.arm:
        lab, rest = spec.split("=", 1); path, _, key = rest.partition("::"); arms.append((lab, load_arm(path, key or None, sizes), None))
    speed = dict(x.split("=", 1) for x in (a.speed or []))
    rng = np.random.default_rng(0); n = len(gts); W_ = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.boot)]   # SAME resamples for every arm
    rows, tags = [], {}
    for lab, preds, spi in arms:
        res = evaluate(preds, gts, names, n_boot=2); sc, tp, im, ng = res[names[0]]["_tag"]; tags[lab] = (sc, tp, im, ng)
        allv = float(np.mean([res[x]["voc"] for x in names])); all101 = float(np.mean([res[x]["p101"] for x in names]))
        bv = np.array([ap_from(sc, tp, im, ng, w) for w in W_]); cr = res[names[0]]
        rows.append(dict(arm=lab, crack_voc=cr["voc"], crack_101=cr["p101"], ci_voc=np.percentile(bv[:, 0], [2.5, 97.5]), ci_101=np.percentile(bv[:, 1], [2.5, 97.5]),
                         P=cr["op_P"], R=cr["op_R"], F1=cr["op_F1"], all_voc=allv, all_101=all101, hit=res["_diag_crack"]["hit_iou50"], cont=res["_diag_crack"]["hit_contained50"],
                         med_iou=res["_diag_crack"]["median_best_iou"], fps=speed.get(lab, ""), spi=spi, bv=bv, tag=(sc, tp, im, ng)))
        rows[-1]["classical"] = lab.startswith("Classical")
    cls_ = rows[0]
    # ---- table
    L = [f"### Crack AP50 on {a.split} (IoU >= 0.5), shared recipe; classical arm has no other classes\n",
         "| Method | Crack AP50 (VOC) [95% CI] | Crack AP50 (101pt) | Crack P | Crack R | Crack F1 | All-class mAP50 (VOC / 101pt) | Cracks hit IoU>=0.5 | Cracks contained | Speed |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        allc = "n/a (crack-only)" if r["classical"] else f"{r['all_voc']:.3f} / {r['all_101']:.3f}"
        spd = (f"{1000 * r['spi']:.0f} ms/img, {hardware()}" if r["spi"] else (f"{r['fps']} FPS" if r["fps"] else "-"))
        L.append(f"| {r['arm']} | {r['crack_voc']:.3f} [{r['ci_voc'][0]:.3f}, {r['ci_voc'][1]:.3f}] | {r['crack_101']:.3f} | {r['P']:.3f} | {r['R']:.3f} | {r['F1']:.3f} | {allc} | {r['hit']:.1%} | {r['cont']:.1%} | {spd} |")
    L += ["", "P, R, F1 are taken at each arm's best-F1 confidence (the convention ultralytics and the paper use). 'Cracks hit' = share of real cracks with any top-100 box at IoU >= 0.5 (class ignored); 'contained' = IoP >= 0.5.", "",
          "### Published baseline (MDPI Aerospace 2025, Table 6, Innovation Hangar v2, ALL classes; no per-class AP reported)\n",
          "| Method | All-class P | All-class R | All-class mAP50 | Speed |", "|---|---|---|---|---|"]
    L += [f"| {m} | {p:.3f} | {r_:.3f} | {mp:.3f} | {sp_ or '-'} |" for m, p, r_, mp, sp_ in PAPER]
    L += ["", "The classical arm is NOT comparable with these rows (one class vs five; CPU vs A100). Compare it with the arms above, which share its split and evaluator.", ""]
    # ---- paired deltas
    key = "bv"; idx = 0 if a.interp == "voc" else 1
    L += [f"### Paired bootstrap, crack AP50 ({'VOC' if idx == 0 else '101pt'}): arm minus classical, {a.boot} shared resamples (seed 0)\n", "| Arm | Delta [95% CI] | P(delta <= 0) |", "|---|---|---|"]
    for r in rows[1:]:
        dv = r[key][:, idx] - cls_[key][:, idx]; lo, hi = np.percentile(dv, [2.5, 97.5])
        L.append(f"| {r['arm']} | {np.mean(r[key][:, idx]) - np.mean(cls_[key][:, idx]):+.3f} [{lo:+.3f}, {hi:+.3f}] | {(dv <= 0).mean():.3f} |")
    txt = "\n".join(L); print("\n" + txt)
    os.makedirs(os.path.dirname(a.out_md) or ".", exist_ok=True); open(a.out_md, "w").write(txt + "\n"); print("\nwrote", a.out_md)
    # ---- PR curve data + figure (crack)
    import csv; os.makedirs(os.path.dirname(a.pr_csv) or ".", exist_ok=True)
    with open(a.pr_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "recall", "precision"])
        for r in rows:
            rec, prec, _ = pr_curve(r["tag"][0], r["tag"][1], r["tag"][3]); step = max(len(rec) // 400, 1)
            for x, y in zip(rec[::step], prec[::step]): w.writerow([r["arm"], f"{x:.5f}", f"{y:.5f}"])
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        for r in rows:
            rec, prec, _ = pr_curve(r["tag"][0], r["tag"][1], r["tag"][3]); ax.plot(rec, prec, lw=2.2 if r["classical"] else 1.4, color="#555555" if r["classical"] else None, ls="--" if r["classical"] else "-", label=f"{r['arm']} (AP {r['crack_voc']:.3f})")
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_title(f"Crack precision-recall, {a.split}, IoU 0.5"); ax.legend(loc="upper right", fontsize=8); fig.tight_layout()
        fig.savefig(a.pr_png, dpi=200); print("wrote", a.pr_png, "and", a.pr_csv)
    except Exception as e: print("PR figure skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--root", required=True, help="dataset folder with {train,valid|val,test}/{images,labels}")
        p.add_argument("--split", default="val"); p.add_argument("--long-side", type=int, default=1024, help="working size (0 = native); Stage 3 radii were set at 1024")
        p.add_argument("--min-px", type=int, default=50); p.add_argument("--max-box-frac", type=float, default=1.0, help="drop groups whose box covers more than this share of the image")
        p.add_argument("--cache-dir", default=".classical_cache")
    p = sub.add_parser("predict"); common(p)
    p.add_argument("--method", default="union+s3x", choices=sorted(MS.METHODS)); p.add_argument("--merge", type=int, default=20); p.add_argument("--pad", type=float, default=0.25)
    p.add_argument("--score", default="combo", choices=SCORES); p.add_argument("--out", default="runs/classical_preds.pkl")
    p.add_argument("--use-cache", action="store_true", help="reuse cached masks (faster, but ms/image then excludes the segmentation)")
    p.set_defaults(fn=cmd_predict)
    p = sub.add_parser("eval"); common(p); p.add_argument("--pred", required=True); p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("sweep"); common(p)
    p.add_argument("--methods", nargs="+", default=["frangi", "canny", "union", "frangi+s3x", "canny+s3x", "union+s3x"])
    p.add_argument("--merges", nargs="+", type=int, default=[10, 20, 40]); p.add_argument("--pads", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    p.add_argument("--scores", nargs="+", default=SCORES); p.add_argument("--sweep-csv", default="runs/classical_sweep_val.csv"); p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("compare", help="crack-AP table: classical arm vs your other arms (+ published baseline rows), paired bootstrap, PR figure")
    p.add_argument("--root", required=True); p.add_argument("--split", default="val"); p.add_argument("--classical", required=True, help="pickle written by 'predict'")
    p.add_argument("--arm", action="append", default=[], help="NAME=path/to/preds.pkl  (optionally NAME=path::model_key); repeat per arm")
    p.add_argument("--speed", action="append", default=[], help="NAME=FPS for the arms (printed in the speed column)"); p.add_argument("--interp", default="voc", choices=["voc", "p101"])
    p.add_argument("--boot", type=int, default=1000); p.add_argument("--out-md", default="runs/classical_vs_arms.md"); p.add_argument("--pr-csv", default="runs/crack_pr_compare.csv"); p.add_argument("--pr-png", default="runs/crack_pr_compare.png")
    p.set_defaults(fn=cmd_compare)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()