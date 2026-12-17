"""Box-level evaluation on the pulled aircraft dataset - fast version (parallel + prediction cache). No hand-traced masks.

    python -W ignore aircraft_box_eval.py --split valid                          # all methods in DEFAULT_METHODS, parallel
    python -W ignore aircraft_box_eval.py --split valid --workers 8 --save 10
    python -W ignore aircraft_box_eval.py --split valid --methods union union+s3
    python -W ignore aircraft_box_eval.py --split valid --only-crack             # skip images with no crack label (fastest)
    python -W ignore aircraft_box_eval.py --split valid --max-nocrack 30         # keep only 30 of the no-crack images

Metrics (crack images = images with >= 1 crack box; boxes widened by --margin px):
  box_recall, fp_px, pix_precision, comp_precision, fp_nocrack_cov, + component confusion (crack/dent/scratch/.../background)
Speed-ups: (1) the methods come from aircraft_evaluation.py (--module), (2) images run in parallel (--workers),
(3) predictions are cached to .pred_cache/ so re-running with a different --margin/--min-px is almost instant.
The cache key is a hash of the methods file + long-side. If you edit OTHER files that a method uses, run with --no-cache.
"""
import argparse, csv, glob, hashlib, importlib, os, sys, time
from collections import Counter
from multiprocessing import get_context
import cv2, numpy as np, yaml

DATASET = "aircraft-skin-defects-merged-final-1"
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
G = {}   # shared state, set in main() BEFORE the worker pool forks


def class_names(dataset):
    n = yaml.safe_load(open(f"{dataset}/data.yaml"))["names"]
    return {int(k): str(v) for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}


def read_polys(path, W, H):
    out = []
    for ln in open(path).read().strip().splitlines():
        v = ln.split()
        if len(v) < 5: continue
        c, f = int(float(v[0])), np.array(v[1:], float)
        if len(f) == 4:
            x, y, w, h = f
            pts = np.array([[x - w/2, y - h/2], [x + w/2, y - h/2], [x + w/2, y + h/2], [x - w/2, y + h/2]])
        else:
            pts = f.reshape(-1, 2)
        out.append((c, pts * [W, H]))
    return out


def has_crack_label(lp, crack):
    if not os.path.exists(lp): return False
    return any(ln.split() and int(float(ln.split()[0])) in crack for ln in open(lp).read().strip().splitlines())


def has_any_label(lp):
    """True if the label file exists and has at least one annotation line (any class)."""
    return os.path.exists(lp) and any(ln.split() for ln in open(lp).read().splitlines())


def load(path, long_side):
    g0 = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    if not long_side: return g0, 1.0
    s = long_side / max(g0.shape)
    return cv2.resize(g0, (round(g0.shape[1] * s), round(g0.shape[0] * s)), interpolation=cv2.INTER_AREA), s


def get_pred(name, fn, gray, stem):
    cd = G["cache_dir"]
    if cd:
        p = f"{cd}/{name.replace('+', '_')}/{stem}.png"
        if os.path.exists(p):
            m = cv2.imread(p, 0)
            if m is not None and m.shape == gray.shape: return m > 0
    pred = fn(gray) > 0
    if cd:
        os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, pred.astype(np.uint8) * 255)
    return pred


def process(task):
    a, METHODS, names, crack = G["args"], G["methods"], G["names"], G["crack"]
    ip, lp, save = task["path"], task["label"], task["save"]
    stem = os.path.splitext(os.path.basename(ip))[0]
    H0, W0 = cv2.imread(ip).shape[:2]
    polys = read_polys(lp, W0, H0) if os.path.exists(lp) else []
    gray, s = load(ip, a.long_side)
    mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.margin + 1,) * 2)
    cls_mask = {}
    for c, p in polys:
        cls_mask.setdefault(c, np.zeros(gray.shape, np.uint8)); cv2.fillPoly(cls_mask[c], [(p * s).astype(np.int32)], 1)
    cls_mask = {c: cv2.dilate(m, mk) for c, m in cls_mask.items()}
    crack_m = np.zeros(gray.shape, np.uint8)
    for c in crack:
        if c in cls_mask: crack_m |= cls_mask[c]
    crack_boxes = []
    for c, p in polys:
        if c in crack:
            b = np.zeros(gray.shape, np.uint8); cv2.fillPoly(b, [(p * s).astype(np.int32)], 1); crack_boxes.append(cv2.dilate(b, mk) > 0)
    has_crack = len(crack_boxes) > 0
    out = dict(stem=stem, T={}, comp={}, rows=[]); panels = [cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)]
    order = [(c, m) for c, m in cls_mask.items() if c not in crack] + [(c, m) for c, m in cls_mask.items() if c in crack]
    for name, fn in METHODS.items():
        pred = get_pred(name, fn, gray, stem); t = Counter(); cc = Counter(); t["images"] = 1
        if has_crack:
            t["crack_images"] = 1; t["crack_boxes"] = len(crack_boxes)
            t["boxes_hit"] = sum(int((pred & b).sum() >= a.min_px) for b in crack_boxes)
            t["pred_px"] = int(pred.sum()); t["pred_in_crack"] = int((pred & (crack_m > 0)).sum()); t["fp_px"] = int((pred & ~(crack_m > 0)).sum())
        else:
            t["nocrack_images"] = 1; t["nocrack_px"] = int(pred.sum()); t["nocrack_total"] = pred.size
        n, lab = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
        if n > 1:
            area = np.bincount(lab.ravel(), minlength=n).astype(float); area[0] = 1
            best = np.full(n, "background", dtype=object); best_f = np.zeros(n)
            for c, m in order:                              # crack last so it wins ties
                f = np.bincount(lab[m > 0], minlength=n) / area
                upd = (f >= 0.3) & (f >= best_f); best[upd] = "crack" if c in crack else names[c]; best_f[upd] = f[upd]
            for k in range(1, n):
                cc[best[k]] += 1; t["comps"] += 1; t["comps_crack"] += int(best[k] == "crack")
        out["T"][name] = t; out["comp"][name] = cc
        out["rows"].append(dict(image=stem, method=name, has_crack=has_crack, pred_px=int(pred.sum()),
                                fp_px=int((pred & ~(crack_m > 0)).sum()) if has_crack else int(pred.sum())))
        if save:
            o = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR); o[pred] = (0, 0, 255)
            for c, m in cls_mask.items():
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(o, cnts, -1, (0, 255, 0) if c in crack else (0, 255, 255), 2)
            cv2.putText(o, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2); panels.append(o)
    if save: cv2.imwrite(f"{a.out}/{a.split}_{stem[:50]}.png", np.hstack(panels))
    return out


def cache_key(mod, long_side):
    """Hash of the methods module AND any files it lists in CACHE_FILES, so editing a listed file invalidates the cache."""
    h = hashlib.sha1()
    for f in [mod.__file__] + list(getattr(mod, "CACHE_FILES", [])):
        h.update(open(f, "rb").read())
    return f".pred_cache/{h.hexdigest()[:8]}_{long_side}"


def init_worker():
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET); ap.add_argument("--split", default="valid")
    ap.add_argument("--module", default="aircraft_evaluation", help="python module defining METHODS (and optional DEFAULT_METHODS)")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=0, help="first N images only (0 = all)")
    ap.add_argument("--drop-empty", action="store_true", help="drop images with a missing/empty label file (keeps images labelled only with other defects)")
    ap.add_argument("--only-crack", action="store_true"); ap.add_argument("--max-nocrack", type=int, default=-1, help="-1 = all")
    ap.add_argument("--long-side", type=int, default=1024); ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--min-px", type=int, default=20); ap.add_argument("--save", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 2) - 1, 8)))
    ap.add_argument("--no-cache", action="store_true"); ap.add_argument("--out", default="results_box")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    mod = importlib.import_module(a.module)
    wanted = a.methods or getattr(mod, "DEFAULT_METHODS", list(mod.METHODS))
    bad = [m for m in wanted if m not in mod.METHODS]
    if bad: sys.exit(f"unknown methods {bad}; available: {list(mod.METHODS)}")
    methods = {m: mod.METHODS[m] for m in wanted}
    names = class_names(a.dataset); crack = {i for i, n in names.items() if "crack" in n.lower()}
    print("classes:", names, "| crack ids:", crack, "\nmethods:", list(methods))

    imgs = sorted(p for p in glob.glob(f"{a.dataset}/{a.split}/images/*") if p.lower().endswith(EXTS))
    if a.n: imgs = imgs[:a.n]
    if a.drop_empty:
        n0 = len(imgs); imgs = [p for p in imgs if has_any_label(f"{a.dataset}/{a.split}/labels/{os.path.splitext(os.path.basename(p))[0]}.txt")]
        print(f"--drop-empty: kept {len(imgs)} of {n0} images")
    tasks = []
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]; lp = f"{a.dataset}/{a.split}/labels/{stem}.txt"
        tasks.append(dict(path=ip, label=lp, has=has_crack_label(lp, crack), save=False))
    crack_tasks = [t for t in tasks if t["has"]]; nocrack = [t for t in tasks if not t["has"]]
    if a.only_crack: nocrack = []
    elif a.max_nocrack >= 0 and len(nocrack) > a.max_nocrack:
        idx = np.linspace(0, len(nocrack) - 1, a.max_nocrack).round().astype(int) if a.max_nocrack else []
        nocrack = [nocrack[i] for i in idx]
    for t in crack_tasks[:a.save]: t["save"] = True
    tasks = crack_tasks + nocrack
    print(f"{len(crack_tasks)} crack images + {len(nocrack)} no-crack images = {len(tasks)} to process, {a.workers} worker(s)")

    cache_dir = None if a.no_cache else cache_key(mod, a.long_side)
    G.update(args=a, methods=methods, names=names, crack=crack, cache_dir=cache_dir)

    T = {m: Counter() for m in methods}; comp_cls = {m: Counter() for m in methods}; rows = []; t0 = time.time()
    def collect(r, i):
        for m in methods: T[m].update(r["T"][m]); comp_cls[m].update(r["comp"][m])
        rows.extend(r["rows"])
        if i % 10 == 0 or i == len(tasks):
            el = time.time() - t0; print(f"  {i}/{len(tasks)}  {el:.0f}s elapsed, ~{el / i * (len(tasks) - i):.0f}s left", flush=True)
    if a.workers > 1 and sys.platform.startswith("linux") and len(tasks) > 1:
        with get_context("fork").Pool(a.workers, initializer=init_worker) as pool:
            for i, r in enumerate(pool.imap_unordered(process, tasks, chunksize=1), 1): collect(r, i)
    else:
        for i, tk in enumerate(tasks, 1): collect(process(tk), i)

    summ = []
    for name, t in T.items():
        d = dict(method=name, images=t["images"], crack_images=t["crack_images"], crack_boxes=t["crack_boxes"],
                 box_recall=t["boxes_hit"] / max(t["crack_boxes"], 1), fp_px=t["fp_px"],
                 pix_precision=t["pred_in_crack"] / max(t["pred_px"], 1), comp_precision=t["comps_crack"] / max(t["comps"], 1),
                 fp_nocrack_cov=(t["nocrack_px"] / t["nocrack_total"]) if t["nocrack_total"] else float("nan"))
        summ.append(d); print("\n", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
        print("  predicted components by what they overlap:", dict(comp_cls[name].most_common()))
    sm = {d["method"]: d for d in summ}
    pairs = [(b, m) for m in sm for b in sm if m.startswith(b + "+")]
    if pairs:
        print("\nABLATION vs base method   (targets: fp_px reduction >= 40%, box_recall loss <= 5% relative)")
        for b, m in pairs:
            fr = 1 - sm[m]["fp_px"] / max(sm[b]["fp_px"], 1); lo = sm[b]["box_recall"] - sm[m]["box_recall"]
            print(f"  {m:12s} vs {b:7s}: fp_px {sm[b]['fp_px']:>8} -> {sm[m]['fp_px']:>8} ({fr:+.1%} reduction) | "
                  f"box_recall {sm[b]['box_recall']:.3f} -> {sm[m]['box_recall']:.3f} (loss {lo:+.3f} abs, {lo / max(sm[b]['box_recall'], 1e-9):+.1%} rel) | "
                  f"comp_precision {sm[b]['comp_precision']:.3f} -> {sm[m]['comp_precision']:.3f} | "
                  f"nocrack_cov {sm[b]['fp_nocrack_cov']:.4f} -> {sm[m]['fp_nocrack_cov']:.4f}")
    rows.sort(key=lambda r: (r["image"], r["method"]))
    for fn_, data in ((f"{a.split}_summary.csv", summ), (f"{a.split}_per_image.csv", rows)):
        with open(f"{a.out}/{fn_}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f"\ndone in {time.time() - t0:.0f}s, wrote {a.out}")


if __name__ == "__main__":
    main()
