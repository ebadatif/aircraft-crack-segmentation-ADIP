"""Score every model and every max-fusion on validation and test with the shared evaluator.

Prints, per split: VOC and 101-point AP50 (all-class and crack), per-class 101-point AP50,
and 95% paired-bootstrap intervals (1000 resamples of images, seed 0). Then the headline
test: is the final fusion better than each of its members (crack AP50, VOC)?
Writes results/scores_val.csv and results/scores_test.csv.

The final system was frozen on validation: "fusion" = max fusion of YOLO26s-TTA + RF-DETR-L.

Run:  python fuse_eval.py
"""
import csv, os
import numpy as np
import evaluate as E

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

os.makedirs("results", exist_ok=True)
FUSIONS = {
    "fusion":          ["yolo26s_tta", "rfdetr_l"],
    "max_tta+m":       ["yolo26s_tta", "rfdetr_m"],
    "max_m+l":         ["rfdetr_m", "rfdetr_l"],
    "max_tta+m+l":     ["yolo26s_tta", "rfdetr_m", "rfdetr_l"],
    "max_26m+l":       ["yolo26m_tta", "rfdetr_l"],
}

for split in ["val", "test"]:
    gts, P = E.load("preds/" + split + "_preds.pkl")
    for name, members in FUSIONS.items():
        if all(m in P for m in members):
            P[name] = E.fuse([P[m] for m in members])
    stems = sorted(gts)
    k = len(stems)

    print("\n" + "=" * 100)
    print(split.upper(), "-", k, "images")
    print("%-14s %8s %9s %8s %9s | %6s %6s %6s %6s | %-20s %-20s" % (
        "method", "VOC all", "VOC crack", "101 all", "101 crack", "dent", "m-head", "paint", "scratch", "all-class 95% CI", "crack 95% CI"))

    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, k, k), minlength=k).astype(float) for _ in range(1000)]
    matches = {}
    rows = []
    for name in P:
        ms = [E.match(gts, P[name], c) for c in range(5)]
        matches[name] = ms
        voc = [E.ap(m) for m in ms]
        p101 = [E.ap(m, mode="101") for m in ms]
        all_b = [np.nanmean([E.ap(m, w) for m in ms]) for w in draws]   # a resample can miss a rare class (7 test scratch boxes)
        crk_b = [E.ap(ms[0], w) for w in draws]
        ci_all = (np.percentile(all_b, 2.5), np.percentile(all_b, 97.5))
        ci_crk = (np.percentile(crk_b, 2.5), np.percentile(crk_b, 97.5))
        print("%-14s %8.3f %9.3f %8.3f %9.3f | %6.3f %6.3f %6.3f %6.3f | [%.3f, %.3f]       [%.3f, %.3f]" % (
            name, np.mean(voc), voc[0], np.mean(p101), p101[0], p101[1], p101[2], p101[3], p101[4],
            ci_all[0], ci_all[1], ci_crk[0], ci_crk[1]))
        rows.append([name, round(np.mean(voc), 4), round(voc[0], 4), round(np.mean(p101), 4)] +
                    [round(a, 4) for a in p101] + [round(ci_all[0], 4), round(ci_all[1], 4), round(ci_crk[0], 4), round(ci_crk[1], 4)])

    f = open("results/scores_" + split + ".csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["method", "voc_all", "voc_crack", "p101_all", "p101_crack", "p101_dent", "p101_missing_head",
                "p101_paint_off", "p101_scratch", "all_ci_lo", "all_ci_hi", "crack_ci_lo", "crack_ci_hi"])
    w.writerows(rows)
    f.close()

    print("\nfusion vs each member, crack AP50 (VOC), paired bootstrap:")
    for member in FUSIONS["fusion"]:
        d, lo, hi, p = E.boot(matches["fusion"][0], matches[member][0])
        print("  fusion - %-12s %+.3f  95%% CI [%+.3f, %+.3f]  P(diff <= 0) = %.3f" % (member, d, lo, hi, p))
