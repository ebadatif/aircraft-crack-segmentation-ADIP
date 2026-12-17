"""Burst-level Wilcoxon signed-rank test for the aircraft results.

Reads aircraft_per_image.csv (one row per image+method). Because the 138 photos are
only ~30 physical cracks shot several times, we first average each metric per BURST,
then test on the burst means -- so one crack counts once, not six times.

For each method pair it prints, per metric: median(variant - base), the p-value, and
how many bursts the variant wins / loses. Stage 3's claim is precision UP with recall
barely moving, so watch the precision and recall rows for the +s3 pairs.
"""
import csv, collections
import numpy as np
from scipy.stats import wilcoxon

CSV = "aircraft_per_image.csv"
METRICS = ["dice_strict", "cldice", "precision", "recall", "f1"]
PAIRS = [("union", "union+s3"),
         ("blackhat", "blackhat+s3"),
         ("union", "blackhat")]


def burst_means(rows):
    # {(method, metric): {burst: mean over that burst's images}}
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        for m in METRICS:
            acc[(r["method"], m)][int(r["burst"])].append(float(r[m]))
    return {k: {b: float(np.mean(v)) for b, v in d.items()} for k, d in acc.items()}


def main():
    rows = list(csv.DictReader(open(CSV)))
    bm = burst_means(rows)
    methods = sorted(set(r["method"] for r in rows))
    print(f"methods in file: {methods}")

    for base, var in PAIRS:
        if base not in {r["method"] for r in rows} or var not in {r["method"] for r in rows}:
            print(f"\n[skip] {var} vs {base}: one of them wasn't run")
            continue
        print(f"\n=== {var}  vs  {base}  (diff = {var} - {base}, per burst) ===")
        print(f"{'metric':12s} {'median':>9} {'p':>10} {'wins':>6} {'losses':>7}")
        for m in METRICS:
            db = bm[(base, m)]; dv = bm[(var, m)]
            bursts = sorted(set(db) & set(dv))
            diffs = np.array([dv[b] - db[b] for b in bursts])
            wins = int((diffs > 0).sum()); losses = int((diffs < 0).sum())
            if np.allclose(diffs, 0):
                print(f"{m:12s} {0.0:9.4f} {'n/a (all 0)':>10} {wins:6d} {losses:7d}")
                continue
            try:
                _, p = wilcoxon(diffs)
                p = f"{p:.2e}"
            except ValueError as e:
                p = f"n/a ({e})"
            print(f"{m:12s} {np.median(diffs):+9.4f} {p:>10} {wins:6d} {losses:7d}")
        print(f"   (bursts compared: {len(bursts)})")


if __name__ == "__main__":
    main()