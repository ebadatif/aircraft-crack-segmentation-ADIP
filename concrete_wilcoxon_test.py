import csv
from scipy.stats import wilcoxon
import numpy as np

rows = list(csv.DictReader(open("concrete_per_image.csv")))
for metric in ["diceS", "clDice"]:
    u = np.array([float(r[f"union_{metric}"]) for r in rows])
    b = np.array([float(r[f"blackhat_{metric}"]) for r in rows])
    stat, p = wilcoxon(b, u)
    wins = int((b > u).sum()); losses = int((b < u).sum())
    print(f"{metric}: median diff {np.median(b - u):+.4f}, p = {p:.2e}, "
          f"black-hat wins {wins}/{len(rows)}, loses {losses}")