"""Paper figures from the saved predictions (no GPU, no images needed).

  figures/crack_pr_{val,test}       crack precision-recall curves (VOC AP in the legend)
  figures/ap_bars_{val,test}        all-class and crack AP50 per method
  figures/bootstrap_ci_{val,test}   95% paired-bootstrap intervals, all-class and crack
  figures/diversity_gain            fusion gain vs disagreement, 9 pairs + 3 held-out pairs
  figures/multi_member              fused crack AP50 of every 2/3/4-member subset on test

Colours: one fixed colour per model, the same in every figure.

Run:  python figures.py
"""
import os
from itertools import combinations
import numpy as np
import matplotlib
import matplotlib.lines
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import evaluate as E

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c", "axes.spines.top": False,
                     "axes.spines.right": False})
COLOR = {"yolo26s": "#7fb2ec", "yolo26s_tta": "#257de0", "yolo26m_tta": "#ec4647", "rfdetr_m": "#6a4ce2",
         "rfdetr_l": "#f47230", "fusion": "#00b894"}
LABEL = {"yolo26s": "YOLO26s", "yolo26s_tta": "YOLO26s + TTA", "yolo26m_tta": "YOLO26m + TTA",
         "rfdetr_m": "RF-DETR-M", "rfdetr_l": "RF-DETR-L", "fusion": "Fusion (final)"}
CRACK = 0

for split in ["val", "test"]:
    gts, P = E.load("preds/" + split + "_preds.pkl")
    P["fusion"] = E.fuse([P["yolo26s_tta"], P["rfdetr_l"]])
    methods = [m for m in ["yolo26s", "yolo26s_tta", "yolo26m_tta", "rfdetr_m", "rfdetr_l", "fusion"] if m in P]
    ms = {m: [E.match(gts, P[m], c) for c in range(5)] for m in methods}

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for m in methods:
        mm = ms[m][CRACK]
        tpc = np.cumsum(mm["tp"])
        fpc = np.cumsum(1 - mm["tp"])
        rec = tpc / mm["npos"].sum()
        prec = np.flip(np.maximum.accumulate(np.flip(tpc / np.maximum(tpc + fpc, 1e-9))))
        ax.plot(rec, prec, color=COLOR[m], lw=2.6 if m == "fusion" else 1.8,
                label="%s  (AP %.3f)" % (LABEL[m], E.ap(mm)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Crack: precision-recall (%s)" % ("validation" if split == "val" else "test"), loc="left")
    ax.grid(color="#e7e7e7", lw=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/crack_pr_" + split + ".png", dpi=200, bbox_inches="tight")
    plt.savefig("figures/crack_pr_" + split + ".pdf", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(methods) + 1.5), sharey=True)
    y = np.arange(len(methods))
    for a_i, title in enumerate(["All-class AP50", "Crack AP50"]):
        vals = [np.mean([E.ap(x) for x in ms[m]]) if a_i == 0 else E.ap(ms[m][CRACK]) for m in methods]
        ax = axes[a_i]
        ax.barh(y, vals, height=0.6, color=[COLOR[m] for m in methods], edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, "%.3f" % v, va="center", fontsize=10, color="#0b0b0b")
        ax.set_xlim(0, 1)
        ax.set_title(title + " (VOC)", loc="left")
        ax.grid(axis="x", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[m] for m in methods])
    axes[0].invert_yaxis()
    plt.tight_layout()
    plt.savefig("figures/ap_bars_" + split + ".png", dpi=200, bbox_inches="tight")
    plt.savefig("figures/ap_bars_" + split + ".pdf", bbox_inches="tight")
    plt.close()

    ci_methods = [m for m in ["yolo26s_tta", "rfdetr_m", "rfdetr_l", "fusion"] if m in P]
    k = len(gts)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, k, k), minlength=k).astype(float) for _ in range(1000)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a_i, title in enumerate(["All-class AP50, 95% CI", "Crack AP50, 95% CI"]):
        ax = axes[a_i]
        for i, m in enumerate(ci_methods):
            if a_i == 0:
                pt = np.mean([E.ap(x) for x in ms[m]])
                b = [np.nanmean([E.ap(x, w) for x in ms[m]]) for w in draws]
            else:
                pt = E.ap(ms[m][CRACK])
                b = [E.ap(ms[m][CRACK], w) for w in draws]
            lo, hi = np.percentile(b, [2.5, 97.5])
            ax.plot([lo, hi], [i, i], color=COLOR[m], lw=3, solid_capstyle="round")
            ax.plot(pt, i, "o", color=COLOR[m], ms=9, mec="white", mew=2)
            ax.text(hi + 0.008, i, "%.3f [%.3f, %.3f]" % (pt, lo, hi), va="center", fontsize=9, color="#0b0b0b")
        ax.set_xlim(0.55, 0.95)
        ax.set_title(title + (" (validation)" if split == "val" else " (test)"), loc="left")
        ax.grid(axis="x", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(ci_methods)))
    axes[0].set_yticklabels([LABEL[m] for m in ci_methods])
    axes[0].invert_yaxis()
    plt.tight_layout()
    plt.savefig("figures/bootstrap_ci_" + split + ".png", dpi=200, bbox_inches="tight")
    plt.savefig("figures/bootstrap_ci_" + split + ".pdf", bbox_inches="tight")
    plt.close()
    print(split, "PR curves, AP bars and CI chart saved")

gv, Pv = E.load("preds/val_preds.pkl")
gt, Pt = E.load("preds/test_preds.pkl")
data = {"val": (gv, Pv), "test": (gt, Pt)}
PAIRS = [("val", "yolo26s_tta", "rfdetr_l"), ("val", "yolo26s_tta", "rfdetr_m"), ("val", "rfdetr_m", "rfdetr_l"),
         ("test", "yolo26s_tta", "rfdetr_l"), ("test", "yolo26s_tta", "rfdetr_m"), ("test", "yolo26s", "rfdetr_l"),
         ("test", "yolo26s", "rfdetr_m"), ("test", "rfdetr_m", "rfdetr_l"), ("test", "yolo26s", "yolo26s_tta")]
HELD_OUT = [("val", "yolo26m_tta", "rfdetr_l"), ("val", "yolo26m_tta", "rfdetr_m"), ("val", "yolo26s_tta", "yolo26m_tta")]
KIND_COLOR = {"cnn_tr": "#257de0", "tr_tr": "#f47230", "cnn_cnn": "#5c5c5c"}
pts = []
for split, a, b in PAIRS + HELD_OUT:
    g, P = data[split]
    gain = E.ap(E.match(g, E.fuse([P[a], P[b]]), CRACK)) - max(E.ap(E.match(g, P[a], CRACK)), E.ap(E.match(g, P[b], CRACK)))
    dis = float((E.hits(g, P[a], CRACK) != E.hits(g, P[b], CRACK)).mean())
    ta = "yolo" in a
    tb = "yolo" in b
    kind = "cnn_tr" if ta != tb else ("cnn_cnn" if ta else "tr_tr")
    pts.append((split, a, b, dis, gain, kind, (split, a, b) in HELD_OUT))

fig, ax = plt.subplots(figsize=(7, 5))
D = np.array([p[3] for p in pts if not p[6]])
G = np.array([p[4] for p in pts if not p[6]])
s, c = np.polyfit(D, G, 1)
xs = np.linspace(0.03, 0.18, 50)
ax.plot(xs, s * xs + c, color="#8f8f8f", lw=1.2, ls="--", zorder=1, label="least-squares line (9 pairs)")
ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
for split, a, b, dis, gain, kind, held in pts:
    ax.scatter(dis, gain, s=70, zorder=3, marker="o" if split == "test" else "s",
               facecolor="white" if held else KIND_COLOR[kind], edgecolor=KIND_COLOR[kind], linewidth=2)
for kind, name in [("cnn_tr", "CNN x transformer"), ("tr_tr", "transformer x transformer"), ("cnn_cnn", "CNN x CNN")]:
    ax.scatter([], [], s=70, color=KIND_COLOR[kind], label=name)
ax.scatter([], [], s=70, marker="o", facecolor="#8f8f8f", edgecolor="#8f8f8f", label="test pair")
ax.scatter([], [], s=70, marker="s", facecolor="#8f8f8f", edgecolor="#8f8f8f", label="validation pair")
ax.scatter([], [], s=70, marker="s", facecolor="white", edgecolor="#5c5c5c", linewidth=2, label="held out (YOLO26m, val)")
ax.set_xlabel("Disagreement: share of crack boxes found by exactly one detector")
ax.set_ylabel("Fusion gain over the better member (crack AP50)")
ax.grid(color="#e7e7e7", lw=0.8)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
plt.tight_layout()
plt.savefig("figures/diversity_gain.png", dpi=300, bbox_inches="tight")
plt.savefig("figures/diversity_gain.pdf", bbox_inches="tight")
plt.close()
print("diversity_gain saved")

models = ["yolo26s", "yolo26s_tta", "rfdetr_m", "rfdetr_l"]
short = {"yolo26s": "Y", "yolo26s_tta": "Yt", "rfdetr_m": "Rm", "rfdetr_l": "Rl"}
hv = {m: E.hits(gt, Pt[m], CRACK) for m in models}
single = max(E.ap(E.match(gt, Pt[m], CRACK)) for m in models)
res = []
for k in [2, 3, 4]:
    for combo in combinations(models, k):
        res.append((" + ".join(short[m] for m in combo), k,
                    E.ap(E.match(gt, E.fuse([Pt[m] for m in combo]), CRACK)),
                    np.mean([(hv[x] != hv[y]).mean() for x, y in combinations(combo, 2)])))
res.sort(key=lambda r: r[2])
fig, ax = plt.subplots(figsize=(7.5, 5.0))
size_color = {2: "#4a90e2", 3: "#1c4e8a", 4: "#0b0b0b"}
size_marker = {2: "o", 3: "s", 4: "D"}
for i, r in enumerate(res):
    ax.plot([0.70, r[2]], [i, i], color="#e7e7e7", lw=1.0, zorder=1)
    ax.scatter(r[2], i, s=60, marker=size_marker[r[1]], color=size_color[r[1]], zorder=3)
    ax.text(1.02, i, "%.3f" % r[2], transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#0b0b0b")
    ax.text(1.12, i, "%.3f" % r[3], transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#5c5c5c")
ax.text(1.02, len(res) - 0.2, "AP50", transform=ax.get_yaxis_transform(), fontsize=9, color="#0b0b0b", weight="bold")
ax.text(1.12, len(res) - 0.2, "disagr.", transform=ax.get_yaxis_transform(), fontsize=9, color="#5c5c5c", weight="bold")
ax.axvline(single, color="#8f8f8f", lw=1.2, ls="--", zorder=0)
ax.text(single - 0.001, -0.95, "best single model (%.3f)" % single, fontsize=8.5, color="#5c5c5c", ha="right")
ax.set_yticks(range(len(res)))
ax.set_yticklabels([r[0] for r in res])
ax.set_ylim(-1.4, len(res) + 0.2)
ax.set_xlim(0.72, 0.785)
ax.set_xlabel("Fused crack AP50 on test (VOC)")
ax.legend(handles=[matplotlib.lines.Line2D([], [], ls="", marker=size_marker[k_], color=size_color[k_], markersize=7, label="%d members" % k_) for k_ in [2, 3, 4]],
          loc="lower right", frameon=False, fontsize=9)
ax.grid(axis="x", color="#f0f0f0", lw=0.8)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig("figures/multi_member.png", dpi=300, bbox_inches="tight")
plt.savefig("figures/multi_member.pdf", bbox_inches="tight")
plt.close()
print("multi_member saved")
