import sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import load, LABELS
from ablation import all_metrics
d = load("in/Course_Withdrawal_Supplementary_Data_and_Results.xlsx"); Y = d[LABELS].to_numpy(int)
store = pickle.load(open("rep_oof.pkl", "rb")); R = pickle.load(open("results.pkl", "rb"))
# consistency check with results.pkl
r0 = store[0]; P = (r0["oof"]["V3"] >= .5).astype(int)
print("rep0 check microF1", round(np.mean([all_metrics(Y[r0['folds']==k], r0['oof']['V3'][r0['folds']==k], P[r0['folds']==k], np.ones((r0['folds']==k).sum()))['microF1'] for k in range(5)]),4),
      "vs", round(R["repeated"].query("rep==0 and weight=='record' and version=='V3'").microF1.iloc[0],4))
def bins(S, Yv, nb=10):
    s = S.ravel(); y = Yv.ravel(); idx = np.minimum((s*nb).astype(int), nb-1)
    out = []
    for b in range(nb):
        m = idx == b
        if m.sum() >= 20: out.append((s[m].mean(), y[m].mean(), m.sum()))
    return np.array(out)
cv = {v: np.vstack([st["oof"][v] for st in store]) for v in ["V1","V3","V4"]}
Ycv = np.vstack([Y]*20)
lo = R["loco"]["oof"]
C = {"V1": "#257de0", "V3": "#f47230", "V4": "#00b894"}
NAME = {"V1": "V1 = V2  smoothed prevalence / + fuzzy membership", "V3": "V3  + reliability (S)", "V4": "V4  complete HFRM (π)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.8,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919"})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), gridspec_kw=dict(wspace=0.12))
for ax, (title, SS, YY) in zip(axes, [("Exact-pattern-grouped 5-fold CV\n(20 fold allocations pooled)", cv, Ycv),
                                       ("Leave-one-context-out", lo, Y)]):
    ax.plot([0,1],[0,1], ls=(0,(4,3)), color="#9c9c9c", lw=1.2, zorder=1)
    ax.text(0.17, 0.235, "perfect calibration", color="#666666", fontsize=8.5, rotation=45, ha="center", va="center", rotation_mode="anchor")
    for v in ["V1","V3","V4"]:
        b = bins(SS[v], YY)
        ax.plot(b[:,0], b[:,1], color=C[v], lw=2, marker="o", ms=6.5, mec="white", mew=1.5, zorder=3 if v!="V3" else 2, label=NAME[v])
        e = all_metrics(YY, SS[v], (SS["V3"]>=.5).astype(int), np.ones(len(YY)))["ece"]
    for v, dy in (("V1", 0), ("V3", 0), ("V4", 0)):
        pass
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect("equal")
    ax.set_title(title, fontsize=10.5, color="#191919", loc="left")
    ax.set_xlabel("Mean score in bin")
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("Observed share of records with the reason")
# direct label for V4 floor
axes[0].annotate("π ≥ U_A(x), so no\nπ score is below ≈0.22", xy=(0.272, 0.06), xytext=(0.03, 0.70),
                 fontsize=8.5, color="#666666", arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
axes[1].annotate("pair rule missing:\nU_A ≈ 0.75, so π ≥ ≈0.7", xy=(0.73, 0.045), xytext=(0.40, 0.17),
                 fontsize=8.5, color="#666666", arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
axes[1].set_yticklabels([])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Reliability diagram of the HFRM components (all nine reasons pooled; 10 equal-width bins)",
             fontsize=11, x=0.02, ha="left", color="#191919")
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig("reliability_diagram.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved")
for v in ["V1","V3","V4"]:
    print(v, "CV bins", np.round(bins(cv[v], Ycv),3).tolist())
