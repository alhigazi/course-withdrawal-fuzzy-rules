import sys, pickle, json, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import load, fit, LABELS
from ablation import *

d = load("in/Course_Withdrawal_Supplementary_Data_and_Results.xlsx")
Y = d[LABELS].to_numpy(int)
freq = d.groupby("pattern")["pattern"].transform("size").to_numpy(float)
WTS = {"record": np.ones(len(d)), "unique": 1 / freq}
MET = ["logloss", "brier", "ece", "top1", "rec2", "rec3", "rank", "microAP", "microF1", "subset"]


def labels_for(oof):
    P = {v: (oof[v] >= 0.5).astype(int) for v in ["V1", "V2", "V3"]}
    P["V4"] = P["V3"]                      # complete HFRM thresholds S_j (Eq. 25), not pi_j
    return P


def fold_table(folds, oof, wkey):
    P = labels_for(oof); rows = []
    for k in range(5):
        m = folds == k
        for v in VERSIONS:
            r = all_metrics(Y[m], oof[v][m], P[v][m], WTS[wkey][m]); r.update(fold=k + 1, version=v)
            rows.append(r)
    return pd.DataFrame(rows)


def pooled_labelwise(oof, wkey):
    out = {}
    for v in VERSIONS:
        ap, auc = labelwise(Y, oof[v], WTS[wkey]); out[v] = dict(macroAP=ap.mean(), macroAUC=auc.mean(), ap=ap, auc=auc)
    return out


res = {}
# ---------------- A. primary run (deterministic allocation, nested tuning)
folds, oof, oofU, cfgs = run_cv(d)
res["primary"] = dict(folds=folds, oof=oof, U=oofU, cfgs=cfgs,
                      tab={w: fold_table(folds, oof, w) for w in WTS},
                      lw={w: pooled_labelwise(oof, w) for w in WTS})

# ---------------- E. context-cluster bootstrap of pooled deltas (primary run)
rng = np.random.default_rng(20260805)
pairs = d.pair.unique(); pidx = {p: np.where(d.pair.to_numpy() == p)[0] for p in pairs}
P = labels_for(oof)
boot = {w: [] for w in WTS}
for b in range(2000):
    samp = rng.choice(pairs, len(pairs), replace=True)
    idx = np.concatenate([pidx[p] for p in samp])
    for w in WTS:
        mv = {v: all_metrics(Y[idx], oof[v][idx], P[v][idx], WTS[w][idx]) for v in ["V1", "V3", "V4"]}
        boot[w].append({f"{m}_V3-V1": mv["V3"][m] - mv["V1"][m] for m in MET} |
                       {f"{m}_V4-V3": mv["V4"][m] - mv["V3"][m] for m in MET})
res["boot"] = {w: pd.DataFrame(boot[w]) for w in WTS}

# ---------------- B. repeated grouped CV (20 random allocations, nested tuning each)
rep = []
for r in range(20):
    seed = 20260805 + 1000 * r
    f_r, o_r, u_r, c_r = run_cv(d, rng_outer=seed, rng_inner_base=seed + 1)
    Pr = labels_for(o_r)
    nchg = int((Pr["V3"] != Pr["V1"]).sum())
    nfix = int(((Pr["V3"] != Pr["V1"]) & (Pr["V3"] == Y)).sum())
    for w in WTS:
        t = fold_table(f_r, o_r, w).groupby("version")[MET].mean()
        for v in VERSIONS:
            rep.append(dict(rep=r, weight=w, version=v, label_changes=nchg, changes_correct=nfix,
                            lams=[c["lam"] for c in c_r], **t.loc[v].to_dict()))
res["repeated"] = pd.DataFrame(rep)

# ---------------- C. lambda sensitivity on the primary folds (alpha, w as selected)
lam_rows = []
for lam in [1, 5, 20, 50, 100, 200]:
    f_l, o_l, u_l, _ = run_cv(d, cfg_override=[c | {"lam": lam} for c in cfgs])
    Pl = labels_for(o_l)
    for w in WTS:
        t = fold_table(f_l, o_l, w).groupby("version")[MET].mean()
        lam_rows.append(dict(lam=lam, weight=w, label_changes=int((Pl["V3"] != Pl["V1"]).sum()),
                             changes_correct=int(((Pl["V3"] != Pl["V1"]) & (Pl["V3"] == Y)).sum()),
                             **{f"{m}_V1": t.loc["V1", m] for m in MET},
                             **{f"{m}_V3": t.loc["V3", m] for m in MET},
                             **{f"{m}_V4": t.loc["V4", m] for m in MET}))
res["lambda"] = pd.DataFrame(lam_rows)

# ---------------- D. leave-one-context-out ablation (frozen alpha=1, lambda=1, w=.15/.15/.70)
oofL = {v: np.zeros(Y.shape) for v in VERSIONS}; UL = np.zeros(len(d))
for pair in pairs:
    te = (d.pair == pair).to_numpy()
    m = fit(d[~te], 1.0)
    sc = scores_all(m, d[te], (0.15, 0.15, 0.70), 1.0, drop_pair=True)
    for v in VERSIONS:
        oofL[v][te] = sc[v]
    UL[te] = sc["UA"]
PL = labels_for(oofL)
res["loco"] = dict(oof=oofL, U=UL,
                   pooled={w: {v: all_metrics(Y, oofL[v], PL[v], WTS[w]) for v in VERSIONS} for w in WTS},
                   lw={w: pooled_labelwise(oofL, w) for w in WTS},
                   label_changes=int((PL["V3"] != PL["V1"]).sum()))
pickle.dump(res, open("results.pkl", "wb"))
print("done")
