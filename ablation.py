"""Component ablation of the HFRM on calibration and ranking metrics.

Versions (component-matched: same alpha and hierarchy weights in every version)
  V1  Hierarchical smoothed-prevalence classifier: S_j with a_g = 1 (no reliability)
  V2  V1 + fuzzy membership: b_gj read as consequent membership, Reichenbach rows
      r_gj = I_R(abar_g, b_gj) aggregated with the hierarchy weights (no reliability)
  V3  V2 + reliability adjustment: a_g = rho_g = n_g/(n_g+lambda)   (manuscript S_j)
  V4  Complete HFRM: continuous output pi_j = U_A + (1-U_A) S_j (labels still from S_j)
"""
import sys, itertools, json
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import load, fit, LABELS
from sklearn.metrics import (f1_score, hamming_loss, accuracy_score, average_precision_score,
                             roc_auc_score)

EPS = 1e-6
GRID_ALPHA = [1, 5]; GRID_LAMBDA = [1, 5, 20]
GRID_W = [(0.15, 0.15, 0.70), (0.20, 0.20, 0.60), (0.25, 0.25, 0.50)]
VERSIONS = ["V1", "V2", "V3", "V4"]


# ------------------------------------------------------------------ fast inference
def scores_all(model, test, w, lam, drop_pair=False):
    """Scores for all four versions; computed once per unique pair (scores depend only on
    the specialization-subject context)."""
    keys = test[["Specialization", "Subject", "pair"]].drop_duplicates()
    cache = {}
    for s, c, sc in keys.itertuples(index=False):
        num1 = np.zeros(9); den1 = 0.0          # V1 (a=1)
        num2 = np.zeros(9); den2 = 0.0          # V2 Reichenbach rows, abar=1
        num3 = np.zeros(9); den3 = 0.0; prod = 1.0   # V3 reliability
        for level, key, wg in (("S", s, w[0]), ("C", c, w[1]), ("SC", sc, w[2])):
            if level == "SC" and drop_pair:
                continue
            r = model["rules"].get((level, key))
            if r is None:
                continue
            ng, b = r
            num1 += wg * b; den1 += wg
            row = 1.0 - 1.0 + 1.0 * b                    # I_R(1, b) = b
            num2 += wg * row; den2 += wg
            a = ng / (ng + lam)
            num3 += wg * a * b; den3 += wg * a; prod *= (1 - wg * a)
        p = model["p"]
        v1 = num1 / den1 if den1 else p.copy()
        v2 = num2 / den2 if den2 else p.copy()
        v3 = num3 / den3 if den3 else p.copy()
        ua = prod
        v4 = ua + (1 - ua) * v3
        cache[sc] = (v1, v2, v3, v4, ua)
    out = {v: np.vstack([cache[sc][i] for sc in test["pair"]]) for i, v in enumerate(VERSIONS)}
    out["UA"] = np.array([cache[sc][4] for sc in test["pair"]])
    return out


# ------------------------------------------------------------------ grouped folds
def grouped_folds(df, K, rng=None):
    """Greedy allocation of exact specialization-subject-label patterns to K folds,
    balancing fold size and per-label positive counts (patterns are indivisible)."""
    g = df.groupby("pattern", sort=True)
    G = pd.DataFrame({"n": g.size()}); G[LABELS] = g[LABELS].sum()
    G = G.reset_index()
    if rng is not None:
        G = G.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    G = G.sort_values("n", ascending=False, kind="stable")
    N = G.n.sum(); tot = G[LABELS].sum().to_numpy(float)
    t, tl = N / K, np.maximum(tot / K, 1e-9)
    sz = np.zeros(K); lab = np.zeros((K, 9)); fold = {}
    for row in G.itertuples(index=False):
        n = row.n; y = np.array([getattr(row, l) for l in LABELS], float)
        best = None
        for k in range(K):
            s2 = sz.copy(); l2 = lab.copy(); s2[k] += n; l2[k] += y
            c = (((s2 - t) / t) ** 2).sum() + (((l2 - tl) / tl) ** 2).sum()
            if best is None or c < best[0] - 1e-12:
                best = (c, k)
        fold[row.pattern] = best[1]; sz[best[1]] += n; lab[best[1]] += y
    return df["pattern"].map(fold).to_numpy()


# ------------------------------------------------------------------ tuning (Algorithm 2, step 8)
def label_metrics(Y, P):
    return f1_score(Y, P, average="macro", zero_division=0), hamming_loss(Y, P)


def tune(train, rng_inner=None):
    inner = grouped_folds(train, 3, rng_inner)
    Y = train[LABELS].to_numpy(int)
    best = None
    for a, lam, w in itertools.product(GRID_ALPHA, GRID_LAMBDA, GRID_W):
        mf, hl = [], []
        for k in range(3):
            tr, te = train[inner != k], train[inner == k]
            m = fit(tr, a)
            S = scores_all(m, te, w, lam)["V3"]
            f, h = label_metrics(Y[inner == k], (S >= 0.5).astype(int))
            mf.append(f); hl.append(h)
        key = (-np.mean(mf), np.mean(hl))
        if best is None or key < best[0]:
            best = (key, dict(alpha=a, lam=lam, w=w))
    return best[1]


# ------------------------------------------------------------------ metrics
def ece(y, s, wts, bins=10):
    idx = np.minimum((s * bins).astype(int), bins - 1)
    tot = wts.sum(); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            wb = wts[m]
            e += wb.sum() / tot * abs(np.average(s[m], weights=wb) - np.average(y[m], weights=wb))
    return e


def topk_recall(Y, S, k):
    """Expected share of a record's reported reasons that fall in its k highest-scored
    reasons, with random tie-breaking."""
    G = (S[:, None, :] > S[:, :, None]).sum(2)     # number strictly greater than label j
    T = (S[:, None, :] == S[:, :, None]).sum(2)    # ties incl. itself
    pin = np.clip((k - G) / T, 0, 1)
    return (pin * Y).sum(1) / Y.sum(1)


def mean_rank(Y, S):
    """Mean (fractional, tie-averaged) rank of the reported reasons; 1 = highest score."""
    G = (S[:, None, :] > S[:, :, None]).sum(2)
    T = (S[:, None, :] == S[:, :, None]).sum(2)
    rank = G + (T + 1) / 2
    return (rank * Y).sum(1) / Y.sum(1)


def all_metrics(Y, S, P, wts):
    """Record-level metrics. wts = record weights (1 = record-weighted; 1/freq = unique-pattern)."""
    s = np.clip(S, EPS, 1 - EPS)
    ll = -(Y * np.log(s) + (1 - Y) * np.log(1 - s)).mean(1)
    br = ((S - Y) ** 2).mean(1)
    has = Y.sum(1) > 0
    w = wts; wh = wts[has]
    out = dict(
        logloss=np.average(ll, weights=w),
        brier=np.average(br, weights=w),
        ece=ece(Y.ravel(), S.ravel(), np.repeat(w, 9)),
        top1=np.average(topk_recall(Y[has], S[has], 1) * Y[has].sum(1) / np.minimum(Y[has].sum(1), 1), weights=wh),
        rec2=np.average(topk_recall(Y[has], S[has], 2), weights=wh),
        rec3=np.average(topk_recall(Y[has], S[has], 3), weights=wh),
        rank=np.average(mean_rank(Y[has], S[has]), weights=wh),
        microAP=average_precision_score(Y, S, average="micro", sample_weight=w),
    )
    # label-level outputs (identical across V1-V4 except where labels change)
    out["microF1"] = f1_score(Y, P, average="micro", sample_weight=w)
    out["subset"] = np.average((Y == P).all(1), weights=w)
    return out


def labelwise(Y, S, wts):
    ap = [average_precision_score(Y[:, j], S[:, j], sample_weight=wts) for j in range(9)]
    auc = [roc_auc_score(Y[:, j], S[:, j], sample_weight=wts) for j in range(9)]
    return np.array(ap), np.array(auc)


# ------------------------------------------------------------------ one CV run
def run_cv(d, rng_outer=None, rng_inner_base=None, lam_override=None, cfg_override=None):
    Y = d[LABELS].to_numpy(int)
    folds = grouped_folds(d, 5, rng_outer)
    oof = {v: np.zeros(Y.shape) for v in VERSIONS}; oofU = np.zeros(len(d))
    cfgs = []
    for k in range(5):
        tr, te = d[folds != k], d[folds == k]
        rin = None if rng_inner_base is None else rng_inner_base + k
        cfg = cfg_override[k] if cfg_override else tune(tr, rin)
        lam = cfg["lam"] if lam_override is None else lam_override
        m = fit(tr, cfg["alpha"])
        sc = scores_all(m, te, cfg["w"], lam)
        for v in VERSIONS:
            oof[v][folds == k] = sc[v]
        oofU[folds == k] = sc["UA"]
        cfgs.append(cfg)
    return folds, oof, oofU, cfgs
