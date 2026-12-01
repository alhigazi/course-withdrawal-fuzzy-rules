"""Re-implementation of the HFRM (manuscript ver 5) for the component ablation.

Data: 'Surveyed data' sheet of Course_Withdrawal_Supplementary_Data_and_Results.xlsx
(identical to Student Data1.xlsx).
"""
import numpy as np
import pandas as pd

LABELS = ['Teacher', 'Teacher_Change', 'Absence', 'Subject_Difficulty', 'Subject_Time',
          'Low_Marks', 'Plan_Change', 'Optional_Subject', 'Others']
SPELL = {"Informaion System": "Information Systems",
         "Artifcial Intelligent": "Artificial Intelligence",
         "Computer InterActive": "Computer Interaction",
         "English(Reading)": "English (Reading)"}


def load(path):
    d = pd.read_excel(path, sheet_name="Surveyed data")
    d["Specialization"] = d["Specialization"].replace(SPELL)
    d["Subject"] = d["Subject"].replace(SPELL)
    d["pair"] = d["Specialization"] + " | " + d["Subject"]
    d["pattern"] = d["pair"] + " | " + d[LABELS].astype(str).agg("".join, axis=1)
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- model
def fit(train, alpha):
    """Frozen rule base from the training partition only."""
    Z = train[LABELS].to_numpy(float)
    p = Z.mean(0)
    rules = {}
    for level, col in (("S", "Specialization"), ("C", "Subject"), ("SC", "pair")):
        g = train.groupby(col)[LABELS]
        n = g.size()
        cnt = g.sum()
        for key in n.index:
            ng = float(n[key]); ngj = cnt.loc[key].to_numpy(float)
            rules[(level, key)] = (ng, (ngj + alpha * p) / (ng + alpha))
    return {"p": p, "rules": rules}


def infer(model, test, weights, lam, use_rel=True, drop_pair=False):
    """Return S (n x 9), U_A (n,), pi (n x 9) for each test record.

    weights: (w_S, w_C, w_SC). lam: reliability constant. use_rel=False sets a_g = 1
    (no reliability adjustment). drop_pair=True removes the pair rule (LOCO)."""
    wS, wC, wSC = weights
    out_S = np.zeros((len(test), 9)); out_U = np.zeros(len(test))
    for i, (s, c, sc) in enumerate(zip(test["Specialization"], test["Subject"], test["pair"])):
        num = np.zeros(9); den = 0.0; prod = 1.0
        for level, key, w in (("S", s, wS), ("C", c, wC), ("SC", sc, wSC)):
            if level == "SC" and drop_pair:
                continue
            r = model["rules"].get((level, key))
            if r is None:
                continue
            ng, b = r
            a = ng / (ng + lam) if use_rel else 1.0          # Eq. 13-14 (crisp match = 1)
            num += w * a * b; den += w * a                   # Eq. 17
            prod *= (1.0 - w * a)                            # Eq. 18
        S = num / den if den > 0 else model["p"].copy()
        out_S[i] = S; out_U[i] = prod                        # U_A = 1 - c(x) = prod
    pi = out_U[:, None] + (1 - out_U[:, None]) * out_S      # Eq. 20
    return out_S, out_U, pi


def fuzzy_rows_score(model, test, weights, drop_pair=False):
    """'+ fuzzy membership' stage without reliability: each active rule contributes its
    Reichenbach row r_gj = I_R(abar_g, b_gj) = 1 - abar_g + abar_g * b_gj (Eq. 6), where
    b_gj is read as the fuzzy consequent membership (Eq. 3, 15). Rows are aggregated with
    the hierarchy weights. With crisp categorical antecedents abar_g = 1, so r_gj = b_gj."""
    wS, wC, wSC = weights
    out = np.zeros((len(test), 9))
    for i, (s, c, sc) in enumerate(zip(test["Specialization"], test["Subject"], test["pair"])):
        num = np.zeros(9); den = 0.0
        for level, key, w in (("S", s, wS), ("C", c, wC), ("SC", sc, wSC)):
            if level == "SC" and drop_pair:
                continue
            r = model["rules"].get((level, key))
            if r is None:
                continue
            _, b = r
            abar = 1.0                                        # crisp structural match
            row = 1.0 - abar + abar * b                       # Reichenbach implication
            num += w * row; den += w
        out[i] = num / den if den > 0 else model["p"]
    return out
