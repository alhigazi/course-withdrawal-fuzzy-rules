import sys, pickle, numpy as np, pandas as pd, os
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import LABELS
R = pickle.load(open("results.pkl","rb"))
OUT = "results"; os.makedirs(OUT, exist_ok=True)
MET = ["logloss","brier","ece","top1","rec2","rec3","rank","microAP","microF1","subset"]
LOWER = {"logloss","brier","ece","rank"}
NICE = dict(logloss="Log-loss", brier="Brier score", ece="ECE (10 bins)", top1="Top-1 accuracy", rec2="Top-2 accuracy",
            rec3="Top-3 accuracy", rank="Mean rank of true reasons", microAP="Micro-AP", microF1="Micro-F1 (labels)", subset="Subset accuracy (labels)")
rp = R["repeated"]
# Table A: means (SD across 20 allocations)
rows=[]
for w in ["record","unique"]:
    for v in ["V1","V2","V3","V4"]:
        x = rp[(rp.weight==w)&(rp.version==v)]
        rows.append({"weighting":w,"version":v, **{NICE[m]: f"{x[m].mean():.4f} ({x[m].std():.4f})" for m in MET}})
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/A_repeated_cv_means.csv", index=False)
# Table B: paired deltas
rows=[]
for w in ["record","unique"]:
    x = rp[rp.weight==w].pivot(index="rep", columns="version", values=MET)
    for a,b,lab in [("V2","V1","+ fuzzy membership (V2-V1)"),("V3","V2","+ reliability (V3-V2)"),("V4","V3","+ universal component (V4-V3)")]:
        for m in MET:
            dd = x[(m,a)]-x[(m,b)]
            better = (dd<-1e-12).sum() if m in LOWER else (dd>1e-12).sum()
            worse = (dd>1e-12).sum() if m in LOWER else (dd<-1e-12).sum()
            rows.append(dict(weighting=w, step=lab, metric=NICE[m], mean_delta=dd.mean(), min_delta=dd.min(), max_delta=dd.max(),
                             improved_in=int(better), worsened_in=int(worse), unchanged_in=int(20-better-worse)))
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/B_paired_deltas.csv", index=False)
pd.set_option("display.width",250)
print(B[B.weighting=="record"].round(5).to_string())
print(B[(B.weighting=="unique")&(B.step.str.contains("reliab|universal"))].round(5).to_string())
# label flips
lf = rp[(rp.weight=="record")&(rp.version=="V1")][["rep","label_changes","changes_correct","lams"]].copy()
lf["changes_wrong"] = lf.label_changes - lf.changes_correct
lf.to_csv(f"{OUT}/C_reliability_label_flips.csv", index=False)
print("flips total", lf.label_changes.sum(), "correct", lf.changes_correct.sum(), "allocs with flips", (lf.label_changes>0).sum())
# LOCO
rows=[]
for w in ["record","unique"]:
    for v in ["V1","V2","V3","V4"]:
        rows.append({"weighting":w,"version":v, **{NICE[m]: round(R["loco"]["pooled"][w][v][m],4) for m in MET},
                     "Macro-AP": round(R["loco"]["lw"][w][v]["macroAP"],4)})
pd.DataFrame(rows).to_csv(f"{OUT}/D_loco.csv", index=False)
R["lambda"].round(5).to_csv(f"{OUT}/E_lambda_sensitivity.csv", index=False)
rp.to_csv(f"{OUT}/F_per_allocation_results.csv", index=False)
# per-label pooled AP/AUC (primary allocation)
lw = R["primary"]["lw"]["record"]
pd.DataFrame({**{f"AP_{v}":lw[v]["ap"] for v in ["V1","V3","V4"]}, **{f"AUC_{v}":lw[v]["auc"] for v in ["V1","V3","V4"]}}, index=LABELS).round(4).to_csv(f"{OUT}/G_per_label_AP_AUC.csv")
print(A.to_string())
