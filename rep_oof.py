import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import load, LABELS
from ablation import *
d = load("in/Course_Withdrawal_Supplementary_Data_and_Results.xlsx")
store = []
for r in range(20):
    seed = 20260805 + 1000 * r
    f_r, o_r, u_r, c_r = run_cv(d, rng_outer=seed, rng_inner_base=seed + 1)
    store.append(dict(folds=f_r, oof=o_r, U=u_r, cfgs=c_r))
pickle.dump(store, open("rep_oof.pkl", "wb")); print("ok")
