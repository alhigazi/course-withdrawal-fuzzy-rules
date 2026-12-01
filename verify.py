import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfrm import load, fit, infer, LABELS
from sklearn.metrics import f1_score, hamming_loss, average_precision_score, accuracy_score
np.set_printoptions(precision=4, suppress=True)
d = load("in/Course_Withdrawal_Supplementary_Data_and_Results.xlsx")
# (a) worked example, full sample, alpha=1, lambda=1, w=(.15,.15,.70)
m = fit(d, 1.0)
print("p =", m["p"])
for lv, key in (("S","Computer Engineering"),("C","Logical Design"),("SC","Computer Engineering | Logical Design")):
    n,b = m["rules"][(lv,key)]; print(lv, int(n), b)
x = d[d.pair=="Computer Engineering | Logical Design"].iloc[:1]
S,U,pi = infer(m, x, (0.15,0.15,0.70), 1.0)
print("S =", S[0]); print("U_A =", U[0]); print("pi =", pi[0])
Ss = S[0]/S[0].max(); print("N =", (Ss.sum()-1)/8)
bs = [m["rules"][k][1] for k in (("S","Computer Engineering"),("C","Logical Design"),("SC","Computer Engineering | Logical Design"))]
ns = [m["rules"][k][0] for k in (("S","Computer Engineering"),("C","Logical Design"),("SC","Computer Engineering | Logical Design"))]
a = [n/(n+1) for n in ns]
C = max(min(a[g],a[h])*np.abs(bs[g]-bs[h]).mean() for g in range(3) for h in range(g+1,3)); print("C =", C)

# (b) LOCO, frozen alpha=1, lambda=1, w=(.15,.15,.70)
Y = d[LABELS].to_numpy(int); Sall = np.zeros(Y.shape, float); Uall = np.zeros(len(d))
for pair in d.pair.unique():
    te = d.pair==pair; tr = ~te
    mm = fit(d[tr], 1.0)
    S,U,pi = infer(mm, d[te], (0.15,0.15,0.70), 1.0, drop_pair=True)
    Sall[te.to_numpy()] = S; Uall[te.to_numpy()] = U
P = (Sall>=0.5).astype(int)
for zd in (0, 1):
    print(f"LOCO zero_division={zd}: HL={hamming_loss(Y,P):.3f} microF1={f1_score(Y,P,average='micro'):.3f} macroF1={f1_score(Y,P,average='macro',zero_division=zd):.3f} exF1={f1_score(Y,P,average='samples',zero_division=zd):.3f} subset={accuracy_score(Y,P):.3f} microAP={average_precision_score(Y,Sall,average='micro'):.3f} meanUA={Uall.mean():.3f}")
print("paper: HL=0.107 microF1=0.799 macroF1=0.314 exF1=0.783 subset=0.414 microAP=0.859 meanUA=0.748")
