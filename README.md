# HFRM component ablation: calibration and ranking

Re-implementation of the Hierarchical Fuzzy Reason-Profile Model (manuscript ver 5) and a
component-matched ablation on score-level metrics.

## Versions compared (same alpha and hierarchy weights in every version)
| Version | Score | Components |
|---|---|---|
| V1 | S_j with a_g = 1 | hierarchy + smoothing (hierarchical smoothed-prevalence classifier) |
| V2 | Reichenbach rows r_gj = I_R(abar_g, b_gj), aggregated | V1 + fuzzy membership / implication |
| V3 | S_j with a_g = rho_g = n_g/(n_g+lambda) | V2 + reliability adjustment (manuscript Eq. 17) |
| V4 | pi_j = U_A + (1-U_A) S_j | complete HFRM output (labels still from S_j >= 0.50) |

## Data
Place `Course_Withdrawal_Supplementary_Data_and_Results.xlsx` (sheet "Surveyed data", 1,242 rows)
in a folder named `in/` next to the scripts. The data are not included (controlled access).

## Run order (Python 3, numpy, pandas, scikit-learn, matplotlib, openpyxl)
1. `verify.py`   reproduces the worked example (Tables 5-7) and the LOCO results (Table 13) exactly
2. `run_all.py`  primary allocation, 20 random pattern-grouped allocations with nested tuning,
                 lambda sensitivity, LOCO ablation  -> results.pkl   (~3 min)
3. `rep_oof.py`  stores out-of-fold scores for the 20 allocations -> rep_oof.pkl (~3 min)
4. `tables.py`   writes the CSV tables to results/
5. `fig.py`      writes reliability_diagram.png

## Metric definitions
- Log-loss, Brier: mean over records x 9 labels, score treated as the probability that the reason is reported (clipped to [1e-6, 1-1e-6]).
- ECE: all record-label pairs pooled, 10 equal-width bins.
- Top-k accuracy: expected share of a record's reported reasons that are among its k highest-scored reasons (random tie-breaking); Top-1 = the highest-scored reason was reported.
- Mean rank of true reasons: average tie-averaged rank (1 = highest score) of the reported reasons.
- Micro-AP: across records and labels.
- Records with no reported reason (7) are excluded from the within-record ranking metrics only.
- Unique-pattern weighting: each record weighted 1/(frequency of its exact specialization-subject-label pattern).
- Base seed 20260805; allocation r uses seed 20260805 + 1000 r (inner folds: +1).

## Result files (results/)
A_repeated_cv_means.csv, B_paired_deltas.csv, C_reliability_label_flips.csv, D_loco.csv,
E_lambda_sensitivity.csv, F_per_allocation_results.csv, G_per_label_AP_AUC.csv
