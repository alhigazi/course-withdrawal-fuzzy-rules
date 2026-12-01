# Course-Withdrawal Reasons: An Interpretable Fuzzy Rule-Based Model

Code and supplementary materials for the manuscript *Course-Withdrawal Reasons: An Interpretable Fuzzy Rule-Based Model*.
The repository re-implements the hierarchical fuzzy reason-profile model (HFRM) and runs a component-matched
ablation on score-level metrics (calibration and ranking).

Citation details will be added here once the article is published.

## Model versions compared

The same alpha and hierarchy weights are used in every version.

| Version | Score | Components |
|---|---|---|
| V1 | `S_j` with `a_g = 1` | hierarchy + smoothing (hierarchical smoothed-prevalence classifier) |
| V2 | Reichenbach rows `r_gj = I_R(abar_g, b_gj)`, aggregated | V1 + fuzzy membership / implication |
| V3 | `S_j` with `a_g = rho_g = n_g / (n_g + lambda)` | V2 + reliability adjustment (manuscript Eq. 17) |
| V4 | `pi_j = U_A + (1 - U_A) S_j` | complete HFRM output (labels still from `S_j >= 0.50`) |

## Data

Place `Course_Withdrawal_Supplementary_Data_and_Results.xlsx` (sheet "Surveyed data", 1,242 rows) in a folder
named `in/` next to the scripts. The data are not included in this repository (controlled access).

## Requirements

Python 3 with numpy, pandas, scikit-learn, matplotlib and openpyxl.

## Run order

1. `verify.py` reproduces the worked example (Tables 5-7) and the LOCO results (Table 13) exactly.
2. `run_all.py` runs the primary allocation, 20 random pattern-grouped allocations with nested tuning, the lambda sensitivity analysis and the LOCO ablation, and writes `results.pkl` (about 3 min).
3. `rep_oof.py` stores the out-of-fold scores for the 20 allocations in `rep_oof.pkl` (about 3 min).
4. `tables.py` writes the CSV tables to `results/`.
5. `fig.py` writes `reliability_diagram.png`.

## Reliability diagram

![Reliability diagram](reliability_diagram.png)

## Metric definitions

- **Log-loss, Brier:** mean over records x 9 labels, with the score treated as the probability that the reason is reported (clipped to [1e-6, 1 - 1e-6]).
- **ECE:** all record-label pairs pooled, 10 equal-width bins.
- **Top-k accuracy:** expected share of a record's reported reasons that are among its k highest-scored reasons (random tie-breaking); Top-1 = the highest-scored reason was reported.
- **Mean rank of true reasons:** average tie-averaged rank (1 = highest score) of the reported reasons.
- **Micro-AP:** across records and labels.
- Records with no reported reason (7) are excluded from the within-record ranking metrics only.
- **Unique-pattern weighting:** each record is weighted 1 / (frequency of its exact specialization-subject-label pattern).
- **Seeds:** base seed 20260805; allocation r uses seed 20260805 + 1000 r (inner folds: +1).

## Supplementary files

Both files contain aggregated values only; no record-level data are included.

- [`results/Supplementary_File_S1.xlsx`](results/Supplementary_File_S1.xlsx): aggregated results and reproducibility information (data dictionary, label and context summaries, rule profiles, cross-validation, LOCO, uncertainty and configuration summaries).
- [`results/Supplementary_File_S2.xlsx`](results/Supplementary_File_S2.xlsx): score-level ablation, fold-allocation sensitivity, reliability-constant sensitivity and per-label support results.

## Result files

`tables.py` writes the following files to `results/`. The committed files were produced by the run
order above; their values agree with the corresponding sheets of Supplementary File S2.

| File | Content | Sheet in S2 |
|---|---|---|
| [`A_repeated_cv_means.csv`](results/A_repeated_cv_means.csv) | Mean (SD) of each score over the 20 fold allocations | S2.1 |
| [`B_paired_deltas.csv`](results/B_paired_deltas.csv) | Change in each score when a component is added, across the 20 allocations | S2.2 |
| [`C_reliability_label_flips.csv`](results/C_reliability_label_flips.csv) | Label decisions changed by the reliability adjustment in each allocation | S2.6 |
| [`D_loco.csv`](results/D_loco.csv) | Leave-one-context-out scores | S2.3 |
| [`E_lambda_sensitivity.csv`](results/E_lambda_sensitivity.csv) | Sensitivity to lambda (1, 5, 20, 50, 100, 200) on the primary allocation | S2.7 (per allocation) |
| [`F_per_allocation_results.csv`](results/F_per_allocation_results.csv) | Scores for each fold allocation | S2.4 |
| [`G_per_label_AP_AUC.csv`](results/G_per_label_AP_AUC.csv) | Per-label AP and ROC-AUC of V1, V3 and V4 on the primary allocation | S2.8 (pooled over 20 allocations) |

## Contact

Mohamed Osman Ali Hegazi, Prince Sattam bin Abdulaziz University, Al-Kharj, Saudi Arabia.
