# Known Issues, Corrections and Methodological Limitations

This document was written after the thesis was submitted and defended. It is a
post-hoc audit of my own work: I compared every reported figure in the final
thesis against the notebook outputs in this repository.

**The thesis PDF and the result tables in the [README](../README.md) are left
unchanged.** They report what was actually run. This file lists (A) places
where the thesis text misreports what the code did, with corrected values where
they can be computed from existing outputs, and (B) weaknesses in the method
itself that would require new experiments to fix.

The Study 2 stability results (Jaccard / Spearman tables, the A-vs-B comparison
and the 2×2 mitigation matrix) match the notebook outputs exactly and are not
affected by section A.

---

## A. Reporting errors (thesis text vs. code)

### A1. Decision threshold was selected on the Test set, not on Val
The thesis states that the F1-optimal threshold (0.139) was chosen on the
validation partition. In the code it is chosen on the Test partition
(`evaluate_model` in `04_sprint4b_advanced_refined.ipynb`, cell 4 of
`05_sprint5_ethics.ipynb`, and `src/eval.py`). Threshold-free metrics (PR-AUC,
ROC-AUC) are unaffected; precision, recall, F1, FPR and FNR at the threshold are
optimistic.

In Study 1 (`02_sprint3_baseline_model.ipynb`) the same 25% holdout is used for
early stopping, threshold selection and reporting, so the model-ladder figures
are not from a fully untouched holdout either.

### A2. `card6` subgroup labels are probably swapped
Categoricals are encoded with `pd.factorize`, which numbers categories in order
of first appearance. The first transaction in the dataset is `credit`, so
`credit = 0`. The subgroup notebook hard-codes `{0: 'debit', 1: 'credit'}`.
The group sizes and fraud rates support the swap: code 1 covers 77% of the Test
set at a 2.37% fraud rate, which matches debit cards in IEEE-CIS; code 0 matches
credit cards. The notebook itself notes the labels were not recovered.

**Status:** not re-verified on the raw file. If the labels are swapped, the
thesis statement "debit cardholders face a 4.4× higher FPR than credit
cardholders" is reversed, and the socioeconomic-proxy interpretation built on it
does not hold. The `ProductCD` labels are consistent with known category sizes
and fraud rates.

### A3. High-value FNR (> $500) is 0.74, not 0.868
The 0.868 figure is the unweighted mean of two bin-level FNRs (0.737 and 1.000).
Pooling the cases of both bins gives about 86 missed out of 116 fraud cases,
FNR ≈ 0.74. The > $2,000 bin contains only 2 fraud cases.

### A4. Temporal quarter labels
The subgroup table labels the Test-period quarters "weeks 1–2 … 7–8". These
labels are hard-coded. The Test partition covers roughly three weeks, so each
quarter is about five days.

### A5. "PR-AUC broadly stable over time"
The < 0.02 drift figure compares only the first and last quarter. Across all
four quarters PR-AUC ranges from 0.538 to 0.609.

### A6. The "raw-feature" XGBoost already contains three engineered features
`cols_base` (434 features) includes the three frequency-encoded features
(`card1_FE`, `addr1_FE`, `P_emaildomain_FE`). The +0.027 PR-AUC gain attributed
to the engineered features therefore comes from the six UID aggregates only.

### A7. Class weight was computed on a different split
`scale_pos_weight = 27.46 = 427,342 / 15,563` is the negative/positive ratio of
the 75% training split used in Study 1. Study 2 trains on the 65% Train
partition, where the ratio is about 28.2. The thesis describes this correctly;
earlier versions of the repository documentation did not.

### A8. The instability mechanism is not V-column clusters
The thesis explains the seed instability as models choosing between redundant
V-column clusters. The reference model's top 20 features contain no V-columns
(V70 appears only at rank 20 in the class-weighted ensemble). The features
competing for the top 5 are `C13`, `TransactionAmt_uid_mean/std`, `card1_FE`,
`TransactionAmt`, `C1`, `card1` and `D11_uid_mean`, whose mean |SHAP| values at
ranks 3–9 differ by about 0.03. The redundancy that matters is between
engineered features and their source columns (`card1` / `card1_FE`,
`TransactionAmt` / `TransactionAmt_uid_mean`, `D11` / `D11_uid_mean`).

### A9. The lowest-agreement pairs all involve one under-trained model
The Condition A Jaccard k=5 distribution is not bimodal: 12 pairs at 0.25,
57 at 0.43, 277 at 0.67 and 89 at 1.0. All 12 pairs at 0.25 ("only two shared
features out of five") involve seed 26, which stopped early and has the lowest
Test PR-AUC (0.548, about four standard deviations below the Condition A mean).
Excluding seed 26, Condition A gives Jaccard k=5 = 0.716 and k=20 = 0.965. The
k=20 reversal between conditions remains, and becomes larger.

### A10. Other figures
- The class-weighted models (Condition B) reach a higher mean Test PR-AUC than
  the unweighted ones (0.573 ± 0.002 vs 0.564 ± 0.004, 30 seeds each). The
  thesis selected the unweighted model based on a single-seed comparison
  (0.643 vs 0.638) and does not report the 30-seed figure.
- The reference model is not fully converged: best iteration 4,961 of 5,000.
- The ROC-AUC comparison with the Kaggle winner (0.917 vs 0.932) uses different
  test sets and is only indicative.
- The per-pair stability data is referred to as available in the repository;
  it is stored on Google Drive and is not included here.

---

## B. Methodological limitations

1. **Temporal leakage in feature engineering.** The frequency encodings and UID
   aggregates are computed on all 590,540 rows before the temporal split, so
   training features contain information from the Test and SHAP periods.
   Vesta's labelling also marks later transactions linked to a charged-back
   account as fraud. Because the UID aggregates act as a near-unique fingerprint
   of the client, the model can partly recognise already-compromised clients
   across the time split, even though the UID column itself is dropped. Absolute
   PR-AUC values are likely optimistic. The stability comparisons are internal
   (all models share the same features) and less affected.
2. **The ensemble evaluation is partly circular.** The ensemble rows of the 2×2
   matrix compare each model with an average that includes that same model.
   Agreement with a centroid is higher than pairwise agreement almost by
   construction. A fair test compares two ensembles built from disjoint seed
   sets (for example 15 vs 15 seeds).
3. **Statistical tests.** The 435 pairs come from 30 models and are not
   independent. The paired t-test also pairs pair (i, j) in Condition A with
   pair (i, j) in Condition B, although seed i produces unrelated models in the
   two conditions. The p-values are descriptive only; a model-level bootstrap
   with effect sizes is needed.
4. **Model selection on one seed.** Study 1 compares single-seed models whose
   differences are close to the seed-to-seed spread measured in Study 2.
5. **Fairness metric.** The 80% disparate-impact rule was designed for
   selection rates of protected groups. Applying it to FPR across product
   categories or card types is only a heuristic flag.
6. **No calibration analysis.** The rising FPR over the Test period is
   interpreted as calibration drift, but calibration was not measured.
7. **Construct validity.** IEEE-CIS is card-not-present e-commerce payment
   fraud. It is not anti-money-laundering data. The AML framing in the thesis
   concerns why stable explanations matter in regulated monitoring systems, not
   what this model detects.
8. **Scope already acknowledged in the thesis.** One dataset, one algorithm
   (XGBoost), non-demographic proxies for fairness, a 10,000-row SHAP subsample,
   and a roughly 30× cost for seed ensembles.

---

## C. Reproducibility gaps

- Intermediate artefacts (processed parquet, SHAP rankings, stability CSVs) are
  on Google Drive and not in the repository.
- The EDA figures in the thesis are not saved by `01_sprint1_eda.ipynb`.
- `src/` covers data splitting, training, evaluation and stability metrics. It
  does not include feature engineering, the Study 1 model ladder or the subgroup
  analysis, and the notebooks do not import it.
- `06_sprint6_codebase.ipynb` was committed without outputs. The unit tests can
  be run with `python src/stability.py`.
