# Measuring and Controlling SHAP Explanation Instability in High-Stakes AML Systems

**MSc thesis, Data Science & Society, Tilburg University (2026) · Karol Duda**

When a fraud model is retrained with a different random seed, it can keep the
same accuracy while giving different reasons for its decisions. This thesis
measures how much the TreeSHAP explanations of an XGBoost fraud classifier
change across 30 random seeds, and tests two ways to reduce that change.

**Main finding:** 30 models with nearly identical PR-AUC (0.564 ± 0.004) share
on average only about 4 of their top-5 SHAP features (Jaccard k=5 = 0.692).
Class weighting stabilises the top-5 and top-10 features but destabilises the
top-20. The best mitigation therefore depends on how many features a report
shows.

> **About the data.** The dataset is [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
> (Vesta, 590,540 card-not-present e-commerce payments, 3.5% fraud). It is
> **payment-fraud data, not anti-money-laundering data**. The AML framing
> refers to the regulatory context: in AML and other regulated monitoring
> systems, explanations are part of the audit trail, so they need to be
> reproducible. The model was built for research and was never deployed.

> **Post-hoc audit.** After the defence I re-checked the thesis against the
> code. Several reporting errors and methodological weaknesses are documented in
> **[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)**. The tables below are the
> figures reported in the thesis. They match the notebook outputs, but read them
> together with that file.

> **Follow-up (after the thesis).**
> - **[shapsure](https://github.com/karol-duda/shapsure)**: a pip-installable
>   library that came out of this work. It adds rank intervals to any XGBoost or
>   LightGBM model's SHAP ranking.
> - **[shapstab](#follow-up-shapstab-a-frozen-benchmark-for-shap-stability)**: a
>   tamper-evident benchmark for SHAP stability methods on IEEE-CIS and IBM
>   AMLworld, where the method was validated.

---

## Follow-up: shapstab, a frozen benchmark for SHAP stability

After the thesis I rebuilt the stability study as a small evaluation engine,
`shapstab`, which fixes the methodological problems listed in
[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md). Full protocol, every run and all
caveats are in **[shapstab/README.md](shapstab/README.md)**.

**Use it on your own model:** the rank intervals are packaged as
[shapsure](https://github.com/karol-duda/shapsure)
(`pip install "shapsure[xgboost,plot] @ git+https://github.com/karol-duda/shapsure"`).

**Why it matters in practice**
- **Retraining.** Fraud and AML models are retrained regularly, and the top SHAP
  features shift each time. Without a measure of seed noise, nobody can tell real
  drift from a different random seed. Rank intervals separate the two: a change
  outside the interval is real.
- **Model validation.** Validation teams test accuracy but rarely test whether
  explanations repeat. The protocol here is a ready-made check that a model risk
  team can run before deployment.
- **Decision reasons.** Explanations end up in AML alert narratives and in the
  reason codes behind credit decisions. If a reason depends on the seed, it is
  partly arbitrary. The intervals show which reasons are safe to state as certain.
- **Cheap to adopt.** For a batch model, training 10–20 seeds instead of one and
  averaging their SHAP values costs minutes and keeps PR-AUC.

The data are public benchmarks because real bank data cannot be published.
AMLworld is IBM's simulator built for AML research. The engine works with any
XGBoost model, so it can be pointed at in-house data.

**How it is built**
- **Frozen protocol.** Data splits, metrics and guards live in `shapstab/engine/`,
  which is hashed into `MANIFEST.json`. Every run is appended to a hash-chained
  ledger (`results/ledger.jsonl`, 29 runs). Methods may only be added in
  `shapstab/methods/`. The same rules apply to AI coding agents working in the
  repository (`CLAUDE.md`).
- **Real data, no leakage.** Temporal splits, the last 15% of time held out, and
  only past-only features: IEEE-CIS (590k payments, 440 features) and IBM
  AMLworld HI-Small (3.9M transfers, 0.08% laundering).
- **Fair comparisons.** 30 replicates with disjoint seeds, a model-level bootstrap
  for 95% CIs, and guards against gaming. A method only counts if it keeps PR-AUC
  within 0.01 of the baseline, keeps faithful attributions (deletion test), and is
  not trivially flat.

**What I found** (development split; the held-out confirmation runs have not been done yet)

1. **The thesis result replicates without leakage.** A single model's top-5 SHAP
   features agree across seeds at Jaccard 0.715 on IEEE-CIS and 0.694 on
   AMLworld (thesis: 0.692).
2. **Averaging seeds fixes most of it, and a newer method adds nothing.** With
   20–30 averaged models the top-5 Jaccard reaches 0.94–1.00 at the same
   PR-AUC. With the same number of models, a re-implementation of DASH
   (Caraker et al., 2026) is not more stable than a plain seed ensemble on either
   dataset and costs 2–13× more. On AMLworld it is also inadmissible because
   PR-AUC drops.
3. **Some rank positions cannot be stabilised.** On IEEE-CIS, two features tie
   for 10th place (mean importance 0.0770 vs 0.0769), and no number of seeds
   decides between them. The honest output is a ranking with uncertainty, so I
   added simultaneous 90% **rank intervals** across seeds. Checked against 100
   independent models, they covered the ranks of all top-30 features in 100%
   (IEEE-CIS) and 97% (AMLworld) of replicates, and never marked a feature as "sure top-k" when it
   was not.

![Stability vs number of seeds](reports/figures/stability_vs_m.png)

![Rank intervals](reports/figures/rank_intervals.png)

**Quick start**

```bash
git clone https://github.com/karol-duda/dss_thesis_aml_shap.git
cd dss_thesis_aml_shap
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python xgboost==3.2.0 shap==0.51.0 scikit-learn==1.9.1 pandas==3.1.2 numpy==2.5.5 scipy==1.18.1 pytest
.venv/bin/python -m shapstab list                       # available methods
.venv/bin/python -m shapstab run --method rank_intervals --replicates 3   # synthetic data, no download, ~2 min
```

A run with fewer than 30 replicates is marked inadmissible: it is a demo, not a
result. Every run is appended to `results/ledger.jsonl`, so for experiments use a
fresh clone or a branch. To use the real data, download it yourself (its licences
do not allow redistribution) and add `--dataset ieee_cis` or `--dataset amlworld`:

| Dataset | Source | Put these files in |
|---|---|---|
| IEEE-CIS | [Kaggle competition](https://www.kaggle.com/c/ieee-fraud-detection) (accept the rules first) | `data/raw/ieee-cis/`: `train_transaction.csv`, `train_identity.csv` |
| AMLworld HI-Small | [IBM AML-Data](https://github.com/IBM/AML-Data) (links to the Kaggle copy) | `data/raw/amlworld/`: `HI-Small_Trans.csv` |

A full 30-replicate run on real data takes 1–5 hours on a laptop for the seed
ensembles and rank intervals, and 12–35 hours for DASH. To add your own method, see
[shapstab/README.md](shapstab/README.md#usage).

**Limitations.**
- All results come from the development split.
- One model family (XGBoost with fixed hyperparameters).
- DASH is my re-implementation, not the authors' code.
- The idea of rank intervals for feature importance exists (Neuhof & Benjamini,
  2024; Mogstad et al., 2024). What is new here is the source of variation
  (retraining seeds in boosted trees) and the check of coverage on held-out
  seeds.
- The literature review and working notes in `reports/` are in Polish.

---

## Research design

The thesis has two sequential studies on the same data and preprocessing.

| | Question | Notebook |
|---|---|---|
| **Study 1** — model comparison | **RQ1:** How well do ML models detect fraud in highly imbalanced data, and which performs best? | `02_sprint3_baseline_model.ipynb` |
| **Study 1** — error analysis | Where does the selected model fail (card type, product, amount, time)? | `05_sprint5_ethics.ipynb` |
| **Study 2** — SHAP stability | **RQ2:** Do SHAP rankings change across random seeds? | `04_sprint4b_advanced_refined.ipynb` |
| | **RQ3:** Does class weighting (`scale_pos_weight`) change that stability, and does the effect depend on the reporting scope (top-5/10/20)? | `04_sprint4b_advanced_refined.ipynb` |
| | **RQ4:** Does averaging SHAP across seeds (seed ensembling) help, alone or combined with class weighting? | `04_sprint4b_advanced_refined.ipynb` |

---

## Study 1 — Model comparison

Four models evaluated on a common out-of-time holdout (the last 25% of
transactions by time, 147,635 rows). The threshold is F1-optimal on the same
holdout. PR-AUC is the primary metric, because ROC-AUC looks optimistic at a
3.5% fraud rate.

| Model | PR-AUC | ROC-AUC | Precision | Recall | False positives |
|---|---|---|---|---|---|
| Logistic Regression | 0.197 | 0.828 | 0.314 | 0.359 | 3,994 |
| XGBoost, base features | 0.616 | 0.929 | 0.653 | 0.553 | 1,502 |
| **XGBoost + UID features** (selected) | **0.643** | 0.933 | 0.751 | 0.539 | 910 |
| XGBoost + UID features + class weight | 0.638 | 0.924 | 0.736 | 0.555 | 1,017 |

"UID features" are per-cardholder behavioural aggregates: a pseudo-identifier
built from `card1`, `addr1` and `D1`, with the mean and standard deviation of
`TransactionAmt`, `D9` and `D11` per identifier. They are known as the "magic"
features in the Kaggle competition.

- **Temporal robustness:** in 5-fold `TimeSeriesSplit` (expanding window) the
  selected model reaches a mean PR-AUC of 0.677 ± 0.037.
- **On the 4-way split used in Study 2** (65% train), the selected model reaches
  a Test PR-AUC of 0.564 and ROC-AUC of 0.917.
- **Errors are uneven across segments.** FNR rises with transaction amount, and
  false-positive rates differ strongly by product category. The card-type
  (`card6`) results are affected by a probable label swap; see
  [KNOWN_ISSUES A2](docs/KNOWN_ISSUES.md#a2-card6-subgroup-labels-are-probably-swapped).

---

## Study 2 — SHAP explanation stability

**Setup.** The selected model was retrained 30 times (seeds 0–29), with data
and hyperparameters fixed:
- **Condition A:** unweighted.
- **Condition B:** `scale_pos_weight = 27.46`.

TreeSHAP was computed for each of the 60 models on the same 10,000-row
stratified sample from the latest 8% of the data. Features were ranked by mean
|SHAP|. Each pair of rankings (C(30,2) = 435 pairs per condition) was compared
with Jaccard similarity of the top-k sets (k = 5, 10, 20) and with Spearman ρ.

**RQ2: instability exists (Condition A, 435 pairs).**

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| Jaccard k=5 | 0.692 | 0.185 | 0.250 | 1.000 |
| Jaccard k=10 | 0.833 | 0.095 | 0.667 | 1.000 |
| Jaccard k=20 | 0.945 | 0.092 | 0.667 | 1.000 |
| Spearman ρ (all 440 features) | 0.977 | 0.004 | 0.960 | 0.985 |

A Spearman ρ of 0.977 would suggest the rankings are stable. At the top of the
ranking, the part an analyst actually reads, they are not.

**RQ3 and RQ4: 2×2 mitigation matrix (Jaccard, higher = more stable).**

| Strategy | k=5 | k=10 | k=20 |
|---|---|---|---|
| A — single model, unweighted | 0.692 | 0.833 | **0.945** |
| A — seed ensemble, unweighted | 0.792 | 0.885 | **0.970** |
| B — single model, class-weighted | 0.865 | 0.940 | 0.915 |
| **B — seed ensemble, class-weighted** | **0.911** | **0.964** | 0.937 |

- Class weighting improves k=5 (+0.173) and k=10 (+0.106) but lowers k=20
  (−0.031).
- The single-model rows compare models with each other. The ensemble rows
  compare each model with the averaged ranking, which includes that model, so
  the two row types are not the same quantity (see
  [KNOWN_ISSUES B2](docs/KNOWN_ISSUES.md#b-methodological-limitations)).

**What this means:** predictive validation does not guarantee stable
explanations. If explanations are part of an audit trail, their stability needs
to be measured and monitored separately, and the mitigation has to be chosen
for a fixed reporting scope.

---

## What I would do differently

Summary of [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md):

- Compute UID and frequency features using only past data (no look-ahead).
- Select the decision threshold on validation data, not on Test.
- Compare disjoint seed ensembles with each other instead of comparing
  individual models with a consensus that includes them.
- Replace the paired t-tests on non-independent pairs with a model-level
  bootstrap and effect sizes.
- Add calibration and drift monitoring over time instead of a single
  first-vs-last comparison.

---

## Repository structure

```
dss_thesis_aml_shap/
├── notebooks/
│   ├── 01_sprint1_eda.ipynb                 EDA, feature engineering → train_processed.parquet
│   ├── 02_sprint3_baseline_model.ipynb      Study 1: model ladder (75/25 out-of-time split)
│   ├── 03_sprint4_stability_mvp.ipynb       Pilot stability run, N=10 (superseded)
│   ├── 04_sprint4b_advanced_refined.ipynb   Study 2: N=30, 4-way split, 2×2 matrix
│   ├── 05_sprint5_ethics.ipynb              Study 1: subgroup error analysis
│   └── 06_sprint6_codebase.ipynb            Code audit and unit tests
├── src/
│   ├── data_prep.py    Loading and 4-way temporal split
│   ├── train.py        XGBoost training + TreeSHAP ranking, checkpoint/resume
│   ├── eval.py         PR-AUC, ROC-AUC, threshold metrics
│   └── stability.py    Jaccard, Spearman, ensemble ranking, unit tests
├── docs/
│   ├── KNOWN_ISSUES.md         Post-hoc audit: errors, limitations, gaps
│   └── sprint2_methodology.md  Early design document (historical)
├── shapstab/            Follow-up: frozen engine (engine/) and candidate methods (methods/)
├── results/            Hash-chained ledger and per-run details of the follow-up
├── reports/            Follow-up literature review, summary, figures (Polish text)
├── tests/              Tests for the follow-up engine and methods
├── REPRODUCIBILITY.md
└── requirements.txt
```

The notebooks were written in course sprints and keep their original working
notes. Where the notebook text and the thesis differ, the thesis and
`docs/KNOWN_ISSUES.md` take precedence.

## Reproducing

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The notebooks run on Google Colab
with a GPU (XGBoost 3.2.0, SHAP 0.51.0). Training all 60 Study 2 models takes
about 6–8 hours on an A100. The raw data must be downloaded from Kaggle.
Intermediate artefacts are stored on Google Drive and are not included in this
repository.

## References

- Breiman, L. (2001). Statistical modeling: The two cultures. *Statistical Science*, 16(3), 199–231.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
