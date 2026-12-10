# shapstab — frozen evaluation engine for SHAP stability methods

Follow-up to the thesis. The engine judges candidate SHAP-stabilisation methods
under a fixed protocol, so that a human or an AI agent cannot improve a result
by changing how it is measured. Background and design rationale:
[`reports/Przegląd literatury stabilność SHAP.md`](../reports/Przegląd%20literatury%20stabilność%20SHAP.md).

## Layout

| Path | Who may change it | What it is |
|---|---|---|
| `shapstab/engine/` | human only, then `freeze` | data, protocol, metrics, guards, ledger |
| `shapstab/MANIFEST.json` | `freeze` only | SHA-256 of every engine file |
| `shapstab/methods/` | anyone, including agents | candidate methods |
| `results/ledger.jsonl` | append-only, via `run` | hash-chained record of every evaluation |
| `results/runs/` | written by `run` | full per-run details |

## Protocol (v0.6.0)

- **Data.** Synthetic, AML-like, 30,000 rows, 3.5% positives, 60 features. Eight
  informative *lineage groups*, each a source column plus two derived columns
  (a near copy and a frequency-like rank encoding), reproduce the redundancy that
  drove instability in the thesis (KNOWN_ISSUES A8). Five near-equal coefficients
  make the top of the ranking contested at both the feature and the group level. 36 uninformative features, half in correlated
  blocks. Ground truth is known.
- **Splits.** train / val / test / explain = 60 / 15 / 15 / 10, stratified. Methods
  see train (and val); test is used only by the engine. Decision thresholds are
  chosen on val (fixes KNOWN_ISSUES A1).
- **Replication.** 30 replicates per method. Replicate *r* of a method that uses *m*
  models gets seeds that no other replicate uses, so ensembles are compared with
  **disjoint** ensembles (fixes B2). The baseline and the candidate also use disjoint
  seeds.
- **Stability.** Pairwise across replicates: Jaccard@{5,10,20}, Spearman, Kendall,
  and Jaccard of the top-{3,5} lineage groups. Global importance = mean |φ| on the
  explain split, computed by the engine from the method's local attributions.
- **Inference.** Model-level bootstrap over replicates (2,000 draws), with 95% CIs
  for each metric and for the candidate − baseline difference (fixes B3).
- **Guards.** A result is *admissible* only if all pass:
  1. *local accuracy*: Σφ + base equals the predictor's own margin (≤ 1e-3). This
     stops a method from reporting a ranking that does not explain its model.
  2. *non-degenerate*: normalised entropy of importances ≤ 0.98 and at least 5
     non-zero features. This stops constant or flat attributions.
  3. *performance*: test PR-AUC no more than 0.01 below the baseline.
  4. *fidelity*: deletion gap (PR-AUC drop when the top-5 features are mean-imputed,
     minus the drop for random 5-sets) ≥ 0.8 × the baseline's gap, and the
     baseline's gap must itself be positive.
  5. The engine matches `MANIFEST.json`, and the full protocol was used (no reduced
     replicates or sample size).
  6. *rank coverage* (v0.6, only for methods that report rank intervals): the
     upper 95% CI bound of simultaneous coverage must reach 0.90. The engine trains
     100 reference models on seeds no replicate uses (offset +200,000) and takes
     the ranks of their mean importance θ_j = E_seed[mean_i |φ_ij|] as the target.
     Coverage is judged on the reference top-30 features. Interval width and the
     sizes of the "sure" and "possible" top-k sets are reported alongside, because
     the interval [1, p] always covers.
- **Confirmation.** `--split confirm` draws a fresh dataset and fresh model seeds
  from a secret that lives outside the repository (`$SHAPSTAB_CONFIRM_SEED` or
  `~/.shapstab/confirm_seed`). Only a human sets the secret and runs confirmation,
  once per method that is a candidate for a claim.
- **Multiplicity.** Every dev run is counted (`dev_trial_number`). A final claim must
  report how many methods were tried.

## Protocol history

| Version | Ledger | Change |
|---|---|---|
| 0.1.0 | #0–#2 | Initial protocol, 10 replicates. |
| 0.2.0 | #3–#5 | 30 replicates (10 gave a 95% CI of ±0.2 on the Jaccard@5 delta). Flatter group coefficients: in 0.1.0 lineage-group top-k was perfectly stable for every method, so grouping would have looked like a free win. |
| 0.2.1 | — | Fidelity guard also fails when the baseline's deletion gap is not positive. No effect on #3–#5 (baseline gap 0.126). |
| 0.3.0 | #6 | DASH added as a reference method (see below). Margin computation refactored; no effect on single_xgb / seed_ensemble. |
| 0.4.0 | #9–#13 | IEEE-CIS adapter (`--dataset ieee_cis`): temporal splits, last 15% held out, past-only features. |
| 0.6.0 | #27– | Rank-interval evaluation (`engine/rank_eval.py`) and the `rank_coverage` guard for methods that report rank intervals; the engine stores each method's `info`. No effect on existing methods. Design: `reports/Projekt niepewność rang.md`. |
| 0.5.0 | #14–#26 | AMLworld HI-Small adapter (`--dataset amlworld`): 30 past-only account features at minute resolution, days after 10 Sept dropped (pattern-completion artefact, 59% laundering), USD rates from day-1 cross-currency transfers. |
| 0.3.1 | #7–#8 | DASH `explainer` option (`path` control); per-replicate progress log (run with `python -u` to see it live). |

## Reference results (v0.2.0, dev, 30 replicates)

| Method | Jaccard@5 | Jaccard@10 | Group J@3 | Spearman | PR-AUC | Admissible |
|---|---|---|---|---|---|---|
| single_xgb | 0.585 | 0.821 | 0.760 | 0.965 | 0.370 | yes |
| single_xgb, class_weight | 0.576 | 0.803 | 0.967 | 0.956 | 0.342 | no (PR-AUC) |
| seed_ensemble, m=5 | 0.789 | 0.940 | 0.967 | 0.991 | 0.380 | yes |
| dash (M=50, K=10; v0.3.0, #6) | 0.538 | 0.704 | 0.721 | 0.945 | 0.357 | no (PR-AUC) |
| dash, explainer=path (control; v0.3.1, #7) | 0.570 | 0.716 | 0.760 | 0.954 | 0.357 | no (PR-AUC) |
| dash, K=30, explainer=path (v0.3.1, #8) | 0.678 | 0.783 | 0.783 | 0.978 | 0.359 | no (PR-AUC, by 0.001) |

Jaccard@20 is 1.000 for the first three, so it hardly discriminates on this data.

The reduced-scale DASH re-implementation was *less* stable than a single model
(Jaccard@10 −0.117, 95% CI −0.173 to −0.059). This does not refute DASH:
(1) it uses interventional SHAP while the baseline uses path-dependent SHAP;
(2) K=10 instead of 30; (3) the relative ε=0.05 filter kept all 50 models,
including weaker ones (hence the lower PR-AUC). One DASH replicate took 61–151 s
(mean 97 s); the full run took about 48 minutes.

Control #7 uses the same DASH models (identical PR-AUC) but path-dependent
TreeSHAP, as the baselines do. It is still less stable than a single model
(Jaccard@10 −0.105, 95% CI −0.156 to −0.055), so the explainer is **not** the
cause. Remaining explanations: the diverse-hyperparameter population averaged
over only K=10 models, and the ε filter that keeps weak models. Run #8
at the paper's K=30 (same path explainer) is more stable than a single model at
the top (Jaccard@5 +0.093, 95% CI +0.015 to +0.172; group Jaccard@5 +0.113) but not
at k=10/20, and it is still below the 5-seed ensemble on every stability metric.
It misses the PR-AUC guard by 0.001; the ε filter keeps all 50 models, weak ones
included. So the number of averaged models (K) matters most, and on this data a
plain seed ensemble with 5 models beats DASH with 30 at a fraction of the cost.

## IEEE-CIS results (v0.4.0, dev, 30 replicates)

`--dataset ieee_cis`: 590,540 transactions sorted by time; the last 15% is held
out for confirmation; the dev part is split 60/15/15/10 in time order. Frequency
encodings and uid aggregates use only earlier transactions (fixes KNOWN_ISSUES
B1). 440 features; SHAP on a stratified 10,000-row sample of the explain window.
The model is the protocol's XGBoost (300 trees, depth 4), not the thesis' 5,000-tree model.

| Method | Jaccard@5 | Jaccard@10 | Jaccard@20 | Spearman | PR-AUC | Admissible |
|---|---|---|---|---|---|---|
| single_xgb (#9) | 0.715 | 0.826 | 0.744 | 0.834 | 0.559 | yes |
| single_xgb, class_weight (#10) | 0.674 | 0.838 | 0.747 | 0.830 | 0.542 | no (PR-AUC) |
| seed_ensemble, m=5 (#11) | 0.810 | 0.882 | 0.837 | 0.943 | 0.562 | yes |
| dash, K=30, explainer=path (#12) | 0.978 | 0.933 | 0.884 | 0.961 | 0.582 | yes |
| seed_ensemble, m=30 (#13) | 1.000 | 0.906 | 0.922 | 0.985 | 0.563 | yes |

- The thesis' top-5 instability replicates without leakage: Jaccard@5 0.715 here
  vs 0.692 (0.716 without seed 26) in the thesis.
- The thesis' class-weighting gain at k=5 (+0.173) does **not** replicate here
  (−0.041, 95% CI −0.110 to +0.026). Differences: smaller model, no leakage,
  disjoint-seed comparison with bootstrap instead of paired t-tests.
- The 5-seed ensemble improves every stability metric (Jaccard@5 +0.095,
  95% CI +0.022 to +0.174) and slightly improves PR-AUC.
- Group Jaccard@3 is 1.000 for the first three methods, so it does not discriminate here.
- DASH (M=50, K=30, path TreeSHAP; #12, dataset trial #4) is admissible and the
  most stable method so far: Jaccard@5 +0.263 over a single model (95% CI +0.196 to
  +0.315), Spearman +0.127 (+0.122 to +0.132), group Jaccard@5 1.000. It also has
  the best PR-AUC (0.582), so on this data its tuned, early-stopped models are
  better predictors than the protocol's fixed 300-tree model. This reverses the
  synthetic result, where DASH lost to the 5-seed ensemble.
- Caveats: (1) DASH is compared with the single-model baseline only; it is
  above the 5-seed ensemble on every metric, but that difference has not been
  tested. (2) Budgets differ: DASH trains 50 and explains 30 models per replicate,
  the ensemble 5. (3) Better models may simply be more stable, so DASH's
  diversity selection is confounded with model quality. (4) The fidelity guard
  passed narrowly (deletion gap 0.0337 vs floor 0.0331). (5) One DASH replicate
  took 66 minutes on average (range 44–93); the run took 34.5 hours on a
  MacBook Air.
- Equal number of explained models: a 30-seed ensemble (#13, dataset trial #5,
  admissible) is as stable as DASH or more so. Post-hoc bootstrap of DASH − ensemble
  on the stored importances (same procedure as the engine, not a ledger entry):
  Jaccard@5 −0.022 [−0.065, 0.000], Jaccard@10 +0.026 [−0.002, +0.061],
  Jaccard@20 −0.038 [−0.067, −0.010], Spearman −0.023 [−0.025, −0.021], Kendall
  −0.061 [−0.066, −0.057]. Both find the same top features (Spearman 0.95 between
  their mean importances). DASH keeps a PR-AUC advantage (0.582 vs 0.563) and costs
  about 13 times more (66 vs 5 minutes per replicate on the same laptop).
- So on IEEE-CIS, DASH's stability comes from averaging many models, not from its
  hyperparameter diversity, which matches the synthetic result and the DASH
  authors' own remark that seed averaging suffices for stability alone.

## AMLworld results (v0.5.0, dev, 30 replicates)

`--dataset amlworld`: IBM AMLworld HI-Small, 3,894,086 transfers up to 10 Sept
(later days dropped, see protocol history), 0.08% laundering; last 15% held out,
dev part split 60/15/15/10 in time order. 30 past-only account features in 12
lineage groups; SHAP on a stratified 10,000-row sample (11 laundering rows).

| Method | Jaccard@5 | Jaccard@10 | Jaccard@20 | Spearman | Group J@5 | PR-AUC | Admissible |
|---|---|---|---|---|---|---|---|
| single_xgb (#14) | 0.694 | 0.786 | 0.921 | 0.960 | 0.779 | 0.527 | yes |
| single_xgb, class_weight (#15) | 0.810 | 0.800 | 0.887 | 0.967 | 1.000 | 0.321 | no (PR-AUC, fidelity) |
| seed_ensemble, m=5 (#16) | 0.851 | 0.917 | 0.945 | 0.987 | 0.847 | 0.540 | yes |
| seed_ensemble, m=30 (#17) | 0.978 | 1.000 | 0.954 | 0.997 | 0.978 | 0.543 | yes |
| dash, K=30, path (#18) | 0.800 | 0.916 | 0.931 | 0.985 | 0.880 | 0.510 | no (PR-AUC) |

- Top-5 instability of a single model is the same as on IEEE-CIS (0.715) and in
  the thesis (0.692).
- Class weighting raises top-5 stability (Jaccard@5 +0.116, 95% CI +0.042 to
  +0.185), as in the thesis, but PR-AUC falls from 0.527 to 0.321 and the
  deletion gap from 0.30 to 0.21. At 0.08% prevalence the stability is bought
  with model quality, so the result is inadmissible.
- The 5-seed ensemble improves every feature-level metric (Jaccard@5 +0.157,
  95% CI +0.063 to +0.249; Jaccard@10 +0.131) and slightly improves PR-AUC.
- The deletion gap is large here (0.30 PR-AUC), so the rankings are faithful
  to what the model uses.
- The 30-seed ensemble (#17, dataset trial #4, admissible) is the most stable
  method on AMLworld: Jaccard@5 +0.284 over a single model (95% CI +0.200 to
  +0.352), Jaccard@10 1.000 (identical top 10 in all 30 replicates), Spearman
  0.997. PR-AUC 0.543. About 10 minutes per replicate on AC power.
- DASH (#18, dataset trial #5) is **inadmissible**: mean PR-AUC 0.510 against
  the baseline's 0.527, below the 0.01 non-inferiority margin, with a large
  spread across replicates (±0.019). On IEEE-CIS its tuned models were better
  predictors than the fixed baseline; here they are worse. It is more stable
  than a single model (Jaccard@5 +0.107, CI +0.025 to +0.189).
- DASH − 30-seed ensemble, post-hoc bootstrap on the stored importances (same
  procedure as the engine, not a ledger entry): Jaccard@5 −0.177 [−0.240,
  −0.099], Jaccard@10 −0.084 [−0.098, −0.055], Jaccard@20 −0.023 [−0.041,
  −0.009], Spearman −0.012 [−0.013, −0.010], Kendall −0.054 [−0.060, −0.049],
  group Jaccard@5 −0.098 [−0.184, −0.021]. With the same number of explained
  models the ensemble is more stable on every metric. Both methods agree on the
  top features (Spearman 0.965 between their mean importances). DASH took about
  24 minutes per replicate (12 hours in total), the ensemble about 10.
- Across IEEE-CIS and AMLworld, averaging over seeds gives at least the
  stability of DASH, at a fraction of the cost and without the risk to
  predictive performance.

## Stability vs number of averaged seeds (dev, 30 replicates)

Seed ensembles with m = 1, 2, 3, 5, 10, 20, 30 on both real datasets. m=1 is
`single_xgb`. New runs are #19–#26 (dataset trials #6–#9 on each dataset); the
other points are #9, #11 and #13 (IEEE-CIS, v0.4.0) and #14, #16 and #17
(AMLworld). All runs are admissible. The IEEE-CIS points mix v0.4.0 and
v0.5.0, but the single-model baseline is identical under both (Jaccard@5
0.7151, Spearman 0.8344, PR-AUC 0.5586), so the points are comparable.

![Stability vs m](../reports/figures/stability_vs_m.png)

| m | IEEE J@5 | IEEE J@10 | IEEE Spearman | AML J@5 | AML J@10 | AML Spearman |
|---|---|---|---|---|---|---|
| 1 (#9 / #14) | 0.715 | 0.826 | 0.834 | 0.694 | 0.786 | 0.960 |
| 2 (#19 / #22) | 0.763 | 0.826 | 0.893 | 0.771 | 0.815 | 0.975 |
| 3 (#20 / #23) | 0.826 | 0.872 | 0.917 | 0.833 | 0.868 | 0.981 |
| 5 (#11 / #16) | 0.810 | 0.882 | 0.943 | 0.851 | 0.917 | 0.987 |
| 10 (#21 / #24) | 0.841 | 0.933 | 0.965 | 0.936 | 0.965 | 0.993 |
| 20 (#25 / #26) | 0.957 | 0.908 | 0.979 | 0.938 | 1.000 | 0.996 |
| 30 (#13 / #17) | 1.000 | 0.906 | 0.985 | 0.978 | 1.000 | 0.997 |

- Spearman rises steadily with m on both datasets. Top-k Jaccard rises
  quickly up to m≈10 and is near its ceiling by m=20–30.
- PR-AUC does not change with m (0.560–0.563 on IEEE-CIS, 0.534–0.543 on
  AMLworld), so stability comes for free in predictive terms. Cost grows
  roughly linearly in m.
- Top-k Jaccard is not monotone in m. On IEEE-CIS, Jaccard@10 falls from 0.933
  (m=10) to 0.906 (m=30). The cause is a near-tie at the cut-off: in the
  30-seed ensemble, card1 and D2 have mean importance 0.0770 and 0.0769 at ranks
  10–11 and each enters the top 10 in about half of the replicates. Averaging
  converges to the population ranking, and when that ranking has a tie at k, no
  amount of averaging makes the top-k set stable. Rank uncertainty must then be
  reported rather than removed.
- DASH K=30 sits between the 10- and 30-seed ensembles on IEEE-CIS. On AMLworld
  its Jaccard@5 (0.800) is below the 5-seed ensemble's (0.851); this difference
  is not bootstrap-tested.

## Rank intervals across seeds (v0.6.0, dev, 30 replicates, m=10)

`rank_intervals`: a 10-seed ensemble that also reports simultaneous 90%
confidence intervals for every feature's rank. Pairs of features are compared on
the same 10 models, and the critical value is a bootstrap max-t over all pairs
(Mogstad, Romano, Shaikh & Wilhelm 2024). The engine checks the intervals
against the ranks from 100 reference models on reserved seeds. Design and
literature: `reports/Projekt niepewność rang.md`. Closest prior work: Neuhof &
Benjamini (AISTATS 2024), who give rank intervals for sampling noise in the
data, not for retraining with another seed.

| | IEEE-CIS (#27) | AMLworld (#28) |
|---|---|---|
| Admissible (dataset trial) | yes (#10) | yes (#10) |
| Simultaneous coverage, reference top 30 (nominal 0.90) | 1.000 [1.000, 1.000] | 0.967 [0.900, 1.000] |
| Simultaneous coverage, all features (not a guard) | 0.767 [0.600, 0.900] | 0.967 [0.900, 1.000] |
| Mean interval width, top 30 | 12.0 | 4.5 |
| Sure / possible in top 5 | 3.1 / 7.2 | 3.7 / 7.9 |
| Sure / possible in top 10 | 8.0 / 14.2 | 7.8 / 13.2 |
| Sure / possible in top 20 | 13.4 / 28.7 | 18.8 / 23.8 |
| False "sure" inclusions (k = 5, 10, 20) | 0 | 0 |
| Jaccard of the "sure" top-10 set across replicates | 0.993 | 0.931 |

- Stability and PR-AUC equal those of `seed_ensemble` m=10 (#21, #24): same
  seeds, same models. Only the intervals are new.
- No replicate ever placed a feature in the "sure" top-k set when it was outside
  the reference top-k. The near-tie on IEEE-CIS is handled as intended: the
  reference ranks D2 and card1 10th and 11th with overlapping bootstrap
  intervals, and the method leaves both "possible" rather than "sure".
- Over all 440 IEEE-CIS features, simultaneous coverage falls to 0.767. The misses
  are all below the reference top 30, outside the pre-registered evaluation
  depth. Which tail features miss and why has not been analysed.
- Post hoc (stored per-model importances, not ledger entries), other
  constructions on the same replicates. Coverage and width are for the top 30;
  "sure top 10" is the number of features certain to be in the top 10.

  | Construction | IEEE coverage | IEEE width | IEEE sure top 10 | AML coverage | AML width | AML sure top 10 |
  |---|---|---|---|---|---|---|
  | max-t (method) | 1.000 | 12.0 | 8.0 | 0.967 | 4.5 | 7.7 |
  | Holm | 1.000 | 89.8 | 3.5 | 1.000 | 6.4 | 6.2 |
  | uncorrected t | 0.600 | 6.5 | 8.4 | 0.500 | 3.2 | 8.6 |
  | single-model rank percentile | 0.933 | 12.2 | 8.0 | 0.833 | 5.5 | 6.6 |

  Without a multiplicity correction coverage collapses. Holm is far too wide
  with 440 features. The naive percentile of single-model ranks happens to do
  almost as well as max-t on IEEE-CIS, but undercovers on AMLworld. Max-t is the
  only construction that covers on both datasets with narrow intervals.

## DASH reference method

`dash` re-implements DASH (Caraker, Arnold & Rhoads 2026, arXiv 2603.22346; a
preprint) from the authors' code, github.com/DrakeCaraker/dash-shap at commit
`d831e17`:

1. M XGBoost models with hyperparameters sampled from the authors' search space
   (including `colsample_bytree` 0.1–0.5), early stopping on validation ROC-AUC;
2. keep models within ε of the best validation ROC-AUC (relative ε = 0.05, the
   authors' setting for real data);
3. greedy MaxMin selection of up to K models by cosine distance of gain
   importances, stopping below δ = 0.05;
4. mean of interventional TreeSHAP over the selected models (background: first
   100 explained rows).

Defaults are M=50, K=10 and 500 trees, for local compute; the paper uses M=200,
K=30. The predictor is sigmoid(mean margin) of the selected models, so the
engine's local-accuracy guard applies to DASH as to any other method. One
replicate takes about 1 minute on a laptop CPU, so a full run takes about 35 minutes.

## Usage

Real data are not in the repository; see *Quick start* in the
[top-level README](../README.md) for where to download them and where to put
the files.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python xgboost==3.2.0 shap==0.51.0 scikit-learn==1.9.1 pandas==3.1.2 numpy==2.5.5 scipy==1.18.1 pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python -m shapstab list
.venv/bin/python -m shapstab run --method seed_ensemble --param m=5
.venv/bin/python -m shapstab run --dataset amlworld --method rank_intervals --param m=10
.venv/bin/python -m shapstab verify
```

Adding a method: subclass `shapstab.engine.method_api.Method` in
`shapstab/methods/`, return local attributions in margin space and a predictor
whose `sigmoid(margin)` they add up to, and register it in
`shapstab/methods/__init__.py`.

## Known limitations

- Tamper-*evidence*, not tamper-*proofing*: an agent with shell access can still
  edit files or set the confirmation secret. The manifest, the hash chain and git
  history make that visible; the rules in `CLAUDE.md` forbid it.
- Two real datasets (IEEE-CIS, AMLworld HI-Small) and one model family (XGBoost
  with fixed hyperparameters). All reported results are on the development split;
  no confirmation run has been made.
- DASH is a re-implementation, not the authors' package, with M=50 models
  instead of the paper's 200. Its default explainer is interventional SHAP; the
  runs on real data (#12, #18) use `explainer=path`, as the baselines do.
