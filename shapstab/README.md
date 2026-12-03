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

## Protocol (v0.2.1)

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

## Reference results (v0.2.0, dev, 30 replicates)

| Method | Jaccard@5 | Jaccard@10 | Group J@3 | Spearman | PR-AUC | Admissible |
|---|---|---|---|---|---|---|
| single_xgb | 0.585 | 0.821 | 0.760 | 0.965 | 0.370 | yes |
| single_xgb, class_weight | 0.576 | 0.803 | 0.967 | 0.956 | 0.342 | no (PR-AUC) |
| seed_ensemble, m=5 | 0.789 | 0.940 | 0.967 | 0.991 | 0.380 | yes |

Jaccard@20 is 1.000 for all three, so it no longer discriminates on this data.

## Usage

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python xgboost==3.2.0 shap==0.51.0 scikit-learn pandas numpy scipy pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python -m shapstab list
.venv/bin/python -m shapstab run --method seed_ensemble --param m=5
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
- Synthetic data only. Real-data adapters (IBM AMLworld, SAML-D, IEEE-CIS) must
  use a temporal split and past-only feature engineering (KNOWN_ISSUES B1).
- Path-dependent TreeSHAP only. Interventional SHAP with a fixed background is a
  planned control.
- DASH (Caraker et al. 2026) is not yet implemented as a baseline. It should be
  before any novelty claim.
