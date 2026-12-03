# Rules for agents working in this repository

This repo holds an MSc thesis (notebooks/, src/, docs/) and its follow-up:
`shapstab`, a frozen evaluation engine for SHAP-stability methods
(see shapstab/README.md).

## Hard rules for the follow-up (shapstab)

1. Add or change code only in `shapstab/methods/` (and tests for it).
2. Never edit `shapstab/engine/`, `shapstab/MANIFEST.json`, `results/ledger.jsonl`
   or existing files in `results/runs/`. Never run `python -m shapstab freeze`.
   If you believe the protocol is wrong, write the argument down and stop: the
   human decides and re-freezes.
3. Never run `--split confirm`, set `SHAPSTAB_CONFIRM_SEED`, or create
   `~/.shapstab/`. Confirmation is a human decision.
4. Report every run you made, including failed and inadmissible ones; quote the
   ledger index and `dev_trial_number`. Do not describe a result as an
   improvement unless it is admissible and the 95% CI of the delta excludes 0.
5. Before claiming novelty, check the literature review in `reports/` and
   compare against seed ensembles (and DASH once it is implemented).
6. Do not use confidential or employer data. Public or synthetic data only.

## Thesis part

The thesis results are final; `docs/KNOWN_ISSUES.md` is the post-hoc audit.
Do not change reported thesis figures.
