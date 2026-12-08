"""Frozen evaluation protocol.

Everything in this file defines *how methods are judged*. It is covered by
MANIFEST.json: changing any value changes the protocol hash, and runs made
under an unfrozen protocol are marked inadmissible in the ledger.

Candidate methods (shapstab/methods/) must not import and override these
values; they receive data and seeds from the engine.
"""

PROTOCOL_VERSION = "0.6.0"

# ── Synthetic data (dev split) ────────────────────────────────────────────────
DATA_SEED = 20261203
N_SAMPLES = 30_000
PREVALENCE = 0.035
# Informative lineage groups: each has a source column and two derived columns
# (an aggregate-like near copy and a monotone frequency-like encoding), mirroring
# the card1 / card1_FE / uid_mean redundancy found in the thesis (KNOWN_ISSUES A8).
# Five near-equal coefficients make the top of the ranking contested at the
# feature level AND at the lineage-group level (v0.2; in v0.1 group top-k was
# trivially stable, which would have rewarded grouping for free).
GROUP_COEFS = (1.00, 0.90, 0.90, 0.90, 0.90, 0.85, 0.40, 0.30)
INTERACTION_COEF = 0.5          # z0 * z1
N_NOISE_INDEPENDENT = 18
N_NOISE_BLOCKS = 6              # correlated, uninformative blocks
NOISE_BLOCK_SIZE = 3
NOISE_BLOCK_RHO = 0.8
SPLIT_FRACTIONS = {"train": 0.60, "val": 0.15, "test": 0.15, "explain": 0.10}

# ── IEEE-CIS (real data, v0.4) ────────────────────────────────────────────────
# Temporal splits. The last IEEE_CONFIRM_FRACTION of time is held out; the dev
# split divides the rest by SPLIT_FRACTIONS. SHAP is computed on a stratified
# sample of IEEE_EXPLAIN_ROWS from the explain window, as in the thesis.
IEEE_CONFIRM_FRACTION = 0.15
IEEE_EXPLAIN_ROWS = 10_000

# ── IBM AMLworld HI-Small (real-world-like synthetic AML data, v0.5) ─────────
# Same temporal design as IEEE-CIS. Days after AML_LAST_DAY are dropped: they
# hold only the generator's pattern completions (59% laundering).
AML_FILE = "HI-Small_Trans.csv"
AML_LAST_DAY = "2022-09-10"
AML_CONFIRM_FRACTION = 0.15
AML_EXPLAIN_ROWS = 10_000

DATASETS = ("synthetic", "ieee_cis", "amlworld")

# ── Confirmation split ───────────────────────────────────────────────────────
# The confirmation data and model seeds are derived from a secret that is NOT in
# the repository. Only a human sets it (env var or file below).
CONFIRM_SEED_ENV = "SHAPSTAB_CONFIRM_SEED"
CONFIRM_SEED_FILE = "~/.shapstab/confirm_seed"

# ── Model (shared by baselines; candidate methods may change it, but the change
#    is then part of the method and is judged by the guards) ──────────────────
XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.4,
    "tree_method": "hist",
    "n_jobs": 4,
    "eval_metric": "aucpr",
}

# ── Replication design ───────────────────────────────────────────────────────
# Replicate r of a method that uses m models consumes seeds
# SEED_BASE + r*m ... SEED_BASE + r*m + m - 1, so replicates never share seeds
# and ensembles are compared with *disjoint* ensembles (fixes KNOWN_ISSUES B2).
N_REPLICATES = 30
SEED_BASE_DEV = 1_000

# ── Metrics ──────────────────────────────────────────────────────────────────
K_VALUES = (5, 10, 20)
GROUP_K_VALUES = (3, 5)
TARGET_FPR = 0.01               # recall at this FPR; threshold chosen on val
DELETION_K = 5
DELETION_RANDOM_DRAWS = 20
DELETION_RNG_SEED = 11

# ── Inference ────────────────────────────────────────────────────────────────
# Model-level bootstrap over replicates (fixes KNOWN_ISSUES B3: pairs are not
# independent, so no pair-level t-tests).
BOOTSTRAP_B = 2_000
BOOTSTRAP_SEED = 7
PRIMARY_METRIC = "jaccard_k5"

# ── Guards (all must pass for a result to be admissible) ─────────────────────
LOCAL_ACCURACY_TOL = 1e-3       # |sum(phi) + base - margin|, margin units
MAX_NORMALISED_ENTROPY = 0.98   # 1.0 = all features equally important
MIN_NONZERO_FEATURES = 5
PERF_NONINFERIORITY_MARGIN = 0.01   # PR-AUC, absolute, vs baseline

FIDELITY_FLOOR_RATIO = 0.80         # deletion gap >= 0.8 * baseline gap

# ── Rank-interval evaluation (v0.6) ──────────────────────────────────────────
# Applies only to methods that report rank intervals in
# ReplicateOutput.info["rank_intervals"] (feature -> [lo, hi], rank 1 = most
# important). The target is theta_j = E_seed[mean_i |phi_ij|] for the
# protocol's XGBoost. The engine estimates it from its own RANK_REF_MODELS
# models, trained on seeds no candidate replicate uses, and checks whether the
# reported intervals cover the reference ranks.
RANK_LEVEL = 0.90               # nominal simultaneous coverage a method must claim
RANK_EVAL_DEPTH = 30            # coverage is judged on the reference top-30 features
RANK_REF_MODELS = 100
RANK_REF_SEED_OFFSET = 200_000  # baseline uses +0, candidates +100_000
RANK_REF_LEVEL = 0.95           # reference's own bootstrap rank interval (tie-aware coverage)

BASELINE_METHOD = "single_xgb"
