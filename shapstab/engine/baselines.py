"""Reference methods. Frozen: candidate methods live in shapstab/methods/."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from . import config as C
from .data import DataSplits
from .method_api import Method, ReplicateOutput


def _sigmoid(m):
    return 1.0 / (1.0 + np.exp(-m))


def train_xgb(data: DataSplits, seed: int, class_weight: bool = False, **overrides) -> xgb.XGBClassifier:
    X, y = data.train
    params = {**C.XGB_PARAMS, **overrides}
    if class_weight:
        params["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))
    model = xgb.XGBClassifier(**params, random_state=seed)
    model.fit(X, y, verbose=False)
    return model


def tree_shap(model: xgb.XGBClassifier, X) -> tuple[np.ndarray, np.ndarray]:
    """Path-dependent TreeSHAP in margin space (XGBoost native). Returns
    (phi, base) with phi.sum(1) + base == margin."""
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return contrib[:, :-1].astype(np.float64), contrib[:, -1].astype(np.float64)


def margin(model: xgb.XGBClassifier, X) -> np.ndarray:
    return _bmargin(model.get_booster(), X)


def _bmargin(booster: xgb.Booster, X) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X), output_margin=True).astype(np.float64)


class SingleXGB(Method):
    """One model per replicate (thesis Condition A; class_weight=True gives B)."""
    name = "single_xgb"
    models_per_replicate = 1

    def fit_explain(self, data, seeds):
        model = train_xgb(data, seeds[0], class_weight=bool(self.params.get("class_weight", False)))
        phi, base = tree_shap(model, data.explain[0])
        return ReplicateOutput(phi, base, lambda X: _sigmoid(margin(model, X)))


class SeedEnsemble(Method):
    """Average of m independently seeded models; the predictor is
    sigmoid(mean margin), so averaged SHAP stays locally accurate."""
    name = "seed_ensemble"

    def __init__(self, **params):
        super().__init__(**params)
        self.models_per_replicate = int(params.get("m", 5))

    def fit_explain(self, data, seeds):
        cw = bool(self.params.get("class_weight", False))
        models = [train_xgb(data, s, class_weight=cw) for s in seeds]
        parts = [tree_shap(m, data.explain[0]) for m in models]
        phi = np.mean([p[0] for p in parts], axis=0)
        base = np.mean([p[1] for p in parts], axis=0)
        return ReplicateOutput(
            phi, base, lambda X: _sigmoid(np.mean([margin(m, X) for m in models], axis=0))
        )


# ── DASH ──────────────────────────────────────────────────────────────────────
# Re-implementation of DASH (Caraker, Arnold & Rhoads 2026, arXiv 2603.22346),
# following the authors' code at github.com/DrakeCaraker/dash-shap, commit
# d831e172637290821cea5771dabdacb7731d99ce (dash_shap/core/{population,
# filtering,diversity,consensus}.py):
#   1. population: M XGBoost models, hyperparameters sampled from their
#      DEFAULT_SEARCH_SPACE, early stopping (20 rounds) on val ROC-AUC;
#   2. filter: keep models within epsilon of the best val ROC-AUC
#      ("relative" mode, epsilon=0.05 = their REAL_EPSILON setting);
#   3. diversity: greedy MaxMin on cosine distance of gain importances,
#      starting from the best model, up to K models, stop below delta;
#   4. consensus: element-wise mean of interventional TreeSHAP (background =
#      first 100 rows of the explained data, their seed=None default).
# Deviations, all for local compute: M=50 / K=10 by default (the authors call
# M=50 sufficient for exploratory work; paper uses M=200, K=30) and
# n_estimators=500 (their T_PER_MODEL). Diagnostics (stage 5) are not needed.
# The predictor is sigmoid(mean margin of the selected models), so the
# averaged SHAP values stay locally accurate (the engine checks this).

DASH_SEARCH_SPACE = {
    "max_depth": [3, 4, 5, 6, 8, 10, 12],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
    "colsample_bytree": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
    "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.01, 0.1, 1.0, 5.0, 10.0],
    "reg_lambda": [0, 0.01, 0.1, 1.0, 5.0, 10.0],
    "min_child_weight": [1, 3, 5, 10, 20],
}


def _dash_configs(M: int, seed: int) -> list[dict]:
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(M):
        cfg = {k: rng.choice(v) for k, v in DASH_SEARCH_SPACE.items()}
        out.append({k: (float(v) if isinstance(v, np.floating) else int(v)) for k, v in cfg.items()})
    return out


def _maxmin(imps: dict, scores: dict, K: int, delta: float, min_k: int = 2) -> list:
    idx = list(imps)
    pos = {i: n for n, i in enumerate(idx)}
    V = np.array([imps[i] / (np.linalg.norm(imps[i]) + 1e-10) for i in idx])
    sim = V @ V.T
    best = max(scores, key=scores.get)
    selected, cands = [best], set(idx) - {best}
    while len(selected) < K and cands:
        bc, bd = None, -1.0
        for c in sorted(cands):
            d = min(1.0 - sim[pos[c], pos[s]] for s in selected)
            if d > bd:
                bc, bd = c, d
        if bd < delta and len(selected) >= min_k:
            break
        selected.append(bc)
        cands.discard(bc)
    return selected


class DASH(Method):
    """DASH (Caraker et al. 2026): diverse population, epsilon filter, MaxMin, mean interventional SHAP."""
    name = "dash"

    def __init__(self, **params):
        super().__init__(**params)
        self.models_per_replicate = int(params.get("M", 50))

    def fit_explain(self, data, seeds):
        import shap
        from sklearn.metrics import roc_auc_score

        K = int(self.params.get("K", 10))
        eps = float(self.params.get("epsilon", 0.05))
        eps_mode = self.params.get("epsilon_mode", "relative")
        delta = float(self.params.get("delta", 0.05))
        n_est = int(self.params.get("n_estimators", 500))
        n_bg = int(self.params.get("background_size", 100))

        X_tr, y_tr = data.train
        X_val, y_val = data.val
        X_ex = data.explain[0]
        models, scores, imps = {}, {}, {}
        for i, (cfg, s) in enumerate(zip(_dash_configs(len(seeds), seeds[0]), seeds)):
            m = xgb.XGBClassifier(n_estimators=n_est, early_stopping_rounds=20, eval_metric="auc",
                                  random_state=s, verbosity=0, tree_method="hist",
                                  n_jobs=C.XGB_PARAMS["n_jobs"], **cfg)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            # keep only the trees up to the early-stopping point, so that the
            # predictor, its score and its SHAP values all use the same model
            booster = m.get_booster()[: m.best_iteration + 1]
            models[i] = booster
            scores[i] = roc_auc_score(y_val, _sigmoid(_bmargin(booster, X_val)))
        best = max(scores.values())
        thr = abs(best) * eps if eps_mode == "relative" else eps
        kept = [i for i, sc in scores.items() if abs(sc - best) <= thr]
        for i in kept:
            g = models[i].get_score(importance_type="gain")
            imps[i] = np.array([g.get(f, 0.0) for f in data.features])
        selected = _maxmin(imps, {i: scores[i] for i in kept}, K, delta)

        explainer = self.params.get("explainer", "interventional")
        bg = X_ex.iloc[:n_bg]
        phis, bases = [], []
        for i in selected:
            if explainer == "interventional":
                ex = shap.TreeExplainer(models[i], data=bg, feature_perturbation="interventional",
                                        model_output="raw")
                phis.append(np.asarray(ex.shap_values(X_ex, check_additivity=False), dtype=np.float64))
                bases.append(np.full(len(X_ex), float(np.ravel(ex.expected_value)[0])))
            elif explainer == "path":
                # control (v0.3.1): same path-dependent TreeSHAP as the baselines
                contrib = models[i].predict(xgb.DMatrix(X_ex), pred_contribs=True).astype(np.float64)
                phis.append(contrib[:, :-1])
                bases.append(contrib[:, -1])
            else:
                raise ValueError(f"unknown explainer {explainer!r}")
        sel = [models[i] for i in selected]

        def predict_proba(X):
            return _sigmoid(np.mean([_bmargin(b, X) for b in sel], axis=0))

        return ReplicateOutput(np.mean(phis, axis=0), np.mean(bases, axis=0), predict_proba,
                               info={"n_kept": len(kept), "n_selected": len(selected)})


BASELINES = {SingleXGB.name: SingleXGB, SeedEnsemble.name: SeedEnsemble, DASH.name: DASH}
