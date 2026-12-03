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
    return model.get_booster().predict(xgb.DMatrix(X), output_margin=True).astype(np.float64)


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


BASELINES = {SingleXGB.name: SingleXGB, SeedEnsemble.name: SeedEnsemble}
