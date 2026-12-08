"""Seed ensemble that also reports simultaneous confidence intervals for
feature ranks (design: reports/Projekt niepewność rang.md).

Within one replicate the m models have independent seeds, so their global
importances G[s, j] = mean_i |phi_ij| are i.i.d. draws around
theta_j = E_seed[G(seed, j)]. Features are compared in pairs on the same m
models (d_s = G[s, j] - G[s, l]; substitutes are negatively correlated, which
pairing exploits). A pair is ordered when its studentised mean difference
exceeds a critical value that holds simultaneously over all pairs; the rank
interval of j is then
    [1 + #{l ordered above j},  p - #{l ordered below j}],
following the construction of Mogstad, Romano, Shaikh & Wilhelm (2024).

Correction (pre-registered): "maxt" = studentised bootstrap of the maximum
|t| over all pairs, resampling models (primary); "holm" = Holm step-down on
t-tests with m-1 degrees of freedom (conservative check).

The point output is the plain seed ensemble, so the engine's guards apply
unchanged. The per-model importances are returned too, so other corrections
can be studied post hoc without retraining (clearly labelled post hoc).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from shapstab.engine.baselines import _sigmoid, margin, train_xgb, tree_shap
from shapstab.engine.method_api import Method, ReplicateOutput


def _pair_t(D_mean: np.ndarray, D_sd: np.ndarray, m: int) -> np.ndarray:
    """t statistic for every ordered pair; 0 where the pair never differs,
    +-inf where it differs by a constant."""
    se = D_sd / np.sqrt(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, D_mean / se, np.sign(D_mean) * np.inf)
    t[(se == 0) & (D_mean == 0)] = 0.0
    return t


def _diff_stats(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = G.mean(axis=0)
    D_mean = mean[:, None] - mean[None, :]
    # var(G_j - G_l) = var_j + var_l - 2 cov_jl
    C = np.cov(G, rowvar=False, ddof=1)
    v = np.diag(C)
    D_var = np.maximum(v[:, None] + v[None, :] - 2 * C, 0.0)
    return D_mean, np.sqrt(D_var)


def maxt_critical(G: np.ndarray, level: float, B: int, rng: np.random.Generator) -> float:
    """Bootstrap quantile of max_{j<l} |dbar*_jl - dbar_jl| / se_jl, with se_jl
    from the original sample (Mogstad et al. 2024). Re-estimating se inside
    each resample is degenerate for small m: resamples with few distinct
    models give near-zero se and a critical value in the hundreds."""
    m, p = G.shape
    D_mean, D_sd = _diff_stats(G)
    iu = np.triu_indices(p, 1)
    se = D_sd[iu] / np.sqrt(m)
    ok = se > 0
    if not ok.any():
        return 0.0
    mu = G.mean(axis=0)
    mx = np.empty(B)
    for b in range(B):
        mb = G[rng.integers(0, m, m)].mean(axis=0) - mu
        dev = np.abs(mb[:, None] - mb[None, :])[iu]
        mx[b] = np.max(dev[ok] / se[ok])
    return float(np.quantile(mx, level))


def ordered_pairs(G: np.ndarray, level: float, correction: str, B: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Boolean matrix A with A[j, l] = True when theta_j > theta_l is declared."""
    m, p = G.shape
    D_mean, D_sd = _diff_stats(G)
    t = _pair_t(D_mean, D_sd, m)
    if correction == "maxt":
        return t > maxt_critical(G, level, B, rng)
    if correction == "holm":
        iu = np.triu_indices(p, 1)
        tu = t[iu]
        pv = 2 * stats.t.sf(np.abs(tu), df=m - 1)
        order = np.argsort(pv)
        alpha = 1 - level
        n = len(pv)
        reject = np.zeros(n, dtype=bool)
        for rank_i, idx in enumerate(order):
            if pv[idx] > alpha / (n - rank_i):
                break
            reject[idx] = True
        A = np.zeros((p, p), dtype=bool)
        j, l = iu[0][reject], iu[1][reject]
        up = tu[reject] > 0
        A[j[up], l[up]] = True
        A[l[~up], j[~up]] = True
        return A
    raise ValueError(f"unknown correction {correction!r}")


def rank_intervals(G: np.ndarray, level: float = 0.90, correction: str = "maxt",
                   B: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    A = ordered_pairs(G, level, correction, B, np.random.default_rng(seed))
    p = G.shape[1]
    lo = 1 + A.sum(axis=0)          # features declared above j
    hi = p - A.sum(axis=1)          # features declared below j
    return lo, hi


class RankIntervals(Method):
    """Seed ensemble + simultaneous rank intervals over seeds (m=10, 90%, max-t)."""
    name = "rank_intervals"

    def __init__(self, **params):
        super().__init__(**params)
        self.models_per_replicate = int(params.get("m", 10))
        self.level = float(params.get("level", 0.90))
        self.correction = str(params.get("correction", "maxt"))
        self.B = int(params.get("B", 2000))

    def fit_explain(self, data, seeds):
        X_exp = data.explain[0]
        models = [train_xgb(data, s) for s in seeds]
        parts = [tree_shap(m, X_exp) for m in models]
        G = np.array([np.abs(p[0]).mean(axis=0) for p in parts])
        lo, hi = rank_intervals(G, self.level, self.correction, self.B, seed=seeds[0])
        phi = np.mean([p[0] for p in parts], axis=0)
        base = np.mean([p[1] for p in parts], axis=0)
        feats = data.features
        info = {
            "rank_level": self.level,
            "rank_intervals": {f: [int(lo[j]), int(hi[j])] for j, f in enumerate(feats)},
            "per_model_importance": np.round(G, 8).tolist(),
        }
        return ReplicateOutput(
            phi, base, lambda X: _sigmoid(np.mean([margin(m, X) for m in models], axis=0)), info)
