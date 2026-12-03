"""Stability, fidelity and performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

# ── Rankings ──────────────────────────────────────────────────────────────────

def global_importance(local_attr: np.ndarray, features: list[str]) -> pd.Series:
    return pd.Series(np.abs(local_attr).mean(axis=0), index=features)


def top_k(imp: pd.Series, k: int) -> set[str]:
    # deterministic tie-break by feature name
    order = sorted(imp.index, key=lambda f: (-imp[f], f))
    return set(order[:k])


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def topk_jaccard(imp_a: pd.Series, imp_b: pd.Series, k: int) -> float:
    return jaccard(top_k(imp_a, k), top_k(imp_b, k))


def spearman(imp_a: pd.Series, imp_b: pd.Series) -> float:
    return float(spearmanr(imp_a.values, imp_b[imp_a.index].values).statistic)


def kendall(imp_a: pd.Series, imp_b: pd.Series) -> float:
    return float(kendalltau(imp_a.values, imp_b[imp_a.index].values).statistic)


def group_importance(imp: pd.Series, groups: dict[str, str]) -> pd.Series:
    return imp.groupby(imp.index.map(groups)).sum()


def normalised_entropy(imp: pd.Series) -> float:
    p = imp.values / imp.values.sum() if imp.values.sum() > 0 else np.full(len(imp), 1 / len(imp))
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(imp)))


# ── Performance ──────────────────────────────────────────────────────────────

def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def roc_auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def threshold_at_fpr(y_val, p_val, fpr: float) -> float:
    """Smallest threshold whose FPR on *validation* data is <= fpr."""
    neg = np.sort(p_val[y_val == 0])[::-1]
    n_fp = int(np.floor(fpr * len(neg)))
    return float(neg[n_fp]) if n_fp < len(neg) else float(neg[-1])


def recall_at_threshold(y, p, thr: float) -> float:
    return float((p[y == 1] > thr).mean())


def fpr_at_threshold(y, p, thr: float) -> float:
    return float((p[y == 0] > thr).mean())


# ── Fidelity ─────────────────────────────────────────────────────────────────

def local_accuracy_error(local_attr, base, proba) -> float:
    p = np.clip(proba, 1e-12, 1 - 1e-12)
    m = np.log(p / (1 - p))
    return float(np.max(np.abs(local_attr.sum(axis=1) + base - m)))


def deletion_gap(predict_proba, imp: pd.Series, X_test: pd.DataFrame, y_test,
                 fill: pd.Series, k: int, n_random: int, seed: int) -> dict:
    """PR-AUC drop when the top-k features are mean-imputed, minus the mean drop
    for random k-sets. Positive = the ranking points at features the predictor
    actually relies on."""
    base_score = pr_auc(y_test, predict_proba(X_test))

    def drop(feats):
        Xd = X_test.copy()
        for f in feats:
            Xd[f] = fill[f]
        return base_score - pr_auc(y_test, predict_proba(Xd))

    d_top = drop(sorted(top_k(imp, k)))
    rng = np.random.default_rng(seed)
    cols = list(X_test.columns)
    d_rand = float(np.mean([drop(rng.choice(cols, size=k, replace=False)) for _ in range(n_random)]))
    return {"drop_topk": d_top, "drop_random": d_rand, "gap": d_top - d_rand}
