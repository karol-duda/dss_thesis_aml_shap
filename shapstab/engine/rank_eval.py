"""Coverage evaluation for methods that report feature-rank intervals (v0.6).

The target is the rank of theta_j = E_seed[mean_i |phi_ij|] for the
protocol's XGBoost. The engine estimates it from its own reference models,
trained on seeds that no baseline or candidate replicate uses, so a method
cannot influence the reference it is judged against.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from . import config as C
from .baselines import train_xgb, tree_shap
from .data import DataSplits


def ranks(theta: np.ndarray, features: list[str]) -> np.ndarray:
    """Rank 1 = largest; ties broken by feature name, as in metrics.top_k."""
    order = sorted(range(len(features)), key=lambda j: (-theta[j], features[j]))
    r = np.empty(len(features), dtype=int)
    r[order] = np.arange(1, len(features) + 1)
    return r


def reference(data: DataSplits, seed_base: int, n_models: int = C.RANK_REF_MODELS,
              log=None) -> dict:
    feats = data.features
    G = np.empty((n_models, len(feats)))
    for i in range(n_models):
        model = train_xgb(data, seed_base + i)
        phi, _ = tree_shap(model, data.explain[0])
        G[i] = np.abs(phi).mean(axis=0)
        if log and (i + 1) % 10 == 0:
            log(f"  reference model {i + 1}/{n_models}")
    theta = G.mean(axis=0)
    rank = ranks(theta, feats)
    # the reference's own uncertainty: bootstrap over reference models
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    boot = np.empty((C.BOOTSTRAP_B, len(feats)), dtype=int)
    for b in range(C.BOOTSTRAP_B):
        boot[b] = ranks(G[rng.integers(0, n_models, n_models)].mean(axis=0), feats)
    a = (1 - C.RANK_REF_LEVEL) / 2
    lo = np.floor(np.quantile(boot, a, axis=0)).astype(int)
    hi = np.ceil(np.quantile(boot, 1 - a, axis=0)).astype(int)
    return {"theta": theta, "rank": rank, "lo": lo, "hi": hi, "n_models": n_models}


def parse_intervals(info: dict | None, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Validate a method's reported intervals; raise on anything malformed."""
    if not info or "rank_intervals" not in info:
        raise ValueError("replicate reports no rank_intervals")
    if float(info.get("rank_level", 0)) < C.RANK_LEVEL:
        raise ValueError(f"rank_level must be >= {C.RANK_LEVEL}")
    iv, p = info["rank_intervals"], len(features)
    if set(iv) != set(features):
        raise ValueError("rank_intervals must cover exactly the data's features")
    lo = np.array([int(iv[f][0]) for f in features])
    hi = np.array([int(iv[f][1]) for f in features])
    if (lo < 1).any() or (hi > p).any() or (lo > hi).any():
        raise ValueError("rank intervals must satisfy 1 <= lo <= hi <= p")
    return lo, hi


def replicate_coverage(lo: np.ndarray, hi: np.ndarray, ref: dict) -> dict:
    r, rlo, rhi = ref["rank"], ref["lo"], ref["hi"]
    ev = r <= C.RANK_EVAL_DEPTH
    inside = (lo <= r) & (r <= hi)
    overlap = (lo <= rhi) & (rlo <= hi)
    out = {
        "simultaneous": float(inside[ev].all()),
        "marginal": float(inside[ev].mean()),
        "simultaneous_tie_aware": float(overlap[ev].all()),
        "simultaneous_all_features": float(inside.all()),
        "mean_width": float((hi - lo + 1)[ev].mean()),
    }
    for k in C.K_VALUES:
        sure, possible = hi <= k, lo <= k
        out[f"false_inclusion_k{k}"] = float((sure & (r > k)).any())
        out[f"missed_k{k}"] = float(((r <= k) & ~possible).any())
        out[f"n_sure_k{k}"] = int(sure.sum())
        out[f"n_possible_k{k}"] = int(possible.sum())
    return out


def _sure_jaccard(sets: list[set]) -> float:
    vals = [1.0 if not (a | b) else len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
    return float(np.mean(vals))


def evaluate(replicates: list[dict], ref: dict, features: list[str]) -> dict:
    per, sure_sets = [], {k: [] for k in C.K_VALUES}
    for rep in replicates:
        lo, hi = parse_intervals(rep.get("info"), features)
        per.append(replicate_coverage(lo, hi, ref))
        for k in C.K_VALUES:
            sure_sets[k].append({features[j] for j in np.flatnonzero(hi <= k)})
    rng = np.random.default_rng(C.BOOTSTRAP_SEED + 2)
    n = len(per)
    summary = {}
    for key in per[0]:
        x = np.array([p[key] for p in per], dtype=float)
        bs = np.array([x[rng.integers(0, n, n)].mean() for _ in range(C.BOOTSTRAP_B)])
        summary[key] = {"mean": float(x.mean()),
                        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    for k in C.K_VALUES:
        summary[f"sure_jaccard_k{k}"] = _sure_jaccard(sure_sets[k])
    # admissible only if simultaneous coverage is not significantly below nominal
    guard = summary["simultaneous"]["ci95"][1] >= C.RANK_LEVEL
    top = np.argsort(ref["rank"])[:C.RANK_EVAL_DEPTH]
    return {
        "summary": summary,
        "guard": bool(guard),
        "reference": {"n_models": ref["n_models"],
                      "top": [{"feature": features[j], "rank": int(ref["rank"][j]),
                               "theta": float(ref["theta"][j]),
                               "ci": [int(ref["lo"][j]), int(ref["hi"][j])]} for j in top]},
        "per_replicate": per,
    }
