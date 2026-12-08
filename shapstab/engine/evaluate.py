"""Run a method under the frozen protocol and judge it against the baseline."""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .data import DataSplits
from .method_api import Method


def replicate_seeds(r: int, m: int, base: int) -> list[int]:
    return list(range(base + r * m, base + (r + 1) * m))


def run_replicates(method: Method, data: DataSplits, n_rep: int, seed_base: int, log=None) -> dict:
    feats = data.features
    X_tr = data.train[0]
    X_val, y_val = data.val
    X_te, y_te = data.test
    fill = X_tr.mean()
    reps = []
    for r in range(n_rep):
        seeds = replicate_seeds(r, method.models_per_replicate, seed_base)
        t0 = time.perf_counter()
        out = method.fit_explain(data, seeds)
        fit_s = time.perf_counter() - t0
        if log:
            log(f"  replicate {r + 1}/{n_rep} done in {fit_s:.0f}s")
        if out.local_attr.shape != (len(data.explain[0]), len(feats)):
            raise ValueError(f"local_attr has shape {out.local_attr.shape}")
        imp = M.global_importance(out.local_attr, feats)
        p_val = out.predict_proba(X_val)
        p_te = out.predict_proba(X_te)
        thr = M.threshold_at_fpr(y_val, p_val, C.TARGET_FPR)
        reps.append({
            "seeds": seeds,
            "importance": imp,
            "fit_seconds": fit_s,
            "pr_auc": M.pr_auc(y_te, p_te),
            "roc_auc": M.roc_auc(y_te, p_te),
            "recall_at_fpr": M.recall_at_threshold(y_te, p_te, thr),
            "realised_fpr": M.fpr_at_threshold(y_te, p_te, thr),
            "local_acc_err": M.local_accuracy_error(
                out.local_attr, out.base_value, out.predict_proba(data.explain[0])),
            "entropy": M.normalised_entropy(imp),
            "nonzero": int((imp > 0).sum()),
            "deletion": M.deletion_gap(out.predict_proba, imp, X_te, y_te, fill,
                                       C.DELETION_K, C.DELETION_RANDOM_DRAWS, C.DELETION_RNG_SEED),
            # ground truth exists only for synthetic data
            "informative_share_top5": float(np.mean(
                [data.groups[f] in data.informative_groups for f in M.top_k(imp, 5)]))
            if data.informative_groups else float("nan"),
            "info": out.info,
        })
    return {"replicates": reps}


def pair_matrices(reps: list[dict], groups: dict[str, str]) -> dict[str, np.ndarray]:
    n = len(reps)
    names = ["spearman", "kendall"] + [f"jaccard_k{k}" for k in C.K_VALUES] \
        + [f"group_jaccard_k{k}" for k in C.GROUP_K_VALUES]
    mats = {nm: np.full((n, n), np.nan) for nm in names}
    gimps = [M.group_importance(r["importance"], groups) for r in reps]
    for i, j in combinations(range(n), 2):
        a, b = reps[i]["importance"], reps[j]["importance"]
        vals = {"spearman": M.spearman(a, b), "kendall": M.kendall(a, b)}
        for k in C.K_VALUES:
            vals[f"jaccard_k{k}"] = M.topk_jaccard(a, b, k)
        for k in C.GROUP_K_VALUES:
            vals[f"group_jaccard_k{k}"] = M.topk_jaccard(gimps[i], gimps[j], k)
        for nm, v in vals.items():
            mats[nm][i, j] = mats[nm][j, i] = v
    return mats


def bootstrap_pair_mean(mat: np.ndarray, rng: np.random.Generator, B: int) -> np.ndarray:
    """Model-level bootstrap: resample replicates, average over pairs of
    distinct draws. Respects the dependence between pairs sharing a replicate."""
    n = mat.shape[0]
    out = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        while len(np.unique(idx)) < 2:          # need at least one distinct pair
            idx = rng.integers(0, n, n)
        sub = mat[np.ix_(idx, idx)]
        same = idx[:, None] == idx[None, :]
        out[b] = np.nanmean(np.where(same, np.nan, sub))
    return out


def summarise(result: dict, groups: dict[str, str], seed_offset: int = 0) -> dict:
    reps = result["replicates"]
    mats = pair_matrices(reps, groups)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED + seed_offset)
    stab, boots = {}, {}
    for nm, mat in mats.items():
        bs = bootstrap_pair_mean(mat, rng, C.BOOTSTRAP_B)
        iu = np.triu_indices(len(reps), 1)
        stab[nm] = {"mean": float(np.mean(mat[iu])),
                    "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        boots[nm] = bs
    scalar = lambda key: [r[key] for r in reps]
    perf = {k: {"mean": float(np.mean(scalar(k))), "std": float(np.std(scalar(k), ddof=1))}
            for k in ("pr_auc", "roc_auc", "recall_at_fpr", "realised_fpr", "fit_seconds",
                      "informative_share_top5", "entropy")}
    perf["deletion_gap"] = {"mean": float(np.mean([r["deletion"]["gap"] for r in reps])),
                            "std": float(np.std([r["deletion"]["gap"] for r in reps], ddof=1))}
    perf["local_acc_err_max"] = float(max(scalar("local_acc_err")))
    perf["nonzero_min"] = int(min(scalar("nonzero")))
    return {"stability": stab, "other": perf, "_boots": boots}


def guards(cand: dict, base: dict) -> dict:
    o, bo = cand["other"], base["other"]
    g = {
        "local_accuracy": o["local_acc_err_max"] <= C.LOCAL_ACCURACY_TOL,
        "non_degenerate": (o["entropy"]["mean"] <= C.MAX_NORMALISED_ENTROPY
                           and o["nonzero_min"] >= C.MIN_NONZERO_FEATURES),
        "performance_noninferior": o["pr_auc"]["mean"] >= bo["pr_auc"]["mean"] - C.PERF_NONINFERIORITY_MARGIN,
        # If the baseline's own deletion gap is not positive, the fidelity test is
        # uninformative on this data and nothing can be admitted (v0.2.1).
        "fidelity_floor": (bo["deletion_gap"]["mean"] > 0 and
                           o["deletion_gap"]["mean"] >= C.FIDELITY_FLOOR_RATIO * bo["deletion_gap"]["mean"]),
    }
    g["all_passed"] = all(g.values())
    return g


def compare(cand: dict, base: dict) -> dict:
    """Difference in each stability metric with a bootstrap CI. Candidate and
    baseline replicates use independent bootstrap draws (disjoint models)."""
    out = {}
    for nm in cand["_boots"]:
        d = cand["_boots"][nm] - base["_boots"][nm]
        out[nm] = {"delta": cand["stability"][nm]["mean"] - base["stability"][nm]["mean"],
                   "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def importance_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame({i: r["importance"] for i, r in enumerate(result["replicates"])})
