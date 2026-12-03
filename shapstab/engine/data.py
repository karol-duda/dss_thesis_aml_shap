"""Synthetic AML-like data with known ground truth and known feature lineage."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@dataclass(frozen=True)
class DataSplits:
    train: tuple[pd.DataFrame, np.ndarray]
    val: tuple[pd.DataFrame, np.ndarray]
    test: tuple[pd.DataFrame, np.ndarray]
    explain: tuple[pd.DataFrame, np.ndarray]
    groups: dict[str, str]                 # feature -> lineage group
    informative_groups: frozenset[str]
    data_hash: str
    name: str = "synthetic_dev"
    meta: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return list(self.train[0].columns)


def _calibrate_intercept(lin: np.ndarray, prevalence: float) -> float:
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(lin + mid)))).mean() > prevalence:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def make_synthetic(
    n: int = C.N_SAMPLES,
    seed: int = C.DATA_SEED,
    coefs: tuple[float, ...] = C.GROUP_COEFS,
    prevalence: float = C.PREVALENCE,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, str], frozenset[str]]:
    rng = np.random.default_rng(seed)
    cols: dict[str, np.ndarray] = {}
    groups: dict[str, str] = {}

    z = rng.standard_normal((n, len(coefs)))
    for g in range(len(coefs)):
        zg = z[:, g]
        name = f"g{g}"
        cols[f"{name}_src"] = zg + 0.30 * rng.standard_normal(n)
        cols[f"{name}_agg"] = zg + 0.15 * rng.standard_normal(n)
        noisy = zg + 0.30 * rng.standard_normal(n)
        cols[f"{name}_freq"] = pd.Series(noisy).rank(pct=True).to_numpy()
        for suffix in ("src", "agg", "freq"):
            groups[f"{name}_{suffix}"] = name

    for i in range(C.N_NOISE_INDEPENDENT):
        cols[f"n{i}"] = rng.standard_normal(n)
        groups[f"n{i}"] = f"n{i}"
    r = C.NOISE_BLOCK_RHO
    for b in range(C.N_NOISE_BLOCKS):
        shared = rng.standard_normal(n)
        for j in range(C.NOISE_BLOCK_SIZE):
            cols[f"nb{b}_{j}"] = np.sqrt(r) * shared + np.sqrt(1 - r) * rng.standard_normal(n)
            groups[f"nb{b}_{j}"] = f"nb{b}"

    lin = z @ np.asarray(coefs) + C.INTERACTION_COEF * z[:, 0] * z[:, 1]
    lin = lin + _calibrate_intercept(lin, prevalence)
    y = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(np.int8)

    X = pd.DataFrame(cols).astype(np.float32)
    informative = frozenset(f"g{g}" for g in range(len(coefs)) if coefs[g] != 0)
    return X, y, groups, informative


def _hash(X: pd.DataFrame, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(",".join(X.columns).encode())
    h.update(np.ascontiguousarray(X.to_numpy()).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


def split(X, y, groups, informative, seed: int, name: str) -> DataSplits:
    """Stratified random split (synthetic data is i.i.d.; real data adapters
    must use a temporal split instead)."""
    rng = np.random.default_rng(seed + 1)
    idx = {k: [] for k in C.SPLIT_FRACTIONS}
    for cls in (0, 1):
        members = rng.permutation(np.flatnonzero(y == cls))
        start = 0
        for i, (k, frac) in enumerate(C.SPLIT_FRACTIONS.items()):
            end = len(members) if i == len(C.SPLIT_FRACTIONS) - 1 else start + int(round(frac * len(members)))
            idx[k].extend(members[start:end])
            start = end
    parts = {k: (X.iloc[np.sort(v)].reset_index(drop=True), y[np.sort(v)]) for k, v in idx.items()}
    return DataSplits(
        **parts, groups=groups, informative_groups=informative,
        data_hash=_hash(X, y), name=name,
        meta={"n": len(y), "prevalence": float(y.mean()), "p": X.shape[1]},
    )


def load_dev(n: int = C.N_SAMPLES) -> DataSplits:
    X, y, groups, inf = make_synthetic(n=n, seed=C.DATA_SEED)
    return split(X, y, groups, inf, seed=C.DATA_SEED, name="synthetic_dev")


def read_confirm_secret() -> int:
    raw = os.environ.get(C.CONFIRM_SEED_ENV)
    path = Path(os.path.expanduser(C.CONFIRM_SEED_FILE))
    if raw is None and path.exists():
        raw = path.read_text().strip()
    if not raw:
        raise PermissionError(
            "Confirmation secret not set. A human must set "
            f"${C.CONFIRM_SEED_ENV} or create {C.CONFIRM_SEED_FILE}."
        )
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def load_confirm(secret: int, n: int = C.N_SAMPLES) -> DataSplits:
    """A fresh draw from the same generator with a secret seed: tests that a
    method's gain generalises beyond the dev draw it was tuned on."""
    X, y, groups, inf = make_synthetic(n=n, seed=secret)
    return split(X, y, groups, inf, seed=secret, name="synthetic_confirm")
