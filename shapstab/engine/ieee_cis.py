"""IEEE-CIS Fraud Detection adapter (Vesta, Kaggle 2019).

Fixes the thesis' known leakage (KNOWN_ISSUES B1): every engineered feature
uses only transactions strictly earlier in time. Splits are temporal; the
last 15% of time is held out for confirmation and is never read on the dev
split.

Engineered features mirror the thesis:
  * frequency encodings card1_FE, addr1_FE, P_emaildomain_FE
    (here: number of earlier transactions with the same value);
  * uid = card1 + addr1 + (day - D1), with mean and std of TransactionAmt,
    D9 and D11 over the uid's earlier transactions.
Lineage groups tie each source column to the features derived from it, which
is the redundancy that drove the thesis' top-5 instability (KNOWN_ISSUES A8).
All other columns are their own group.

Residual caveat (not fixable here): Vesta labels later transactions of a
charged-back account as fraud, so past-only uid aggregates can still carry
label information across the time split.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import DataSplits

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "ieee-cis"

UID_AGG_COLS = ("TransactionAmt", "D9", "D11")
FE_COLS = ("card1", "addr1", "P_emaildomain")
DROP = ("TransactionID", "isFraud", "TransactionDT")


def past_count(key: pd.Series) -> pd.Series:
    """Number of earlier rows with the same key (NaN key -> NaN). Rows must be
    in time order."""
    out = key.groupby(key, sort=False, dropna=True).cumcount().astype("float64")
    return out.where(key.notna())


def past_mean_std(key: pd.Series, x: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Mean and sample std of x over earlier rows with the same key (strictly
    before the current row; missing x ignored). Rows must be in time order."""
    valid = x.notna().astype("float64")
    xv = x.fillna(0.0).astype("float64")

    def grp(s):
        return s.groupby(key, sort=False, dropna=True).cumsum()

    n = grp(valid) - valid
    s1 = grp(xv) - xv
    s2 = grp(xv * xv) - xv * xv
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (s1 / n).where(n > 0)
        var = (s2 / n - mean ** 2).clip(lower=0)
        std = np.sqrt(var * n / (n - 1)).where(n > 1)
    return mean.where(key.notna()), std.where(key.notna())


def build_features(tx: pd.DataFrame, ident: pd.DataFrame | None = None):
    """Return (X float32, y, groups) with rows in time order."""
    df = tx.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    if ident is not None:
        df = df.merge(ident, on="TransactionID", how="left", validate="one_to_one")
    groups: dict[str, str] = {}

    for c in FE_COLS:
        df[f"{c}_FE"] = past_count(df[c])
        groups[f"{c}_FE"] = c

    day = df["TransactionDT"] // 86_400
    d1n = (day - df["D1"]).astype("Int64").astype("string")
    uid = df["card1"].astype("Int64").astype("string") + "_" \
        + df["addr1"].astype("Int64").astype("string") + "_" + d1n
    for c in UID_AGG_COLS:
        df[f"{c}_uid_mean"], df[f"{c}_uid_std"] = past_mean_std(uid, df[c])
        groups[f"{c}_uid_mean"] = groups[f"{c}_uid_std"] = c

    for c in df.select_dtypes(exclude="number").columns:
        df[c] = pd.factorize(df[c])[0].astype("float64")
        df.loc[df[c] < 0, c] = np.nan

    y = df["isFraud"].to_numpy(np.int8)
    X = df.drop(columns=list(DROP)).astype(np.float32)
    for f in X.columns:
        groups.setdefault(f, f)
    return X, y, groups


def _hash(X: pd.DataFrame, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(",".join(X.columns).encode())
    h.update(np.ascontiguousarray(X.to_numpy()).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


def _cut(n: int, bounds: dict[str, tuple[float, float]]) -> dict[str, np.ndarray]:
    return {k: np.arange(int(round(a * n)), int(round(b * n))) for k, (a, b) in bounds.items()}


def _windows(split: str, confirm_fraction: float = C.IEEE_CONFIRM_FRACTION) -> dict[str, tuple[float, float]]:
    dev_end = 1.0 - confirm_fraction
    if split == "dev":
        out, start = {}, 0.0
        for k, frac in C.SPLIT_FRACTIONS.items():
            out[k] = (start, start + frac * dev_end)
            start += frac * dev_end
        return out
    if split == "confirm":
        # train/val on everything before the held-out period, test/explain in it
        tr_end = dev_end - C.SPLIT_FRACTIONS["val"] * dev_end
        mid = dev_end + 0.6 * confirm_fraction
        return {"train": (0.0, tr_end), "val": (tr_end, dev_end),
                "test": (dev_end, mid), "explain": (mid, 1.0)}
    raise ValueError(split)


def load(split: str = "dev", raw: Path = RAW) -> DataSplits:
    tx = pd.read_csv(raw / "train_transaction.csv")
    ident = pd.read_csv(raw / "train_identity.csv")
    X, y, groups = build_features(tx, ident)
    del tx, ident
    idx = _cut(len(y), _windows(split))
    if split == "dev":
        held_out_start = int(round((1.0 - C.IEEE_CONFIRM_FRACTION) * len(y)))
        assert max(v.max() for v in idx.values()) < held_out_start, "dev split touches held-out period"
    # explain: fixed-size stratified sample of the explain window (thesis: 10,000 rows)
    ex = idx["explain"]
    if len(ex) > C.IEEE_EXPLAIN_ROWS:
        rng = np.random.default_rng(C.DATA_SEED)
        pos, neg = ex[y[ex] == 1], ex[y[ex] == 0]
        n_pos = int(round(C.IEEE_EXPLAIN_ROWS * len(pos) / len(ex)))
        ex = np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False),
                                     rng.choice(neg, C.IEEE_EXPLAIN_ROWS - n_pos, replace=False)]))
        idx["explain"] = ex
    parts = {k: (X.iloc[v].reset_index(drop=True), y[v]) for k, v in idx.items()}
    return DataSplits(
        **parts, groups=groups, informative_groups=frozenset(),
        data_hash=_hash(X, y), name=f"ieee_cis_{split}",
        meta={"n": int(sum(len(v) for v in idx.values())), "p": X.shape[1],
              "prevalence": float(np.mean(np.concatenate([y[v] for v in idx.values()]))),
              "rows": {k: len(v) for k, v in idx.items()}},
    )
