"""IBM AMLworld adapter (Altman et al. 2023, NeurIPS Datasets & Benchmarks),
HI-Small: synthetic bank transfers with laundering patterns, public licence.

Every engineered feature uses only transactions in *strictly earlier minutes*
(the file's resolution), so rows in the same minute never see each other and
the file order within a minute cannot leak labels. Splits are temporal: rows
are sorted by time, the last AML_CONFIRM_FRACTION is held out for
confirmation and the dev split divides the rest by SPLIT_FRACTIONS.

Data decisions:
  * Days after AML_LAST_DAY are dropped. HI-Small has 1,108 transactions on
    11-18 Sept, 59% of them laundering (vs 0.1% before): the generator only
    finishes open patterns there, so a test window in that tail would measure
    the artefact.
  * Amounts are converted to USD with exchange rates estimated from
    cross-currency transfers on the first day only (inside every training
    window), as median(Amount Received / Amount Paid).
  * Bank and account identifiers are not features; accounts are keyed by
    (bank, account).

Lineage groups tie features derived from the same source (e.g. the three
amount columns, or count / sum / mean / partners of the sender's past
outgoing transfers), which is the redundancy that drove instability in the
thesis (KNOWN_ISSUES A8).

Caveat: account history is cumulative from the first day, so counts grow over
time and the train and test windows differ in scale (temporal drift that a
deployed model would also face).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import DataSplits
from .ieee_cis import _cut, _hash, _windows

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "amlworld"

COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "recv_ccy",
        "amt_paid", "pay_ccy", "fmt", "y"]
_BIG = 1 << 20          # minutes per account key slot (> 18 days of minutes)


class PastIndex:
    """Strictly-earlier aggregates over events keyed by (account, minute).

    Events are sorted by key = account * _BIG + minute. For a query (a, t),
    entries with a smaller key and the same account are exactly the account's
    events in minutes before t."""

    def __init__(self, acct: np.ndarray, t: np.ndarray, **values: np.ndarray):
        key = acct.astype(np.int64) * _BIG + t.astype(np.int64)
        order = np.argsort(key, kind="stable")
        self.keys = key[order]
        self.cum = {k: np.concatenate([[0.0], np.cumsum(v[order].astype(np.float64))])
                    for k, v in values.items()}
        self.cum["count"] = np.arange(len(key) + 1, dtype=np.float64)

    def _bounds(self, acct, t):
        a = acct.astype(np.int64) * _BIG
        return (np.searchsorted(self.keys, a, "left"),
                np.searchsorted(self.keys, a + t.astype(np.int64), "left"))

    def before(self, name: str, acct: np.ndarray, t: np.ndarray) -> np.ndarray:
        lo, hi = self._bounds(acct, t)
        c = self.cum[name]
        return c[hi] - c[lo]

    def minutes_since_last(self, acct: np.ndarray, t: np.ndarray) -> np.ndarray:
        lo, hi = self._bounds(acct, t)
        prev = self.keys[np.maximum(hi - 1, 0)] % _BIG
        return np.where(hi > lo, t - prev, np.nan)


def _first_contacts(acct: np.ndarray, partner: np.ndarray, t: np.ndarray) -> PastIndex:
    """Index whose 'count' before (a, t) is the number of distinct partners of a
    first contacted in minutes before t."""
    df = pd.DataFrame({"a": acct, "p": partner, "t": t})
    first = df.groupby(["a", "p"], sort=False)["t"].min()
    a = first.index.get_level_values("a").to_numpy()
    return PastIndex(a, first.to_numpy())


def usd_rates(df: pd.DataFrame) -> dict[str, float]:
    """USD per unit of each currency, from cross-currency transfers on the
    first day only: rate(pay) = median(amt_recv * rate(recv) / amt_paid).
    Currencies never exchanged directly into USD are reached through ones
    whose rate is already known."""
    day0 = df[df["minute"] < 24 * 60]
    x = day0[(day0["pay_ccy"] != day0["recv_ccy"]) & (day0["amt_paid"] > 0)]
    x = x.assign(pay_ccy=x["pay_ccy"].astype(str), recv_ccy=x["recv_ccy"].astype(str))
    rates = {"US Dollar": 1.0}
    while True:
        known = x[x["recv_ccy"].isin(list(rates)) & ~x["pay_ccy"].isin(list(rates))]
        if known.empty:
            return rates
        r = known["amt_recv"] * known["recv_ccy"].map(rates) / known["amt_paid"]
        for ccy, v in r.groupby(known["pay_ccy"]).median().items():
            rates[ccy] = float(v)


def build_features(raw: pd.DataFrame):
    """Return (X float32, y, groups) with rows in time order. `raw` has the
    file's columns in the file's order."""
    df = raw.set_axis(COLS, axis=1)
    ts = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df = df[ts <= pd.Timestamp(C.AML_LAST_DAY) + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)]
    ts = ts.loc[df.index]
    df = df.assign(minute=((ts - ts.min()).dt.total_seconds() // 60).astype(np.int64),
                   hour=ts.dt.hour)
    df = df.sort_values("minute", kind="stable").reset_index(drop=True)

    # account = (bank, account); integer keys keep memory low on 5M rows
    n = len(df)
    bank = pd.factorize(pd.concat([df["from_bank"], df["to_bank"]], ignore_index=True))[0]
    acct = pd.factorize(pd.concat([df["from_acct"], df["to_acct"]], ignore_index=True))[0]
    codes = pd.factorize(bank.astype(np.int64) * (acct.max() + 1) + acct)[0]
    src, dst = codes[:n], codes[n:]
    del bank, acct
    t = df["minute"].to_numpy()

    rates = usd_rates(df)
    usd = (df["amt_paid"] * df["pay_ccy"].astype(str).map(rates).astype("float64")).to_numpy(np.float64)
    usd_ok = np.nan_to_num(usd, nan=0.0)

    out = PastIndex(src, t, amt=usd_ok, amt2=usd_ok ** 2)      # sending events
    inn = PastIndex(dst, t, amt=usd_ok)                         # receiving events
    any_role = PastIndex(np.concatenate([src, dst]), np.concatenate([t, t]))
    pair = PastIndex(src.astype(np.int64) * (codes.max() + 1) + dst, t, amt=usd_ok)
    out_partners = _first_contacts(src, dst, t)
    in_partners = _first_contacts(dst, src, t)

    F, groups = {}, {}

    def add(name, values, group):
        F[name] = np.asarray(values, dtype=np.float64)
        groups[name] = group

    lg = np.log1p
    add("amt_usd_log", lg(usd), "amount")
    add("amt_paid_log", lg(df["amt_paid"]), "amount")
    add("amt_recv_log", lg(df["amt_recv"]), "amount")
    add("pay_ccy", pd.factorize(df["pay_ccy"])[0], "currency")
    add("recv_ccy", pd.factorize(df["recv_ccy"])[0], "currency")
    add("cross_ccy", df["pay_ccy"].astype(str) != df["recv_ccy"].astype(str), "currency")
    add("payment_format", pd.factorize(df["fmt"])[0], "payment_format")
    add("hour", df["hour"], "hour")
    add("same_bank", df["from_bank"] == df["to_bank"], "pair_type")
    add("self_transfer", src == dst, "pair_type")

    with np.errstate(invalid="ignore", divide="ignore"):
        cnt = out.before("count", src, t)
        s1, s2 = out.before("amt", src, t), out.before("amt2", src, t)
        mean = np.where(cnt > 0, s1 / cnt, np.nan)
        std = np.where(cnt > 1, np.sqrt(np.clip(s2 / cnt - mean ** 2, 0, None) * cnt / (cnt - 1)), np.nan)
        add("src_out_count", cnt, "src_out")
        add("src_out_sum_log", lg(s1), "src_out")
        add("src_out_mean_log", lg(mean), "src_out")
        add("src_out_std_log", lg(std), "src_out")
        add("src_out_partners", out_partners.before("count", src, t), "src_out")
        add("amt_vs_src_mean", np.log((usd + 1) / (mean + 1)), "amount")

        add("src_in_count", inn.before("count", src, t), "src_in")
        add("src_in_sum_log", lg(inn.before("amt", src, t)), "src_in")
        add("src_in_partners", in_partners.before("count", src, t), "src_in")

        dcnt = inn.before("count", dst, t)
        dsum = inn.before("amt", dst, t)
        add("dst_in_count", dcnt, "dst_in")
        add("dst_in_sum_log", lg(dsum), "dst_in")
        add("dst_in_mean_log", lg(np.where(dcnt > 0, dsum / dcnt, np.nan)), "dst_in")
        add("dst_in_partners", in_partners.before("count", dst, t), "dst_in")

        add("dst_out_count", out.before("count", dst, t), "dst_out")
        add("dst_out_sum_log", lg(out.before("amt", dst, t)), "dst_out")
        add("dst_out_partners", out_partners.before("count", dst, t), "dst_out")

        pk = src.astype(np.int64) * (codes.max() + 1) + dst
        add("pair_count", pair.before("count", pk, t), "pair")
        add("pair_sum_log", lg(pair.before("amt", pk, t)), "pair")

        add("src_minutes_since_last", any_role.minutes_since_last(src, t), "recency")
        add("dst_minutes_since_last", any_role.minutes_since_last(dst, t), "recency")

    X = pd.DataFrame(F).astype(np.float32)
    y = df["y"].to_numpy(np.int8)
    return X, y, groups


def load(split: str = "dev", raw: Path = RAW, nrows: int | None = None) -> DataSplits:
    cat = "category"
    tx = pd.read_csv(raw / C.AML_FILE, nrows=nrows,
                     dtype={"From Bank": "int64", "To Bank": "int64", "Receiving Currency": cat,
                            "Payment Currency": cat, "Payment Format": cat})
    X, y, groups = build_features(tx)
    del tx
    idx = _cut(len(y), _windows(split, C.AML_CONFIRM_FRACTION))
    if split == "dev":
        held_out_start = int(round((1.0 - C.AML_CONFIRM_FRACTION) * len(y)))
        assert max(v.max() for v in idx.values()) < held_out_start, "dev split touches held-out period"
    ex = idx["explain"]
    if len(ex) > C.AML_EXPLAIN_ROWS:
        rng = np.random.default_rng(C.DATA_SEED)
        pos, neg = ex[y[ex] == 1], ex[y[ex] == 0]
        n_pos = int(round(C.AML_EXPLAIN_ROWS * len(pos) / len(ex)))
        idx["explain"] = np.sort(np.concatenate([
            rng.choice(pos, n_pos, replace=False),
            rng.choice(neg, C.AML_EXPLAIN_ROWS - n_pos, replace=False)]))
    parts = {k: (X.iloc[v].reset_index(drop=True), y[v]) for k, v in idx.items()}
    return DataSplits(
        **parts, groups=groups, informative_groups=frozenset(),
        data_hash=_hash(X, y), name=f"amlworld_hi_small_{split}",
        meta={"n": int(sum(len(v) for v in idx.values())), "p": X.shape[1],
              "prevalence": float(np.mean(np.concatenate([y[v] for v in idx.values()]))),
              "rows": {k: len(v) for k, v in idx.items()}},
    )
