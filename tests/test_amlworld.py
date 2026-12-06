"""AMLworld adapter: past-only features, temporal splits, real-data smoke test
on a slice of the file (the full file is too large for the test suite)."""

import numpy as np
import pandas as pd
import pytest

from shapstab.engine import amlworld as A
from shapstab.engine import config as C
from shapstab.engine.ieee_cis import _cut, _windows

FILE_COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
             "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format",
             "Is Laundering"]


def tx(rows):
    """rows: (timestamp, from, to, amount_usd, label); every account in bank 1."""
    return pd.DataFrame([[ts, "1", f, "1", t, a, "US Dollar", a, "US Dollar", "ACH", y]
                         for ts, f, t, a, y in rows], columns=FILE_COLS)


TOY = tx([
    ("2022/09/01 00:00", "A", "B", 100.0, 0),
    ("2022/09/01 00:00", "A", "C", 50.0, 0),    # same minute: must not see row 0
    ("2022/09/01 00:05", "A", "B", 300.0, 1),
    ("2022/09/01 00:07", "B", "A", 10.0, 0),
    ("2022/09/01 00:09", "A", "D", 20.0, 0),
])


def test_toy_counts_are_strictly_past():
    X, y, groups = A.build_features(TOY)
    np.testing.assert_array_equal(X["src_out_count"], [0, 0, 2, 0, 3])
    np.testing.assert_array_equal(X["src_out_partners"], [0, 0, 2, 0, 2])
    np.testing.assert_array_equal(X["pair_count"], [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(X["dst_in_count"], [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(X["src_in_count"], [0, 0, 0, 2, 1])
    np.testing.assert_allclose(X["src_out_mean_log"][2], np.log1p(75.0), rtol=1e-6)
    assert np.isnan(X["src_minutes_since_last"][0]) and np.isnan(X["src_minutes_since_last"][1])
    assert X["src_minutes_since_last"][2] == 5 and X["dst_minutes_since_last"][3] == 2
    assert set(groups.values()) >= {"amount", "src_out", "dst_in", "pair", "recency"}
    assert groups["amt_usd_log"] == groups["amt_paid_log"] == "amount"


def test_future_rows_do_not_change_past_features():
    rng = np.random.default_rng(0)
    accts = list("ABCDEFG")
    rows = []
    for i in range(400):
        f, t = rng.choice(accts, 2)
        rows.append((f"2022/09/01 {i // 60:02d}:{i % 60:02d}", f, t,
                     float(rng.integers(1, 1000)), int(rng.random() < 0.1)))
    full = A.build_features(tx(rows))[0]
    head = A.build_features(tx(rows[:250]))[0]
    pd.testing.assert_frame_equal(full.iloc[:250].reset_index(drop=True), head)


def test_tail_days_dropped_and_rows_sorted():
    rows = tx([("2022/09/11 00:00", "A", "B", 5.0, 1),
               ("2022/09/02 00:00", "A", "B", 5.0, 0),
               ("2022/09/01 00:00", "B", "A", 5.0, 0)])
    X, y, _ = A.build_features(rows)
    assert len(y) == 2 and list(y) == [0, 0]
    assert list(X["src_in_count"]) == [0, 1]       # A received from B on day 1


def test_dev_windows_never_touch_held_out():
    n = 1000
    idx = _cut(n, _windows("dev", C.AML_CONFIRM_FRACTION))
    assert max(v.max() for v in idx.values()) < round((1 - C.AML_CONFIRM_FRACTION) * n)


@pytest.mark.skipif(not (A.RAW / C.AML_FILE).exists(), reason="AMLworld data not present")
def test_real_slice_smoke():
    d = A.load("dev", nrows=200_000)
    assert d.train[0].shape[1] == d.meta["p"] == len(d.groups)
    assert not np.isinf(d.train[0].to_numpy()).any()
    assert d.train[1].sum() > 0
    rates = A.usd_rates(pd.DataFrame({"minute": [0], "pay_ccy": ["Euro"], "recv_ccy": ["US Dollar"],
                                      "amt_paid": [1.0], "amt_recv": [1.2]}))
    assert rates["Euro"] == pytest.approx(1.2)
