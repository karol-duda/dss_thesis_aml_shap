import numpy as np
import pandas as pd
import pytest

from shapstab.engine import config as C
from shapstab.engine import ieee_cis as I


def test_past_count_uses_only_earlier_rows():
    key = pd.Series(["a", "b", "a", None, "a"])
    assert I.past_count(key).tolist()[:3] == [0.0, 0.0, 1.0]
    assert np.isnan(I.past_count(key)[3])
    assert I.past_count(key)[4] == 2.0


def test_past_mean_std_excludes_current_and_future():
    key = pd.Series(["a", "a", "a", "b", "a"])
    x = pd.Series([1.0, 3.0, np.nan, 10.0, 100.0])
    mean, std = I.past_mean_std(key, x)
    assert np.isnan(mean[0])                      # no history
    assert mean[1] == 1.0 and np.isnan(std[1])    # one earlier value
    assert mean[2] == 2.0 and std[2] == pytest.approx(np.std([1, 3], ddof=1))
    assert mean[4] == 2.0                         # NaN ignored, 100 (itself) excluded
    assert np.isnan(mean[3])


def test_future_rows_do_not_change_past_features():
    rng = np.random.default_rng(0)
    n = 300
    tx = pd.DataFrame({
        "TransactionID": np.arange(n), "TransactionDT": np.sort(rng.integers(86400, 86400 * 30, n)),
        "isFraud": rng.integers(0, 2, n), "TransactionAmt": rng.random(n) * 100,
        "card1": rng.integers(0, 5, n), "addr1": rng.integers(0, 3, n).astype(float),
        "P_emaildomain": rng.choice(["x", "y", None], n), "D1": rng.integers(0, 3, n).astype(float),
        "D9": rng.random(n), "D11": rng.random(n),
    })
    X_full, _, _ = I.build_features(tx)
    X_half, _, _ = I.build_features(tx.iloc[:150])
    pd.testing.assert_frame_equal(X_full.iloc[:150].reset_index(drop=True), X_half)


def test_dev_windows_stay_before_held_out_period():
    w = I._windows("dev")
    assert max(b for _, b in w.values()) == pytest.approx(1 - C.IEEE_CONFIRM_FRACTION)
    c = I._windows("confirm")
    assert c["test"][0] == pytest.approx(1 - C.IEEE_CONFIRM_FRACTION) and c["explain"][1] == 1.0


@pytest.mark.skipif(not (I.RAW / "train_transaction.csv").exists(), reason="IEEE-CIS not downloaded")
def test_real_ieee_dev_split():
    d = I.load("dev")
    assert d.meta["p"] > 400 and len(d.explain[1]) == C.IEEE_EXPLAIN_ROWS
    assert d.groups["card1_FE"] == "card1" and d.groups["TransactionAmt_uid_mean"] == "TransactionAmt"
    assert not d.informative_groups
