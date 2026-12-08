import numpy as np
import pytest

from shapstab.engine import config as C
from shapstab.engine import rank_eval as R
from shapstab.methods.rank_intervals import rank_intervals

FEATS = ["a", "b", "c", "d"]


def test_ranks_break_ties_by_name():
    assert list(R.ranks(np.array([1.0, 3.0, 1.0, 2.0]), FEATS)) == [3, 1, 4, 2]


def test_parse_intervals_rejects_bad_input():
    good = {"rank_level": 0.9, "rank_intervals": {f: [1, 4] for f in FEATS}}
    lo, hi = R.parse_intervals(good, FEATS)
    assert list(lo) == [1] * 4 and list(hi) == [4] * 4
    for bad in (
        None,
        {**good, "rank_level": 0.5},
        {**good, "rank_intervals": {f: [1, 4] for f in FEATS[:3]}},
        {**good, "rank_intervals": {**good["rank_intervals"], "a": [3, 2]}},
        {**good, "rank_intervals": {**good["rank_intervals"], "a": [0, 2]}},
        {**good, "rank_intervals": {**good["rank_intervals"], "a": [1, 5]}},
    ):
        with pytest.raises(ValueError):
            R.parse_intervals(bad, FEATS)


def _ref(rank, lo=None, hi=None):
    rank = np.array(rank)
    return {"rank": rank, "lo": rank if lo is None else np.array(lo),
            "hi": rank if hi is None else np.array(hi), "theta": -rank.astype(float),
            "n_models": 1}


def test_replicate_coverage_counts():
    ref = _ref([1, 2, 3, 4])
    lo, hi = np.array([1, 1, 3, 3]), np.array([1, 2, 4, 4])
    cov = R.replicate_coverage(lo, hi, ref)
    assert cov["simultaneous"] == 1.0 and cov["marginal"] == 1.0
    assert cov["mean_width"] == pytest.approx((1 + 2 + 2 + 2) / 4)
    # b wrongly "sure" at rank 1? no: b's interval [1, 2] covers 2, so k=5 sets are fine
    lo2, hi2 = np.array([2, 1, 3, 3]), np.array([2, 1, 4, 4])   # a and b swapped, both sure
    cov2 = R.replicate_coverage(lo2, hi2, ref)
    assert cov2["simultaneous"] == 0.0 and cov2["marginal"] == 0.5
    # tie-aware: reference itself cannot separate a and b
    cov3 = R.replicate_coverage(lo2, hi2, _ref([1, 2, 3, 4], lo=[1, 1, 3, 3], hi=[2, 2, 4, 4]))
    assert cov3["simultaneous_tie_aware"] == 1.0


def test_separated_features_get_point_ranks():
    rng = np.random.default_rng(0)
    G = np.array([4.0, 3.0, 2.0, 1.0]) + rng.normal(0, 0.01, (10, 4))
    lo, hi = rank_intervals(G, B=300)
    assert list(lo) == [1, 2, 3, 4] and list(hi) == [1, 2, 3, 4]


def test_tied_features_share_interval_and_zero_block_spans():
    rng = np.random.default_rng(1)
    G = np.zeros((10, 5))
    G[:, 0] = 3 + rng.normal(0, 0.01, 10)
    G[:, 1] = 1 + rng.normal(0, 0.3, 10)
    G[:, 2] = 1 + rng.normal(0, 0.3, 10)      # tied with feature 1
    for corr in ("maxt", "holm"):
        lo, hi = rank_intervals(G, correction=corr, B=300)
        assert (lo[0], hi[0]) == (1, 1)
        assert (lo[1], hi[1]) == (2, 3) and (lo[2], hi[2]) == (2, 3)
        assert (lo[3], hi[3]) == (4, 5) and (lo[4], hi[4]) == (4, 5)   # exact zeros


@pytest.mark.parametrize("corr", ["maxt", "holm"])
def test_simultaneous_coverage_roughly_nominal(corr):
    """Gaussian model with near-ties and correlated substitutes; catches gross
    errors, not a precise calibration study."""
    rng = np.random.default_rng(2)
    theta = np.array([5.0, 4.0, 3.9, 3.0, 2.0, 1.95, 1.0, 0.5, 0.4, 0.1])
    p, m, sims = len(theta), 10, 150
    true_rank = np.argsort(np.argsort(-theta)) + 1
    cov = []
    for s in range(sims):
        z = rng.normal(0, 0.3, (m, p))
        z[:, 2] -= 0.7 * z[:, 1]              # substitutes: negatively correlated
        G = theta + z
        lo, hi = rank_intervals(G, level=0.9, correction=corr, B=300, seed=s)
        cov.append(((lo <= true_rank) & (true_rank <= hi)).all())
    assert np.mean(cov) >= 0.8


def test_level_constant_matches_method_default():
    from shapstab.methods.rank_intervals import RankIntervals
    assert RankIntervals().level >= C.RANK_LEVEL
