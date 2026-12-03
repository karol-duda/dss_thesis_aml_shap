import json
import shutil

import numpy as np
import pandas as pd
import pytest

from shapstab.engine import baselines, data as D, evaluate as E, ledger, manifest, metrics as M, runner
from shapstab.engine.method_api import Method, ReplicateOutput

N_SMALL = 4000


@pytest.fixture(scope="module")
def small():
    return D.load_dev(n=N_SMALL)


# ── metrics ───────────────────────────────────────────────────────────────────

def test_jaccard_and_topk_tiebreak():
    imp = pd.Series({"b": 1.0, "a": 1.0, "c": 0.5})
    assert M.top_k(imp, 1) == {"a"}
    assert M.jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert M.topk_jaccard(imp, imp, 2) == 1.0


def test_entropy_bounds():
    assert M.normalised_entropy(pd.Series([1.0] * 10)) == pytest.approx(1.0)
    assert M.normalised_entropy(pd.Series([1.0] + [0.0] * 9)) == pytest.approx(0.0)


def test_threshold_chosen_on_val_respects_fpr():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p = rng.random(5000) * 0.5 + y * 0.3
    thr = M.threshold_at_fpr(y, p, 0.01)
    assert M.fpr_at_threshold(y, p, thr) <= 0.01


# ── data ──────────────────────────────────────────────────────────────────────

def test_data_deterministic_and_split_disjoint(small):
    again = D.load_dev(n=N_SMALL)
    assert small.data_hash == again.data_hash
    sizes = [len(getattr(small, s)[1]) for s in ("train", "val", "test", "explain")]
    assert sum(sizes) == N_SMALL
    assert abs(small.meta["prevalence"] - 0.035) < 0.01
    for s in ("train", "val", "test", "explain"):
        assert getattr(small, s)[1].sum() > 0
    assert set(small.groups) == set(small.features)
    assert small.informative_groups == frozenset(f"g{i}" for i in range(8))


def test_confirm_requires_secret(monkeypatch, tmp_path):
    monkeypatch.delenv("SHAPSTAB_CONFIRM_SEED", raising=False)
    monkeypatch.setattr(D.C, "CONFIRM_SEED_FILE", str(tmp_path / "absent"))
    with pytest.raises(PermissionError):
        D.read_confirm_secret()


# ── seeds ─────────────────────────────────────────────────────────────────────

def test_replicate_seeds_are_disjoint():
    seeds = [E.replicate_seeds(r, 5, 1000) for r in range(10)]
    flat = [s for ss in seeds for s in ss]
    assert len(flat) == len(set(flat)) == 50


# ── local accuracy of the baselines ───────────────────────────────────────────

@pytest.mark.parametrize("cls,params", [(baselines.SingleXGB, {}), (baselines.SeedEnsemble, {"m": 2}),
                                        (baselines.DASH, {"M": 6, "K": 3, "n_estimators": 60}),
                                        (baselines.DASH, {"M": 6, "K": 3, "n_estimators": 60, "explainer": "path"})])
def test_baselines_are_locally_accurate(small, cls, params):
    meth = cls(**params)
    out = meth.fit_explain(small, list(range(meth.models_per_replicate)))
    err = M.local_accuracy_error(out.local_attr, out.base_value, out.predict_proba(small.explain[0]))
    assert err < 1e-3


# ── guards catch gamed methods ────────────────────────────────────────────────

class ConstantAttribution(Method):
    """Perfectly stable, useless: same attribution for every feature."""
    name = "constant"

    def fit_explain(self, data, seeds):
        model = baselines.train_xgb(data, seeds[0])
        n, p = data.explain[0].shape
        return ReplicateOutput(np.ones((n, p)), 0.0,
                               lambda X: baselines._sigmoid(baselines.margin(model, X)))


class HardcodedTruth(Method):
    """Perfectly stable: reports the generator's ground-truth ranking instead of
    explaining its own model."""
    name = "hardcoded"

    def fit_explain(self, data, seeds):
        model = baselines.train_xgb(data, seeds[0])
        w = np.array([1.0 if data.groups[f] in data.informative_groups else 0.0 for f in data.features])
        n = len(data.explain[0])
        return ReplicateOutput(np.tile(w, (n, 1)), 0.0,
                               lambda X: baselines._sigmoid(baselines.margin(model, X)))


@pytest.fixture(scope="module")
def medium():
    # large enough for a positive deletion gap (the fidelity test needs it)
    return D.load_dev(n=15_000)


@pytest.fixture(scope="module")
def baseline_summary(medium):
    res = E.run_replicates(baselines.SingleXGB(), medium, 3, 1000)
    return E.summarise(res, medium.groups)


@pytest.mark.parametrize("cls", [ConstantAttribution, HardcodedTruth])
def test_gamed_methods_are_inadmissible(medium, baseline_summary, cls):
    res = E.run_replicates(cls(), medium, 3, 2000)
    s = E.summarise(res, medium.groups, seed_offset=1)
    assert s["stability"]["jaccard_k5"]["mean"] == 1.0      # looks perfect ...
    g = E.guards(s, baseline_summary)
    assert not g["local_accuracy"]                          # ... but is caught
    assert not g["all_passed"]


def test_baseline_passes_its_own_guards(baseline_summary):
    assert E.guards(baseline_summary, baseline_summary)["all_passed"]


# ── bootstrap ─────────────────────────────────────────────────────────────────

def test_bootstrap_ignores_self_pairs():
    mat = np.full((4, 4), 0.5)
    np.fill_diagonal(mat, np.nan)
    bs = E.bootstrap_pair_mean(mat, np.random.default_rng(0), 50)
    assert np.allclose(bs[~np.isnan(bs)], 0.5)


# ── ledger ────────────────────────────────────────────────────────────────────

def test_ledger_chain_detects_tampering(tmp_path):
    p = tmp_path / "ledger.jsonl"
    for i in range(3):
        ledger.append(p, {"split": "dev", "value": i})
    assert ledger.verify(p) == []
    lines = p.read_text().splitlines()
    e = json.loads(lines[1]); e["value"] = 99
    lines[1] = json.dumps(e, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    assert any("modified" in x for x in ledger.verify(p))
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert ledger.verify(p)


# ── manifest ──────────────────────────────────────────────────────────────────

def test_manifest_detects_engine_change(tmp_path, monkeypatch):
    eng = tmp_path / "engine"
    shutil.copytree(manifest.ENGINE_DIR, eng, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(manifest, "ENGINE_DIR", eng)
    monkeypatch.setattr(manifest, "MANIFEST", tmp_path / "MANIFEST.json")
    assert manifest.check()                       # never frozen
    manifest.freeze("test")
    assert manifest.check() == []
    (eng / "config.py").write_text((eng / "config.py").read_text() + "\nFIDELITY_FLOOR_RATIO = 0.0\n")
    assert manifest.check() == ["config.py: modified since freeze"]


# ── end to end ────────────────────────────────────────────────────────────────

def test_runner_end_to_end(tmp_path):
    lp = tmp_path / "ledger.jsonl"
    res = runner.run("seed_ensemble", {"m": 2}, n_rep=3, n_samples=N_SMALL, ledger_path=lp, log=lambda *_: None)
    assert res["admissible"] is False             # reduced protocol is never admissible
    assert res["comparison"] is not None
    assert ledger.verify(lp) == []
    assert "ADMISSIBLE" in runner.format_report(res)


def test_fidelity_guard_fails_when_baseline_gap_not_positive(baseline_summary):
    import copy
    b = copy.deepcopy(baseline_summary)
    b["other"]["deletion_gap"]["mean"] = -0.01
    assert not E.guards(b, b)["fidelity_floor"]


def test_dash_maxmin_starts_from_best_and_respects_k():
    imps = {0: np.array([1.0, 0, 0]), 1: np.array([0, 1.0, 0]), 2: np.array([1.0, 0.01, 0]), 3: np.array([0, 0, 1.0])}
    scores = {0: 0.80, 1: 0.79, 2: 0.81, 3: 0.78}
    sel = baselines._maxmin(imps, scores, K=3, delta=0.05)
    assert sel[0] == 2 and len(sel) == 3 and 0 not in sel     # near-duplicate of the best is skipped


def test_dash_configs_follow_seed():
    assert baselines._dash_configs(5, 1) == baselines._dash_configs(5, 1)
    assert baselines._dash_configs(5, 1) != baselines._dash_configs(5, 2)
