"""Orchestrates one evaluation: data -> baseline + candidate -> guards ->
comparison -> ledger. Called by the CLI (python -m shapstab)."""

from __future__ import annotations

import json
from pathlib import Path

from . import config as C
from . import evaluate as E
from . import ledger, manifest
from . import rank_eval as R
from .baselines import BASELINES
from .data import load_confirm, load_dev, read_confirm_secret

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
LEDGER = RESULTS / "ledger.jsonl"


def registry() -> dict:
    from shapstab.methods import REGISTRY
    clash = set(REGISTRY) & set(BASELINES)
    if clash:
        raise ValueError(f"candidate methods may not shadow baselines: {clash}")
    return {**BASELINES, **REGISTRY}


def _public(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


def load_data(dataset: str, split: str, n_samples: int):
    """Return (data, seed_base). Confirmation always needs the human-held secret."""
    if split not in ("dev", "confirm"):
        raise ValueError(split)
    if split == "confirm":
        secret = read_confirm_secret()
        seed_base = 1_000_000 + secret % 1_000_000
    else:
        seed_base = C.SEED_BASE_DEV
    if dataset == "synthetic":
        data = load_dev(n=n_samples) if split == "dev" else load_confirm(secret, n=n_samples)
    elif dataset == "ieee_cis":
        from . import ieee_cis
        data = ieee_cis.load(split)
    elif dataset == "amlworld":
        from . import amlworld
        data = amlworld.load(split)
    else:
        raise ValueError(f"unknown dataset {dataset!r}; known: {C.DATASETS}")
    return data, seed_base


def run(method_name: str, params: dict, split: str = "dev", n_rep: int = C.N_REPLICATES,
        n_samples: int = C.N_SAMPLES, ledger_path: Path = LEDGER, log=print,
        dataset: str = "synthetic") -> dict:
    problems = manifest.check()
    data, seed_base = load_data(dataset, split, n_samples)

    methods = registry()
    cand = methods[method_name](**params)
    base = methods[C.BASELINE_METHOD]()
    is_baseline = cand.spec() == base.spec()

    log(f"[{split}] baseline {base.spec()} x {n_rep} replicates ...")
    base_res = E.run_replicates(base, data, n_rep, seed_base)
    base_sum = E.summarise(base_res, data.groups, seed_offset=0)
    if is_baseline:
        cand_res, cand_sum = base_res, base_sum
    else:
        log(f"[{split}] candidate {cand.spec()} x {n_rep} replicates ...")
        # candidate seeds start after the baseline's so the two never share models
        cand_res = E.run_replicates(cand, data, n_rep, seed_base + 100_000,
                                    log=log if cand.models_per_replicate > 1 else None)
        cand_sum = E.summarise(cand_res, data.groups, seed_offset=1)

    g = E.guards(cand_sum, base_sum)
    rank = None
    if any((r["info"] or {}).get("rank_intervals") is not None for r in cand_res["replicates"]):
        log(f"[{split}] rank reference: {C.RANK_REF_MODELS} models on reserved seeds ...")
        ref = R.reference(data, seed_base + C.RANK_REF_SEED_OFFSET, log=log)
        rank = R.evaluate(cand_res["replicates"], ref, data.features)
        g.pop("all_passed")
        g["rank_coverage"] = rank["guard"]
        g["all_passed"] = all(g.values())
    cmp = None if is_baseline else E.compare(cand_sum, base_sum)
    prior_dev_trials = sum(1 for e in ledger.read(ledger_path)
                           if e.get("split") == "dev" and e.get("dataset", "synthetic") == dataset)
    full_size = dataset != "synthetic" or n_samples == C.N_SAMPLES
    admissible = g["all_passed"] and not problems and n_rep == C.N_REPLICATES and full_size

    record = {
        "split": split,
        "dataset": dataset,
        "data": {"name": data.name, "hash": data.data_hash, **data.meta},
        "protocol_version": C.PROTOCOL_VERSION,
        "protocol_hash": manifest.protocol_hash(),
        "engine_frozen": not problems,
        "engine_problems": problems,
        "method": cand.spec(),
        "baseline": base.spec(),
        "n_replicates": n_rep,
        "candidate": _public(cand_sum),
        "baseline_summary": _public(base_sum),
        "guards": g,
        "comparison": cmp,
        "rank_evaluation": None if rank is None else
            {k: v for k, v in rank.items() if k != "per_replicate"},
        "admissible": admissible,
        "dev_trial_number": prior_dev_trials + (1 if split == "dev" else 0),
    }
    entry = ledger.append(ledger_path, record)

    detail = {**record, "ledger_index": entry["index"],
              "candidate_importances": E.importance_table(cand_res).round(6).to_dict(),
              "candidate_replicates": [
                  {k: v for k, v in r.items() if k != "importance"} for r in cand_res["replicates"]],
              "rank_per_replicate": None if rank is None else rank["per_replicate"]}
    run_file = ledger_path.parent / "runs" / f"{entry['index']:04d}_{dataset}_{split}_{cand.name}.json"
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(detail, indent=1, default=float) + "\n")
    return {**record, "ledger_index": entry["index"], "run_file": str(run_file)}


def format_report(res: dict) -> str:
    lines = [
        f"Ledger #{res['ledger_index']}  dataset={res['dataset']}  split={res['split']}  method={res['method']}",
        f"Protocol {res['protocol_version']} ({res['protocol_hash']})  engine frozen: {res['engine_frozen']}",
    ]
    if res["engine_problems"]:
        lines += ["  ! " + p for p in res["engine_problems"]]
    lines.append("")
    lines.append(f"{'metric':<20}{'candidate':>12}{'95% CI':>20}{'baseline':>12}{'delta [95% CI]':>28}")
    for nm, s in res["candidate"]["stability"].items():
        b = res["baseline_summary"]["stability"][nm]["mean"]
        ci = f"[{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
        if res["comparison"]:
            c = res["comparison"][nm]
            d = f"{c['delta']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
        else:
            d = "-"
        lines.append(f"{nm:<20}{s['mean']:>12.3f}{ci:>20}{b:>12.3f}{d:>28}")
    lines.append("")
    o, bo = res["candidate"]["other"], res["baseline_summary"]["other"]
    for k in ("pr_auc", "roc_auc", "recall_at_fpr", "realised_fpr", "deletion_gap",
              "informative_share_top5", "entropy", "fit_seconds"):
        lines.append(f"{k:<24}{o[k]['mean']:>9.4f} ± {o[k]['std']:.4f}   baseline {bo[k]['mean']:.4f}")
    lines.append(f"{'local_acc_err_max':<24}{o['local_acc_err_max']:>9.2e}")
    lines.append("")
    if res.get("rank_evaluation"):
        rs = res["rank_evaluation"]["summary"]
        lines.append(f"Rank intervals (target: top-{C.RANK_EVAL_DEPTH} of "
                     f"{res['rank_evaluation']['reference']['n_models']} reference models, "
                     f"nominal {C.RANK_LEVEL:.2f})")
        for k, v in rs.items():
            if isinstance(v, dict):
                lines.append(f"  {k:<28}{v['mean']:>8.3f}  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
            else:
                lines.append(f"  {k:<28}{v:>8.3f}")
        lines.append("")
    lines.append("Guards: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in res["guards"].items()))
    lines.append(f"ADMISSIBLE: {res['admissible']}   (dev trial #{res['dev_trial_number']})")
    lines.append(f"Details: {res['run_file']}")
    return "\n".join(lines)
