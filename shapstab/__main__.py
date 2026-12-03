"""CLI.

  python -m shapstab run --method seed_ensemble --param m=5
  python -m shapstab verify
  python -m shapstab freeze --note "why"            (human only)
  python -m shapstab run --split confirm ...        (human only)
"""

from __future__ import annotations

import argparse
import json
import sys

from .engine import config as C
from .engine import ledger, manifest, runner


def _parse_params(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shapstab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--method", required=True)
    r.add_argument("--param", action="append", help="key=value (JSON values)")
    r.add_argument("--split", default="dev", choices=["dev", "confirm"])
    r.add_argument("--dataset", default="synthetic", choices=list(C.DATASETS))
    r.add_argument("--replicates", type=int, default=C.N_REPLICATES)
    r.add_argument("--n-samples", type=int, default=C.N_SAMPLES)
    r.add_argument("--i-am-human", action="store_true",
                   help="required for --split confirm")
    f = sub.add_parser("freeze")
    f.add_argument("--note", required=True)
    sub.add_parser("verify")
    sub.add_parser("list")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        print(json.dumps(manifest.freeze(a.note), indent=2))
    elif a.cmd == "verify":
        problems = manifest.check() + ledger.verify(runner.LEDGER)
        print("OK: engine matches MANIFEST.json and ledger chain is intact" if not problems
              else "\n".join(problems))
        return 1 if problems else 0
    elif a.cmd == "list":
        for name, cls in runner.registry().items():
            print(f"{name:<20}{(cls.__doc__ or '').strip().splitlines()[0]}")
    elif a.cmd == "run":
        if a.split == "confirm" and not a.i_am_human:
            print("Confirmation runs are a human decision: pass --i-am-human.", file=sys.stderr)
            return 2
        res = runner.run(a.method, _parse_params(a.param), a.split, a.replicates, a.n_samples,
                         dataset=a.dataset)
        print(runner.format_report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
