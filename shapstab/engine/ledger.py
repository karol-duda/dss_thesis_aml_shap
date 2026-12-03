"""Append-only, hash-chained results ledger.

Every evaluation (successful or not, admissible or not) is appended. Each
entry stores the hash of the previous one, so deleting or editing a past
result breaks the chain and `verify` reports it. The ledger is the research
memory: it also counts how many methods were tried on the dev split, which
the final report must disclose.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def append(path: Path, record: dict) -> dict:
    entries = read(path)
    entry = {
        "index": len(entries),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **record,
        "prev_hash": entries[-1]["entry_hash"] if entries else GENESIS,
    }
    entry["entry_hash"] = _digest(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def verify(path: Path) -> list[str]:
    problems, prev = [], GENESIS
    for i, e in enumerate(read(path)):
        if e.get("index") != i:
            problems.append(f"entry {i}: index {e.get('index')} out of sequence")
        if e.get("prev_hash") != prev:
            problems.append(f"entry {i}: prev_hash does not match entry {i - 1}")
        if _digest(e) != e.get("entry_hash"):
            problems.append(f"entry {i}: content was modified")
        prev = e.get("entry_hash")
    return problems
