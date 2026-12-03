"""Freeze the engine: hash every engine source file into MANIFEST.json.

`freeze` is a human action. `check` runs before every evaluation; if the
engine differs from the manifest, results are recorded as inadmissible.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
MANIFEST = ENGINE_DIR.parent / "MANIFEST.json"


def _files() -> list[Path]:
    return sorted(p for p in ENGINE_DIR.glob("*.py"))


def current() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in _files()}


def protocol_hash(hashes: dict[str, str] | None = None) -> str:
    hashes = hashes or current()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]


def freeze(note: str) -> dict:
    from . import config
    data = {"protocol_version": config.PROTOCOL_VERSION, "note": note,
            "protocol_hash": protocol_hash(), "files": current()}
    MANIFEST.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return data


def check() -> list[str]:
    if not MANIFEST.exists():
        return ["MANIFEST.json missing: engine has never been frozen"]
    frozen = json.loads(MANIFEST.read_text())["files"]
    now = current()
    problems = [f"{f}: modified since freeze" for f in frozen if f in now and frozen[f] != now[f]]
    problems += [f"{f}: deleted since freeze" for f in frozen if f not in now]
    problems += [f"{f}: added since freeze" for f in now if f not in frozen]
    return problems
