"""Parameter files of the form {"block": {"name": {"value": v, "note": "..."}}}: loading and hashing.

`load_params(path, overrides)` returns {"block": {"name": v}} plus "_sha1" (SHA-1 of the file bytes; with
overrides, the file SHA-1 joined to the SHA-1 of the canonical override JSON) and "_path".
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


def _flatten(raw: dict) -> dict:
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "value" in v and set(v) <= {"value", "note"}:
            out[k] = v["value"]
        elif isinstance(v, dict):
            out[k] = _flatten(v)
        else:
            out[k] = v
    return out


def load_params(path: str | Path, overrides: dict | None = None) -> dict:
    """Values of a parameter file, overrides applied as {"block": {"name": value}}."""
    p = Path(path)
    data = p.read_bytes()
    vals = _flatten(json.loads(data))
    sha = hashlib.sha1(data).hexdigest()
    if overrides:
        vals = copy.deepcopy(vals)
        for blk, kv in overrides.items():
            if isinstance(kv, dict) and isinstance(vals.get(blk), dict):
                vals[blk].update(kv)
            else:
                vals[blk] = kv
        sha = sha + ":" + hashlib.sha1(json.dumps(overrides, sort_keys=True).encode()).hexdigest()
    vals["_sha1"] = sha
    vals["_path"] = str(p)
    return vals


def file_sha1(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()
