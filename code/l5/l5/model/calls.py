"""A model call that must return one JSON object: retry rule, resume and the raw reply file.

Ported from stage0_src/run_raster.py (`call_json`). Contract:
- parse the first JSON object of the reply with the parser passed in (l5.trace.parse.parse_json carries
  the one documented bracket repair);
- on a parse failure or a reply that is not 'completed', retry once with the prompt plus
  "\n\nReturn only the JSON object."; when the first reply was 'incomplete', the retry gets twice the
  output budget;
- resume: when the raw file exists, no call is made; a stored file without a parsed object is re-parsed
  from its stored completed replies with the current parser (`reparsed: true`).
Raw file keys (Stage 0 format): stage, plan, model, parsed, failure, calls, cost_usd, seconds.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PIL import Image

from .adapters import COMPLETED, INCOMPLETE, Adapter

RETRY_SUFFIX = "\n\nReturn only the JSON object."


def _reparse(out: dict, parse: Callable[[str], dict], path: Path) -> dict:
    for rec in out.get("calls", []):
        try:
            if rec.get("status") == COMPLETED:
                out.update(parsed=parse(rec["text"]), failure=None, reparsed=True)
                path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
                break
        except Exception:
            continue
    return out


def load_stored(out_path: str | Path, parse: Callable[[str], dict]) -> dict | None:
    """The stored raw reply file (re-parsed when it has no parsed object), or None when absent."""
    p = Path(out_path)
    if not p.exists():
        return None
    out = json.loads(p.read_text())
    return _reparse(out, parse, p) if out.get("parsed") is None else out


def call_json(adapter: Adapter, prompt: str, images: list[Image.Image], effort: str, max_out: int, meta: dict,
              out_path: str | Path, parse: Callable[[str], dict]) -> dict:
    """Call (or resume) and return the raw-file dict; `parsed` is the JSON object or None, `failure` the
    last error text. meta must carry 'stage' and 'plan' (and 'run')."""
    stored = load_stored(out_path, parse)
    if stored is not None:
        return stored
    recs: list[dict] = []
    p, mo = prompt, max_out
    parsed, fail = None, None
    for attempt in (1, 2):
        reply = adapter.call(p, images, effort, mo, dict(meta, attempt=attempt))
        recs.append(reply.record)
        try:
            if reply.status != COMPLETED:
                raise ValueError(f"status {reply.status} {reply.incomplete_reason} {reply.error}")
            parsed = parse(reply.text)
            fail = None
            break
        except Exception as e:
            fail = f"{type(e).__name__}: {e}"[:300]
            p = prompt + RETRY_SUFFIX
            if reply.status == INCOMPLETE:
                mo = max_out * 2
    out = {"stage": meta["stage"], "plan": meta["plan"], "model": adapter.model, "parsed": parsed,
           "failure": fail, "calls": recs, "cost_usd": sum(r["cost_usd"] for r in recs),
           "seconds": sum(r["seconds"] for r in recs)}
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out
