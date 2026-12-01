"""The cost ledger: one JSONL line per model call, and the hard spending cap."""
from __future__ import annotations

import json
import threading
from pathlib import Path

LEDGER_FIELDS = ("time", "run", "plan", "plan_id", "stage", "attempt", "model", "effort", "max_output_tokens",
                 "prompt_sha1", "image_sizes", "seconds", "usage", "cost_usd", "status", "incomplete_reason",
                 "error")


class CapReached(Exception):
    """Raised before a call when the ledger total has reached the cap."""


class Ledger:
    """Append-only JSONL cost record with a hard cap in USD.

    The total is read from the file once at construction (so a resumed run counts its earlier spend) and
    kept in memory afterwards; `check()` raises CapReached when total >= cap_usd. Thread-safe.
    """

    def __init__(self, path: str | Path, cap_usd: float = float("inf")):
        self.path = Path(path)
        self.cap_usd = float(cap_usd)
        self._lock = threading.Lock()
        self._total = self._read_total()

    def _read_total(self) -> float:
        if not self.path.exists():
            return 0.0
        tot = 0.0
        for line in self.path.read_text().splitlines():
            try:
                tot += float(json.loads(line)["cost_usd"])
            except (ValueError, KeyError, TypeError):
                continue
        return tot

    @property
    def total(self) -> float:
        with self._lock:
            return self._total

    def check(self) -> None:
        with self._lock:
            if self._total >= self.cap_usd:
                raise CapReached(f"ledger {self._total:.4f} >= cap {self.cap_usd}")

    def write(self, record: dict) -> None:
        line = {k: record.get(k) for k in LEDGER_FIELDS}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            self._total += float(record.get("cost_usd") or 0.0)
