"""Cluster bootstrap for scores pooled over sheets.

The rendered sheets are not independent units: one storey of one building is drawn at two tiers, three scales and
three noise levels, so up to 18 sheets share the same geometry, and one building contributes up to three storeys.
A bootstrap that resamples sheets treats these variants as independent and understates the uncertainty.  Here the
resampling unit is a cluster of sheets: the building (default for rendered sheets), the storey, or the single
sheet or plan (level ``none``, the old sheet-level interval; also every scanned plan, which has no building).

The cluster of a rendered sheet comes from its plan id ``<building>_s<storey>_<tier>_<scale>_<noise>`` or, when
the id does not follow that pattern, from its sheet path ``.../rendered/<building>/storey_<k>/<tier>/<scale>/<noise>/``.
A plan id that matches neither pattern (a scanned plan) is its own cluster at every level.

One resample draws as many clusters as there are, with replacement, and pools every row of each drawn cluster, so a
pooled ratio (sum of intersections / sum of unions, or the mean of paired differences = sum of differences / count)
is recomputed from the summed rows of the drawn clusters.  When every cluster holds one row, the draw is exactly the
row-level draw of the earlier code (``rng.integers(0, n, (n_boot, n))`` on the rows in their order), so the sheet-level
interval is reproduced bit for bit.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

LEVELS = ("auto", "none", "plan", "storey", "building")
SHEET_ID = re.compile(r"^(?P<building>.+)_s(?P<storey>\d+)_(?P<tier>tier\d)_(?P<scale>\d+)_"
                      r"(?P<noise>clean|printscan|photocopy)$")
SHEET_PATH = re.compile(r"/rendered/(?P<building>[^/]+)/storey_(?P<storey>\d+)/(?P<tier>tier\d)/(?P<scale>\d+)/"
                        r"(?P<noise>clean|printscan|photocopy)(/|$)")


def sheet_parts(plan_id: str, path: str | None = None) -> dict | None:
    """Building, storey, tier, scale and noise of a rendered sheet (from its id, else its path); None otherwise."""
    m = SHEET_ID.match(str(plan_id))
    if m is None and path:
        m = SHEET_PATH.search(str(path).replace("\\", "/"))
    return m.groupdict() if m else None


def resolve_level(level: str, plan_ids: Iterable[str], paths: Sequence[str | None] | None = None) -> str:
    """'auto' -> 'building' when any unit is a rendered sheet, else 'plan'; 'none' -> 'plan'."""
    if level not in LEVELS:
        raise ValueError(f"cluster level {level!r} not in {LEVELS}")
    if level == "none":
        return "plan"
    if level != "auto":
        return level
    ids = list(plan_ids)
    paths = list(paths) if paths is not None else [None] * len(ids)
    return "building" if any(sheet_parts(p, q) for p, q in zip(ids, paths)) else "plan"


def cluster_keys(plan_ids: Sequence[str], level: str = "auto", paths: Sequence[str | None] | None = None) -> list[str]:
    """One cluster key per unit: the building, 'building/s<storey>', or the unit's own id."""
    ids = [str(p) for p in plan_ids]
    paths = list(paths) if paths is not None else [None] * len(ids)
    lev = resolve_level(level, ids, paths)
    out = []
    for p, q in zip(ids, paths):
        s = sheet_parts(p, q) if lev != "plan" else None
        if s is None:
            out.append(p)
        elif lev == "building":
            out.append(s["building"])
        else:
            out.append(f"{s['building']}/s{s['storey']}")
    return out


def n_clusters(keys: Sequence[str]) -> int:
    return len(set(keys))


def boot_sums(arrays: Sequence[np.ndarray], keys: Sequence[str] | None, n_boot: int, seed: int) -> list[np.ndarray]:
    """Bootstrap column sums of each array (rows = units, all arrays the same rows) under one shared draw.

    keys None, or every key unique: rows are drawn with replacement (the row-level bootstrap).  Otherwise clusters
    are drawn with replacement, as many as there are, and each draw adds the rows of the drawn cluster.  Returns
    one array per input of shape (n_boot, *row shape)."""
    arrays = [np.asarray(a, float) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    if keys is None or len(set(keys)) == n:
        idx = rng.integers(0, n, size=(n_boot, n))
        return [a[idx].sum(1) for a in arrays]
    order: dict[str, int] = {}
    for k in keys:
        order.setdefault(k, len(order))
    lab = np.array([order[k] for k in keys])
    k_n = len(order)
    sums = []
    for a in arrays:
        c = np.zeros((k_n,) + a.shape[1:])
        np.add.at(c, lab, a)
        sums.append(c)
    idx = rng.integers(0, k_n, size=(n_boot, k_n))
    return [c[idx].sum(1) for c in sums]


def boot_mean(values: Sequence[float], keys: Sequence[str] | None, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap distribution of the mean of `values` (resampled rows or clusters, as boot_sums)."""
    d = np.asarray(values, float)
    if keys is None or len(set(keys)) == len(d):
        rng = np.random.default_rng(seed)
        return d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    s, c = boot_sums([d, np.ones_like(d)], keys, n_boot, seed)
    return s / c


def percentile_ci(dist: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))


def resampling_words(level: str) -> str:
    """Plain words for the resampling unit, for table notes."""
    return {"building": "resampling buildings", "storey": "resampling storeys",
            "plan": "resampling plans"}.get(level, "resampling plans")
