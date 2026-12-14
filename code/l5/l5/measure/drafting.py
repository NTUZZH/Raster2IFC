"""Drawn wall-band measurement on drafting sheets (outlined section polygons with 45-degree hatching).

Port of stage0_src/measure_k1.py, method M1 (perpendicular profiles) with the cavity-leaf split, with every
constant read from the `drafting` block of l5/measure/params.json and the per-station bands returned.

Drawing convention (code/renderer, tier 1): a cut wall is a closed polygon with a black outline of
outline_mm (0.50 mm, 5.9 px at 300 dpi) and thin hatching; a curtain wall is outlined with thin lines
(curtain_mm, 0.18 mm) and no hatching. The outline stroke is centred on the polygon edge, so the visible
band equals the wall thickness plus one stroke width; the measurement subtracts the stroke width, which
is read from the sheet (stroke_widths) or taken from the renderer's line weight.

Frames and units: sheet pixels (x right, y down); offsets across the wall along the left normal of a -> b.
Every profile is read through l5.measure.scan.sample_px (pixel-area sampling frame, see l5.measure.scan).

M1, per wall: stations along the middle (1 - 2 end_skip) of the segment; each profile samples the darkness
(1 - grey / 255) every step_n px over +-(1.25 t0 + ws + 4) px and is averaged over +-along px along the
wall, which smears the oblique hatch strokes into light grey while the outline strokes stay dark. Dark runs
(>= dark, or dark_thin for curtain walls) shorter than half a stroke width are hatch; runs separated by a
hatched gap (mean darkness >= hatch_gap) or a gap of at most 1.5 px are chained into one band; a white gap
separates two bands; a band touching the window edge is dropped (crossing wall or junction).
Single-band reading: the band nearest the axis (within 0.5 t0 + 2 px, at most ratio_hi t0 + ws wide);
thickness = median band - ws. Leaves: when at least multi_share of the stations with bands inside the model's
band show the same number k >= 2 of bands, each leaf gets its own thickness and fitted axis.
Fallback flags: few_stations (fewer than max(3, min_valid share) single readings), ratio (band outside
ratio_lo..ratio_hi t0), metres (thickness outside m_lo..m_hi m; m_lo_curtain for curtain walls).
One change from K1: when leaves are found, the ratio test is applied to the leaves' outer extent (plus ws)
instead of the single nearest leaf, and the metres test to each leaf; K1 applied both to the nearest leaf
first and so fell back on a cavity wall whose model band spans both leaves (leaf band below 0.5 t0).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .scan import fit_line, frame, runs, sample_px

# Ablation switch of the measurement (evaluation only), read once at import from the environment variable
# L5_ABLATION, a comma list of: 'sigma0' (no stroke compensation: thickness = band width), 'mean' (mean instead of
# median over the stations), 'nogate' (no validity gate: any station with a band suffices, and the plausibility window
# in band widths and in metres is not applied). Unset (the default): the method as published.
import os as _os
ABL = frozenset(x for x in _os.environ.get("L5_ABLATION", "").split(",") if x)
_AGG = np.mean if "mean" in ABL else np.median


def _ws_sub(ws: float) -> float:
    """The stroke width subtracted from a band (0 under the ablation 'sigma0')."""
    return 0.0 if "sigma0" in ABL else ws


def darkness(gray: np.ndarray) -> np.ndarray:
    """Float32 H x W, 0 white .. 1 black."""
    return 1.0 - gray.astype(np.float32) / 255.0


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return sample_px(img, pts[..., 0], pts[..., 1])


def _stations(L: float, p: dict, skip=None) -> np.ndarray:
    """Stations along the middle (1 - 2 end_skip) of a segment of length L px, without those inside the
    intervals `skip` [(s0, s1), ...] (px along the segment; openings on the wall line)."""
    s0, s1 = p["end_skip"] * L, (1 - p["end_skip"]) * L
    k = max(5, min(200, int((s1 - s0) / 2.0)))
    st = np.linspace(s0, s1, k)
    for a0, a1 in skip or ():
        st = st[(st < a0 - 1.0) | (st > a1 + 1.0)]
    return st


def opening_spans(a, b, t0: float, openings: list[tuple]) -> list[tuple[float, float]]:
    """Intervals (px along a -> b) covered by the openings [(a, b), ...] (sheet px) whose two end points lie
    within t0 / 2 + 2 px of the wall line and project onto the segment."""
    a_, _, L, u, n = frame(a, b)
    if u is None:
        return []
    out = []
    for oa, ob in openings:
        pa, pb = np.asarray(oa, float) - a_, np.asarray(ob, float) - a_
        if max(abs(pa @ n), abs(pb @ n)) > t0 / 2 + 2.0:
            continue
        s0, s1 = sorted((float(pa @ u), float(pb @ u)))
        if s1 > 0 and s0 < L:
            out.append((s0, s1))
    return out


def bands(dk: np.ndarray, a, b, t0: float, ws: float, p: dict, curtain: bool = False,
          skip=None) -> tuple[np.ndarray, list, list]:
    """(stations, per-station band list [(lo, hi), ...], outer stroke widths of multi-stroke bands); stations
    inside the `skip` intervals are left out."""
    a, b, L, u, n = frame(a, b)
    st = _stations(L, p, skip)
    if st.size == 0:
        return st, [], []
    step = p["step_n"]
    W = 1.25 * t0 + ws + 4
    offs = np.arange(-W, W + 1e-6, step)
    along = p["along"]
    alo = np.arange(-along, along + 1e-6, 1.0)
    P = (a[None, None, None, :] + (st[:, None, None, None] + alo[None, :, None, None]) * u
         + offs[None, None, :, None] * n)
    prof = _sample(dk, P.reshape(-1, len(offs), 2)).reshape(len(st), len(alo), len(offs)).mean(1)
    thr = p["dark_thin"] if curtain else p["dark"]
    filled = bool(p.get("filled"))        # wall convention 'filled' (l5.measure.wallconv): solid bands, ws = 0
    min_run = 0 if curtain else (p["filled_min_run_px"] / step if filled else 0.5 * ws / step)
    max_white = max(2.0, t0) if curtain else 1.5
    trim = int(1.5 / step)
    out_all, outer = [], []
    for pr in prof:
        rr = [(s, e) for s, e in runs(pr >= thr) if e - s >= min_run]
        bl = []
        for s, e in rr:
            if bl:
                gs, ge = bl[-1][1], s
                inner = pr[gs + trim:ge - trim]
                hatched = inner.size == 0 or float(inner.mean()) >= p["hatch_gap"]
                if (ge - gs) * step <= max_white or (not curtain and not filled and hatched):
                    bl[-1][1] = e
                    bl[-1][2].append((s, e))
                    continue
            bl.append([s, e, [(s, e)]])
        out = []
        for s, e, parts in bl:
            if s == 0 or e == len(offs):
                continue
            out.append((float(offs[s] - step / 2), float(offs[e - 1] + step / 2)))
            if len(parts) >= 2:
                outer += [(parts[0][1] - parts[0][0]) * step, (parts[-1][1] - parts[-1][0]) * step]
        out_all.append(out)
    return st, out_all, outer


def strokes(dk: np.ndarray, a, b, reach: float, ws: float, p: dict) -> tuple[np.ndarray, list[list[float]]]:
    """Outline strokes across the wall: (stations, per station the centres (px, left normal positive) of the
    dark runs (>= dark) at least half a stroke width wide within +-reach px). Thin hatch strokes are excluded
    by the width rule; the profile is averaged over +-along px as in M1."""
    a, b, L, u, n = frame(a, b)
    st = _stations(L, p)
    step = p["step_n"]
    offs = np.arange(-reach, reach + 1e-6, step)
    alo = np.arange(-p["along"], p["along"] + 1e-6, 1.0)
    P = (a[None, None, None, :] + (st[:, None, None, None] + alo[None, :, None, None]) * u
         + offs[None, None, :, None] * n)
    prof = _sample(dk, P.reshape(-1, len(offs), 2)).reshape(len(st), len(alo), len(offs)).mean(1)
    min_run = 0.5 * ws / step
    out = []
    for pr in prof:
        out.append([float(0.5 * (offs[s0] + offs[e0 - 1])) for s0, e0 in runs(pr >= p["dark"]) if e0 - s0 >= min_run])
    return st, out


def measure(dk: np.ndarray, a, b, t0: float, ppm: float | None, ws: float, p: dict, curtain: bool = False,
            skip=None) -> dict:
    """M1 record of one wall. Keys: flag, measured, t (thickness = band - ws, or t0 on a fallback), band_px,
    n_stations, n_valid, agree_share (share of the stations whose single band is within agree_px of the
    median band), a_fit/b_fit (fitted axis), shift_px, leaves (list of {a, b, t} or None), t_extent (outer
    extent of all leaves minus ws), stations (s, lo, hi) of the single-band reading. Stations inside the
    `skip` intervals (openings on the wall line, px along a -> b) are not used."""
    a_, b_, L, u, n = frame(a, b)
    rec = {"t0": t0, "t": t0, "measured": False, "band_px": None, "t_raw": None, "n_stations": 0, "n_valid": 0,
           "a_fit": [float(v) for v in a], "b_fit": [float(v) for v in b], "shift_px": 0.0, "leaves": None,
           "stations": [], "ws": ws, "agree_share": 0.0}
    if L < 1e-6 or not t0 or t0 <= 0:
        rec["flag"] = "fallback_degenerate"
        return rec
    st, bands_all, _ = bands(dk, a, b, t0, ws, p, curtain, skip)
    rec["n_stations"] = len(st)
    if len(st) == 0:
        rec["flag"] = "fallback_few_stations"
        return rec
    m_lo = p["m_lo_curtain"] if curtain else p["m_lo"]
    half = 0.5 * t0 + 0.5 * ws + 2
    single = []
    counts, keep = [], []
    for s, bl in zip(st, bands_all):
        inside = [(lo, hi) for lo, hi in bl
                  if hi - lo <= p["ratio_hi"] * t0 + ws and (min(hi, half) - max(lo, -half)) >= 0.5 * (hi - lo)]
        if bl:
            near = min(bl, key=lambda x: 0.0 if x[0] <= 0 <= x[1] else min(abs(x[0]), abs(x[1])))
            dist = 0.0 if near[0] <= 0 <= near[1] else min(abs(near[0]), abs(near[1]))
            if dist <= 0.5 * t0 + 2 and near[1] - near[0] <= p["ratio_hi"] * t0 + ws:
                single.append((float(s), near[0], near[1]))
        if inside:
            counts.append(len(inside))
            keep.append((s, sorted(inside)))
    rec["stations"] = single
    rec["n_valid"] = len(single)
    if len(single) < (1 if "nogate" in ABL else max(3, p["min_valid"] * len(st))):
        rec["flag"] = "fallback_few_stations"
        return rec
    band = float(_AGG([hi - lo for _, lo, hi in single]))
    t = band - _ws_sub(ws)
    rec["band_px"], rec["t_raw"] = band, t
    rec["agree_share"] = float(sum(abs(hi - lo - band) <= p["agree_px"] for _, lo, hi in single) / len(st))
    leaves, t_extent = _leaves(a_, u, n, L, st, counts, keep, t0, ws, ppm, m_lo, p)
    check_band = (t_extent + _ws_sub(ws)) if leaves else band
    if "nogate" not in ABL and not (p["ratio_lo"] * t0 <= check_band <= p["ratio_hi"] * t0):
        rec["flag"] = "fallback_ratio"
        return rec
    if t <= 0:
        rec["flag"] = "fallback_nonpositive"
        return rec
    if "nogate" not in ABL and ppm and not leaves and not (m_lo <= t / ppm <= p["m_hi"]):
        rec["flag"] = "fallback_metres"
        return rec
    rec.update(flag="measured", t=t, measured=True)
    fit = fit_line([s for s, _, _ in single], [0.5 * (lo + hi) for _, lo, hi in single], 0.5 * t0 + ws,
                   p["max_turn_deg"]) if len(single) >= 3 else None
    if fit is not None:
        c0, c1 = fit
        rec["a_fit"] = (a_ + n * c0).tolist()
        rec["b_fit"] = (a_ + u * L + n * (c0 + c1 * L)).tolist()
        rec["shift_px"] = c0 + c1 * L / 2
    if leaves:
        rec.update(leaves=leaves, t_extent=t_extent, flag=f"measured_leaves{len(leaves)}")
    return rec


def _leaves(a_, u, n, L, st, counts, keep, t0, ws, ppm, m_lo, p):
    """Cavity leaves: when the most common number k >= 2 of bands inside the model's band holds at enough
    stations, one {a, b, t} per leaf (thickness = median leaf band - ws, axis = fitted leaf centre) and the
    outer extent of all leaves minus ws; else (None, None)."""
    if not counts:
        return None, None
    k = int(np.bincount(counts).argmax())
    sel = [(s, bl) for s, bl in keep if len(bl) == k]
    if k < 2 or len(sel) < max(3, p["multi_share"] * len(keep), p["min_valid"] * len(st)):
        return None, None
    leaves = []
    ss = np.array([s for s, _ in sel])
    for j in range(k):
        tj = np.array([bl[j][1] - bl[j][0] - _ws_sub(ws) for _, bl in sel])
        oj = np.array([0.5 * (bl[j][0] + bl[j][1]) for _, bl in sel])
        tl = float(_AGG(tj))
        if tl <= 0 or ("nogate" not in ABL and ppm and not (m_lo <= tl / ppm <= p["m_hi"])):
            return None, None
        f = fit_line(ss, oj, 0.5 * t0 + ws, p["max_turn_deg"]) or (float(np.median(oj)), 0.0)
        leaves.append({"a": (a_ + n * f[0]).tolist(), "b": (a_ + u * L + n * (f[0] + f[1] * L)).tolist(), "t": tl})
    return leaves, float(_AGG([bl[-1][1] - bl[0][0] for _, bl in sel])) - _ws_sub(ws)


def stroke_widths(dk: np.ndarray, walls: list[tuple], curtains: list[tuple], p: dict, dpi: float | None) -> dict:
    """Outline and curtain-line stroke widths in px: the median width of the outer strokes of multi-stroke
    bands met by M1 on these walls (each (a, b, t0), sheet px); with fewer than min_strokes such strokes
    the renderer's line weight at the sheet dpi (default_dpi when unknown) is used."""
    d = float(dpi or p["default_dpi"])
    wide, thin = [], []
    for a, b, t0 in walls:
        if math.hypot(b[0] - a[0], b[1] - a[1]) >= 10 and t0 > 0:
            wide += bands(dk, a, b, t0, 6.0, p)[2]
    for a, b, t0 in curtains:
        if math.hypot(b[0] - a[0], b[1] - a[1]) >= 10 and t0 > 0:
            thin += bands(dk, a, b, t0, 2.0, p, curtain=True)[2]
    n_min = p["min_strokes"]
    ws = float(np.median(wide)) if len(wide) >= n_min else p["outline_mm"] * d / 25.4
    wc = float(np.median(thin)) if len(thin) >= n_min else p["curtain_mm"] * d / 25.4
    return {"ws": ws, "n_ws": len(wide), "wc": wc, "n_wc": len(thin),
            "ws_source": "sheet" if len(wide) >= n_min else "renderer",
            "wc_source": "sheet" if len(thin) >= n_min else "renderer"}


def hatch_period(dk: np.ndarray, walls: list[tuple], ws: float) -> tuple[float, int]:
    """Hatch period along the wall (px) and the number of gaps it rests on: the mode of the spacing between
    consecutive thin dark crossings on the band centre lines (16 px and 0 when none is found)."""
    gaps = []
    for a, b, t0 in walls:
        a_, _, L, u, _ = frame(a, b)
        if L < 60 or t0 < ws + 4:
            continue
        s = np.arange(0.1 * L, 0.9 * L, 0.5)
        line = _sample(dk, (a_[None, :] + s[:, None] * u)[None])[0] >= 0.3
        r = runs(line)
        starts = [x for x, e in r if (e - x) * 0.5 <= 3]
        if len(starts) > 2:
            dd = np.diff(starts) * 0.5
            gaps += np.round(dd[(dd >= 5) & (dd <= 30)]).astype(int).tolist()
    if not gaps:
        return 16.0, 0
    return float(np.bincount(gaps).argmax()), len(gaps)
