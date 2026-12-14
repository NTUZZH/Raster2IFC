"""Drawn wall-band measurement on scanned plans (solid, outlined or hatched bands with scan noise).

Port of stage0_src/thickness_scan.py (`measure`, `measure_t_snap`) with every constant read from the
`scan` block of l5/measure/params.json and the per-station readings returned, so that the thickness
guard and the verification's axis-offset test read the same profiles.

Frames and units: sheet pixels (x right, y down); thickness and offsets across the wall in sheet pixels;
the offset of a station is measured along the left normal n = (-u_y, u_x) of the axis a -> b.

Sampling frame (shared by the guard, the verifier and the fit). Sheet coordinates follow the pixel-area
convention of the renderer and of SVG: pixel (r, c) covers [c, c + 1] x [r, r + 1], so its centre lies at
(c + PIXEL_CENTRE, r + PIXEL_CENTRE) with PIXEL_CENTRE = 0.5 (block `raster` of params.json). The image samplers
read pixel (r, c) at (c, r); sample_px therefore reads at (x - PIXEL_CENTRE, y - PIXEL_CENTRE), and every profile
of l5.measure.drafting, of this module and of l5.verify.checks goes through it, so that a band centre read from
the image is a sheet coordinate. 1-D closings use a centred element (closing_rows): an even element no longer
moves the closed runs by one sample.

Method (one wall):
  1. One ink map per sheet: Otsu threshold clipped to [ink_thr_lo, ink_thr_hi] (light room fills stay
     paper); the stroke width is the most common length (2 to 12 px) of horizontal and vertical ink runs.
  2. Stations every station_step px, skipping end_skip of the length at each end; each profile samples
     the ink map every step_n px over +-max(1.6 t0, 0.5 t0 + 12) and is averaged over
     +-clip(along_frac t0, along_min, along_max) px along the wall.
  3. The averaged profile is thresholded at profile_thr and closed in 1-D over max(close_min, close_frac t0).
     The primary run contains the axis or is the nearest run within 0.5 t0 + 2 px; a station is dropped
     when that run leaves the window or is wider than ratio_hi t0. Below comp_min t0 two further readings
     are tried: an outlined band (two thin strokes around the axis, extent pair_lo..pair_hi t0) and a
     layered band (the primary run plus one parallel stroke, extent comp_lo..comp_hi t0). Each valid
     station records (s, lo, hi, kind) with kind in {solid, outlined, layered}.
  4. Thickness = median band width; the fitted axis = robust line fit of the band mid-points (at most
     max_turn_deg of turn, shift at most snap_max_frac t0).
  5. Fallback flags: short, few_stations, ratio (outside ratio_lo..ratio_hi t0), line (one drawn stroke),
     metres (outside m_lo..m_hi at the plan scale).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

PIXEL_CENTRE = float(json.loads(Path(__file__).with_name("params.json").read_text())["raster"]["pixel_centre"]["value"])


def sample_px(img: np.ndarray, x, y) -> np.ndarray:
    """Bilinear sample of a float32 H x W map at sheet coordinates (x, y) (arrays of one 2-D shape, sampling frame
    of the module docstring); outside the image reads 0."""
    return cv2.remap(img, (np.asarray(x, np.float64) - PIXEL_CENTRE).astype(np.float32),
                     (np.asarray(y, np.float64) - PIXEL_CENTRE).astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def closing_rows(m: np.ndarray, k: int) -> np.ndarray:
    """Binary closing of each row of a uint8 map with a flat element of k samples, centred: the dilation's offsets
    {-a, ..., k - 1 - a} (a = k // 2) and the erosion's reflected offsets, so that the closing moves no run for any
    k (cv2.morphologyEx anchors both at a, which moves every run by one sample when k is even)."""
    ker = np.ones((1, int(k)), np.uint8)
    a = int(k) // 2
    return cv2.erode(cv2.dilate(m, ker, anchor=(a, 0)), ker, anchor=(int(k) - 1 - a, 0))


# ------------------------------------------------------------------ sheet statistics
def _run_lengths(m: np.ndarray) -> np.ndarray:
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    return np.flatnonzero(d.ravel() == -1) - np.flatnonzero(d.ravel() == 1)


def line_width(ink: np.ndarray) -> float:
    """Typical stroke width in px: the most common length (2 to 12 px) of horizontal and vertical ink runs."""
    m = ink > 0.5
    r = np.concatenate([_run_lengths(m), _run_lengths(m.T)])
    r = r[(r >= 2) & (r <= 12)]
    return float(np.bincount(r).argmax()) if r.size else 3.0


def sheet_ink(gray: np.ndarray, p: dict) -> tuple[np.ndarray, float, float]:
    """(ink map float32 H x W with 1 ink and 0 paper, grey threshold, stroke width px) of a uint8 sheet."""
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(thr, p["ink_thr_lo"], p["ink_thr_hi"]))
    ink = (gray < thr).astype(np.float32)
    return ink, thr, line_width(ink)


# ------------------------------------------------------------------ helpers
def frame(a, b):
    """(a, b, length, unit direction u, left normal n) of segment a -> b; u and n are None when a == b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-6:
        return a, b, 0.0, None, None
    u = d / L
    return a, b, L, u, np.array([-u[1], u[0]])


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of the True runs of a 1-D mask, end exclusive."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def close1d(mask: np.ndarray, k: int) -> np.ndarray:
    """1-D binary closing of each row with a centred flat element of k samples (edge padding, Stage 0 rule;
    closing_rows)."""
    if k <= 1:
        return mask
    pad = int(k)
    m = np.pad(mask.astype(np.uint8), ((0, 0), (pad, pad)), mode="edge")
    return closing_rows(m, int(k))[:, pad:-pad].astype(bool)


def fit_line(st, off, max_shift: float, max_turn_deg: float):
    """Robust fit off(s) = c0 + c1 s of band mid-points; None when the mean shift exceeds max_shift."""
    st, off = np.asarray(st, float), np.asarray(off, float)
    keep = np.ones(len(st), bool)
    c1, c0 = np.polyfit(st, off, 1)
    for _ in range(3):
        c1, c0 = np.polyfit(st[keep], off[keep], 1)
        r = np.abs(off - (c0 + c1 * st))
        new = r <= max(1.0, 2.5 * np.median(r[keep]))
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    if abs(math.degrees(math.atan(c1))) > max_turn_deg:
        c1, c0 = 0.0, float(np.median(off[keep]))
    if abs(c0 + c1 * st.mean()) > max_shift:
        return None
    return float(c0), float(c1)


def _dist0(lo: float, hi: float) -> float:
    return 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))


def _pick(rr: list, t0: float, near_lim: float, n_offs: int, p: dict):
    """Band (lo, hi, kind) of one closed profile, or None. rr = [(i0, i1, lo, hi)] in offset order."""
    inner = [r for r in rr if r[0] > 0 and r[1] < n_offs]
    prim = None
    if rr:
        r = min(rr, key=lambda r: _dist0(r[2], r[3]))
        if _dist0(r[2], r[3]) <= near_lim:
            prim = r
    if prim is not None and (prim[0] == 0 or prim[1] == n_offs):
        return None
    if prim is not None and prim[3] - prim[2] > p["ratio_hi"] * t0:
        return None
    w = None if prim is None else prim[3] - prim[2]
    if w is not None and w >= (p["comp_min"] if p["composite"] else p["pair_stroke"] * 1.1) * t0:
        return prim[2], prim[3], "solid"
    if p["pair"] and (w is None or w < p["pair_stroke"] * 1.1 * t0):
        best, bd = None, None
        thin = [r for r in inner if r[3] - r[2] <= p["pair_stroke"] * t0]
        for i in range(len(thin)):
            for j in range(i + 1, len(thin)):
                lo, hi = thin[i][2], thin[j][3]
                e = hi - lo
                if not (p["pair_lo"] * t0 <= e <= p["pair_hi"] * t0) or _dist0(lo, hi) > 0:
                    continue
                d = abs(e - t0)
                if bd is None or d < bd:
                    best, bd = (lo, hi, "outlined"), d
        if best is not None:
            return best
    if p["composite"] and prim is not None:
        best, bd = None, None
        for r in inner:
            if r is prim:
                continue
            lo, hi = min(r[2], prim[2]), max(r[3], prim[3])
            e = hi - lo
            if p["comp_lo"] * t0 <= e <= p["comp_hi"] * t0 and _dist0(lo, hi) == 0:
                d = abs(e - t0)
                if bd is None or d < bd:
                    best, bd = (lo, hi, "layered"), d
        if best is not None:
            return best
    return None if prim is None else (prim[2], prim[3], "solid")


# ------------------------------------------------------------------ one wall
def residual_ink(sr: dict, valid: list, t0: float, p: dict) -> float:
    """Share of the valid stations at which the model's band [-t0/2, t0/2] still holds drawn ink outside the
    measured band (averaged profile >= residual_thr more than 1 px beyond the band edges). A high share means
    the model's wider band rests on drawn lines (a leaf plus a light layer), not on paper."""
    if not valid or sr["prof"] is None:
        return 0.0
    prof, offs, st = sr["prof"], sr["offs"], sr["st"]
    idx = {float(s): i for i, s in enumerate(st)}
    hit = 0
    for s, lo, hi, _ in valid:
        row = prof[idx[s]]
        sel = (np.abs(offs) <= 0.5 * t0) & ((offs < lo - 1.0) | (offs > hi + 1.0))
        if sel.any() and float(row[sel].max()) >= p["residual_thr"]:
            hit += 1
    return hit / len(valid)



def stations(ink: np.ndarray, a, b, t0: float, p: dict) -> dict:
    """Per-station band readings of one wall (no decision): {'st': stations along a->b (px), 'valid':
    list of (s, lo, hi, kind) with lo/hi the band edges across the wall (px, left normal positive)}."""
    a, b, L, u, n = frame(a, b)
    out = {"n_stations": 0, "valid": [], "length_px": L, "prof": None, "offs": None, "st": None}
    if L < 1e-6 or not t0 or t0 <= 0:
        return out
    s0, s1 = p["end_skip"] * L, (1 - p["end_skip"]) * L
    k = int(max(1, min(300, (s1 - s0) / p["station_step"])))
    st = np.linspace(s0, s1, k) if k > 1 else np.array([0.5 * L])
    out["n_stations"] = len(st)
    W = max(1.6 * t0, 0.5 * t0 + 12.0)
    step = p["step_n"]
    offs = np.arange(-W, W + 1e-6, step)
    h = float(np.clip(p["along_frac"] * t0, p["along_min"], p["along_max"]))
    alo = np.arange(-h, h + 1e-6, 1.0)
    P = (a[None, None, None, :] + (st[:, None, None, None] + alo[None, :, None, None]) * u
         + offs[None, None, :, None] * n)
    pts = P.reshape(-1, len(offs), 2)
    samp = sample_px(ink, pts[..., 0], pts[..., 1])
    prof = samp.reshape(len(st), len(alo), len(offs)).mean(1)
    band = close1d(prof >= p["profile_thr"], round(max(p["close_min"], p["close_frac"] * t0) / step))
    out.update(prof=prof, offs=offs, st=st)
    near_lim = 0.5 * t0 + 2.0
    for s, row in zip(st, band):
        rr = [(r0, r1, offs[r0] - step / 2, offs[r1 - 1] + step / 2) for r0, r1 in runs(row)]
        pick = _pick(rr, t0, near_lim, len(offs), p)
        if pick is not None:
            out["valid"].append((float(s), float(pick[0]), float(pick[1]), pick[2]))
    return out


def measure(ink: np.ndarray, lw: float, a, b, t0: float, px_per_m: float | None, p: dict) -> dict:
    """Measurement record of one wall on a scan (see the module docstring). Keys: flag, t (measured band
    width or t0 on a fallback), t_raw, n_stations, n_valid, kinds (count per reading kind), a_fit/b_fit
    (fitted axis, sheet px, or the input axis), shift_px, measured (bool), stations (s, lo, hi, kind)."""
    a_l, b_l = [float(v) for v in a], [float(v) for v in b]
    rec = {"t0": t0, "t": t0, "a_fit": a_l, "b_fit": b_l, "shift_px": 0.0, "n_stations": 0, "n_valid": 0,
           "t_raw": None, "measured": False, "kinds": {}, "stations": [], "line_px": lw}
    _, _, L, u, n = frame(a, b)
    if L < 1e-6 or not t0 or t0 <= 0:
        rec["flag"] = "fallback_degenerate"
        return rec
    if L < p["short_frac"] * t0:
        rec["flag"] = "fallback_short"
        return rec
    sr = stations(ink, a, b, t0, p)
    rec["n_stations"] = sr["n_stations"]
    v = sr["valid"]
    rec["stations"] = v
    rec["n_valid"] = len(v)
    for x in v:
        rec["kinds"][x[3]] = rec["kinds"].get(x[3], 0) + 1
    if len(v) < max(p["min_stations"], p["min_share"] * sr["n_stations"]):
        rec["flag"] = "fallback_few_stations"
        return rec
    widths = [x[2] - x[1] for x in v]
    t = float(np.median(widths))
    rec["t_raw"] = t
    if not (p["ratio_lo"] * t0 <= t <= p["ratio_hi"] * t0):
        rec["flag"] = "fallback_ratio"
        return rec
    if t < p["line_band"] * lw and t < p["line_ratio"] * t0:
        rec["flag"] = "fallback_line"
        return rec
    if px_per_m and not (p["m_lo"] <= t / px_per_m <= p["m_hi"]):
        rec["flag"] = "fallback_metres"
        return rec
    rec.update(t=t, measured=True, flag="measured")
    rec["residual_ink_share"] = residual_ink(sr, v, t0, p)
    fit = fit_line([x[0] for x in v], [0.5 * (x[1] + x[2]) for x in v], p["snap_max_frac"] * t0, p["max_turn_deg"])
    if fit is not None:
        c0, c1 = fit
        a0 = np.asarray(a, float)
        rec["a_fit"] = (a0 + n * c0).tolist()
        rec["b_fit"] = (a0 + u * L + n * (c0 + c1 * L)).tolist()
        rec["shift_px"] = c0 + c1 * L / 2
        rec["fit"] = [c0, c1]
    else:
        rec["flag"] = "measured_noshift"
    return rec
