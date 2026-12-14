"""Thickness guard: measure each wall's drawn band and decide whether the model's
thickness stands.

Frames and units: the plan is in the sheet frame (sheet pixels, x right, y down); thickness in sheet px.

`guard(plan, sheet_gray, mode, params) -> Plan` returns a copy of the plan in which every wall carries
  thickness_px          the value used downstream;
  thickness_source      'model' (kept), 'measured' (replaced by the drawn band) or 'fallback' (neither the
                        model nor the drawing gave a value; fallback.thickness_m at the plan scale);
  thickness_model_px    the model's own value;
  guard                 {mode, path, n_stations, n_valid, band_px (drawn band width), t_measured_px,
                        ratio (measured / model), ratio_basis, one_band_share (scan), agree_share and
                        openings_skipped (drafting), axis_model and axis_shift_px (drafting, when the axis
                        was moved; axis_fit_shift_px when it was not), leaf_index/split_from (cavity
                        leaves), stroke_px}.

Decision rule. The model's thickness is replaced only when (1) the measurement is valid (enough valid
stations, plausible against the model and in metres; the fallback_* paths of scan.py and drafting.py),
(2) the band is clearly one band (scan: at least one_band_share of the valid stations read as one solid or
outlined band, not as a leaf plus a light layer; drafting: one band, not separate leaves), (3) it rests on at
least min_stations valid stations, and (4) the ratio measured / model lies outside [keep_ratio_lo,
keep_ratio_hi] of the mode's block (drafting: plus the dead band and the cap below), and (5, scan only) when the measured band is narrower than the model's,
the rest of the model's band is paper at more than (1 - residual_ink_max) of the stations (a leaf plus a
lightly drawn layer keeps the model's band). Otherwise the model value is kept and the path says why.
  scan:     ratio = measured band width / model thickness; window [0.5, 1.5] (Stage 0 thickness scan: the
            model is within about 2 px on 8 of 10 pilot scans, the measurement's own error is 2 to 4.5 px,
            so only gross disagreements are corrected). The axis is never moved; the fitted axis is recorded.
  drafting: ratio = measured thickness (band minus one outline width) / model thickness. Stations inside the
            plan's doors and windows on the wall line are skipped (an opening shows its symbol, not the wall
            band). Curtain walls keep the model value (measure_curtain false: the drawing shows the glazing
            line, not the wall thickness). The model value is replaced when the ratio lies outside
            [keep_ratio_lo, keep_ratio_hi] (1.0, 1.0: any valid measurement, as in K1) and differs from the
            model by at least min_change_px; a change above max(cap_px, cap_frac x model) also needs an
            unambiguous band (agree_share, the share of stations whose single band is within agree_px of the
            median, at least unambiguous_share). The axis is moved across by the fitted band-centre offset
            (direction kept, snap_rotate false) only when the band is unambiguous, at least snap_min_band_px
            wide and the offset exceeds snap_min_px. A band read as k >= 2 cavity leaves at multi_share of
            the stations becomes k walls: the first leaf keeps the wall's id, the others are appended with the
            next free ids w<N>, w<N+1>, ... Set on the development round trip (scripts/guard_check.py): the
            ground-truth states of the 20 clean development sheets come out with every wall within 1 px of
            its thickness and no axis moved, and the K1 probe model states (1.5 to 2 times too thick) are
            still corrected.

Pooling over collinear runs (pool_runs, both modes). The model often traces one wall line as several
collinear pieces of one thickness, split at its openings. Decided piece by piece, the guard measures the long
pieces and leaves short piers at the model value, and the build then no longer joins the pieces (thickness
apart by more than join_thickness_px or axes by more than join_offset_px), so one wall is written as many.
After the per-piece decisions, the guard therefore finds on the PRE-guard geometry each run of pieces that the
build would join (l5.build.ifc_writer: join_collinear, host_openings, join_collinear again, with the build's own
parameters from l5/build/params.json, so no new tolerance), and every piece of a run in which the guard replaced at
least one thickness takes the length-weighted mean thickness of the run's measured pieces and its pre-guard axis
moved across by their length-weighted mean axis shift (shift = offset of a piece's guarded mid-point from its
pre-guard mid-point along the run's normal). pool_basis selects the measured pieces: 'valid' (default) = every
piece with a valid measurement, each at the thickness the guard decided for it (a piece kept because its band
agrees with the model counts at the model value); 'replaced' = only the pieces whose thickness was replaced.
With 'replaced', a short stub at a junction measured on a crossing band outweighed long pieces whose band
confirmed the model (K1 probe gni_project1_1, results/guard_check_pool.md). Pieces of runs without a measured
piece, single-piece runs and runs holding a cavity-leaf split keep the per-piece result. A piece that changed
records guard.pool {run, n_pieces, n_measured, t_before_px, shift_px, build_params_sha1}, and its
thickness_source becomes 'measured'.

Ablation "guard always on" (analysis plan Table 8): the override always_replace = true in a mode's block
(default false, absent from params.json) replaces the thickness of every measurable wall by its measurement:
every wall whose measurement is valid and rests on at least min_stations stations takes the measured value,
without the keep window, the one-band and residual-ink tests (scan) or the dead band and change cap
(drafting). Walls that cannot be measured (the fallback_* paths, curtain walls in drafting mode, degenerate
walls) keep the model value, and the axis rules are unchanged. Pipeline switch: l5.pipeline.Params.guard_always.

`mode='auto'` (a convenience; the pipeline passes the mode): drafting when the sheet looks like a digital
rendering in the project renderer's convention, else scan. The rule (block `auto`): at least
white_share_min of the light pixels (grey > 200) are pure white (255) and at most mid_grey_max of all pixels
are mid grey (41..199); and, when the plan's walls give at least min_strokes outer strokes, their median
width lies within outline_tol of the renderer's outline weight. Scans fail the first test (paper noise,
grey fills, blur); renderer sheets pass all three.
"""
from __future__ import annotations

import copy
import logging
import re
from pathlib import Path

import numpy as np

from ..state import Plan, Wall
from . import drafting, scan
from .params import load_params as _load

log = logging.getLogger(__name__)
PARAMS_PATH = Path(__file__).with_name("params.json")


def load_params(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """The guard parameters (values only) with '_sha1' of the file."""
    return _load(path or PARAMS_PATH, overrides)


def _gray(sheet) -> tuple[np.ndarray, float | None]:
    if hasattr(sheet, "gray"):
        return sheet.gray, getattr(sheet, "dpi", None)
    return np.asarray(sheet), None


def _walls_for_strokes(plan: Plan) -> tuple[list, list]:
    walls, curt = [], []
    for w in plan.walls:
        t = float(w.thickness_px or 0)
        if t > 0 and list(w.a) != list(w.b):
            (curt if w.kind == "curtain" else walls).append((list(w.a), list(w.b), t))
    return walls, curt


def sheet_stats(gray: np.ndarray) -> dict:
    """Grey-level statistics of the auto rule: share of light pixels that are pure white, share of mid grey."""
    light = gray > 200
    n_light = int(light.sum())
    white = float((gray == 255).sum() / n_light) if n_light else 0.0
    mid = float(((gray > 40) & (gray < 200)).mean())
    return {"white_share": round(white, 4), "mid_grey_share": round(mid, 4)}


def choose_mode(gray: np.ndarray, plan: Plan | None, params: dict, dpi: float | None = None) -> tuple[str, dict]:
    """('drafting' | 'scan', evidence) by the auto rule of the module docstring."""
    a = params["auto"]
    st = sheet_stats(gray)
    ok = st["white_share"] >= a["white_share_min"] and st["mid_grey_share"] <= a["mid_grey_max"]
    if ok and plan is not None and plan.walls:
        p = params["drafting"]
        walls, curt = _walls_for_strokes(plan)
        sw = drafting.stroke_widths(drafting.darkness(gray), walls, curt, p, dpi)
        st.update(outline_px=round(sw["ws"], 2), outline_source=sw["ws_source"])
        if sw["ws_source"] == "sheet":
            ref = p["outline_mm"] * float(dpi or p["default_dpi"]) / 25.4
            ok = abs(sw["ws"] - ref) <= a["outline_tol"] * ref
    return ("drafting" if ok else "scan"), st


def _next_ids(plan: Plan):
    nums = [int(m.group(1)) for w in plan.walls for m in [re.fullmatch(r"w(\d+)", w.id or "")] if m]
    k = (max(nums) + 1) if nums else len(plan.walls)
    while True:
        yield f"w{k}"
        k += 1


def _fallback_t(plan: Plan, params: dict) -> float:
    ppm = plan.scale.px_per_m if plan.scale else None
    f = params["fallback"]
    return float(f["thickness_m"] * ppm) if ppm else float(f["thickness_px"])


def _r(x, d=3):
    return None if x is None else round(float(x), d)


def _guard_scan(w: Wall, ink, lw, ppm, p) -> dict:
    t0 = float(w.thickness_px)
    rec = scan.measure(ink, lw, w.a, w.b, t0, ppm, p)
    g = {"mode": "scan", "n_stations": rec["n_stations"], "n_valid": rec["n_valid"], "band_px": _r(rec["t_raw"]),
         "t_measured_px": _r(rec["t_raw"]), "ratio": _r(rec["t_raw"] / t0) if rec["t_raw"] else None,
         "ratio_basis": "band/model", "kinds": rec["kinds"], "stroke_px": lw,
         "axis_fit": [[_r(v) for v in rec["a_fit"]], [_r(v) for v in rec["b_fit"]]], "axis_fit_shift_px": _r(rec["shift_px"])}
    n = rec["n_valid"]
    one = (rec["kinds"].get("solid", 0) + rec["kinds"].get("outlined", 0)) / n if n else 0.0
    g["one_band_share"] = round(one, 3)
    if not rec["measured"]:
        g["path"] = rec["flag"]
    elif n < p["min_stations"]:
        g["path"] = "fallback_few_stations"
    elif p.get("always_replace", False):
        g["path"] = "measured_always"
        w.thickness_px = float(rec["t"])
        w.thickness_source = "measured"
    elif one < p["one_band_share"]:
        g["path"] = "kept_not_one_band"
    elif p["keep_ratio_lo"] <= rec["t"] / t0 <= p["keep_ratio_hi"]:
        g["path"] = "kept_ratio"
    elif rec["t"] < t0 and rec.get("residual_ink_share", 0.0) >= p["residual_ink_max"]:
        g["path"] = "kept_ink_beyond_band"
    else:
        g["path"] = "measured"
        w.thickness_px = float(rec["t"])
        w.thickness_source = "measured"
    g["residual_ink_share"] = _r(rec.get("residual_ink_share"))
    return g


def _guard_drafting(w: Wall, dk, ppm, sw: dict, p, openings=()) -> tuple[dict, list[dict]]:
    """Guard record of one wall and the extra leaves [{a, b, t}] to append (cavity split). Rules in the module
    docstring (drafting)."""
    t0 = float(w.thickness_px)
    curtain = w.kind == "curtain"
    if curtain and not p["measure_curtain"]:
        return {"mode": "drafting", "path": "kept_curtain", "n_stations": 0, "n_valid": 0, "curtain": True}, []
    ws = sw["wc"] if curtain else sw["ws"]
    skip = drafting.opening_spans(w.a, w.b, t0, openings)
    rec = drafting.measure(dk, w.a, w.b, t0, ppm, ws, p, curtain, skip)
    g = {"mode": "drafting", "n_stations": rec["n_stations"], "n_valid": rec["n_valid"], "band_px": _r(rec["band_px"]),
         "t_measured_px": _r(rec["t_raw"]), "ratio": _r(rec["t_raw"] / t0) if rec["t_raw"] else None,
         "ratio_basis": "thickness/model", "stroke_px": round(ws, 3), "curtain": curtain,
         "agree_share": _r(rec["agree_share"]), "openings_skipped": len(skip)}
    extra = []
    if not rec["measured"]:
        g["path"] = rec["flag"]
        return g, extra
    if "nogate" not in drafting.ABL and rec["n_valid"] < p["min_stations"]:
        g["path"] = "fallback_few_stations"
        return g, extra
    if rec["leaves"] and p["split_leaves"]:
        lv = rec["leaves"]
        g.update(path="leaves", n_leaves=len(lv), leaf_index=0,
                 axis_model=[[_r(v) for v in w.a], [_r(v) for v in w.b]])
        w.a, w.b = [float(v) for v in lv[0]["a"]], [float(v) for v in lv[0]["b"]]
        w.thickness_px = float(lv[0]["t"])
        w.thickness_source = "measured"
        return g, lv[1:]
    t_new = float(rec["t_extent"]) if rec["leaves"] else float(rec["t"])   # leaves not split: outer extent
    clear = rec["agree_share"] >= p["unambiguous_share"]
    change = abs(t_new - t0)
    if p.get("always_replace", False):
        g["path"] = "measured_always"
        w.thickness_px = t_new
        w.thickness_source = "measured"
    elif p["keep_ratio_lo"] <= t_new / t0 <= p["keep_ratio_hi"]:
        g["path"] = "kept_ratio"
    elif change < p["min_change_px"]:
        g["path"] = "kept_small_change"
    elif change > max(p["cap_px"], p["cap_frac"] * t0) and not clear:
        g["path"] = "kept_change_cap"
    else:
        g["path"] = "measured"
        w.thickness_px = t_new
        w.thickness_source = "measured"
    if (p["recentre"] and rec["shift_px"] != 0.0 and abs(rec["shift_px"]) > p["snap_min_px"]
            and rec["band_px"] >= p["snap_min_band_px"] and clear):
        g.update(axis_model=[[_r(v) for v in w.a], [_r(v) for v in w.b]], axis_shift_px=_r(rec["shift_px"]))
        if p["snap_rotate"]:
            w.a, w.b = [float(v) for v in rec["a_fit"]], [float(v) for v in rec["b_fit"]]
        else:                            # move the axis across by the fitted centre offset, direction kept
            _, _, _, _, n = drafting.frame(w.a, w.b)
            d = rec["shift_px"] * n
            w.a, w.b = [float(v) for v in np.asarray(w.a, float) + d], [float(v) for v in np.asarray(w.b, float) + d]
    elif rec["shift_px"] != 0.0:
        g["axis_fit_shift_px"] = _r(rec["shift_px"])
    return g, extra


def _pool_runs(pre: Plan, out: Plan, basis: str = "valid") -> int:
    """Pool the guard's result over each collinear run the build would join on the pre-guard geometry (module
    docstring). `pre` is the plan before the guard, `out` the guarded plan (changed in place). Returns
    the number of pieces changed."""
    from ..build import geom as G
    from ..build.ifc_writer import BOpening, _walls, host_openings, join_collinear, load_params as build_params
    from ..build.ifc_writer import params_sha1 as build_sha1
    BP = build_params()
    bw, _ = _walls(pre)
    runs, _ = join_collinear(bw, BP)
    ops = [BOpening(id=o.id, cls=c, a=np.asarray(o.a, float), b=np.asarray(o.b, float), state_host=None,
                    globalid_src=None)
           for c, items in (("IfcDoor", pre.doors), ("IfcWindow", pre.windows)) for o in items
           if o.a is not None and o.b is not None]
    host_openings(ops, runs, BP)
    runs, _ = join_collinear(runs, BP)
    gw = {w.id: w for w in out.walls}
    pw = {w.id: w for w in pre.walls}
    split = {(w.guard or {}).get("split_from") for w in out.walls} - {None}
    bsha = build_sha1()
    changed = 0
    for run in runs:
        mem = [m for m in run.members if m in gw and m in pw]
        if len(mem) < 2 or any(m in split for m in mem):
            continue
        if not any(gw[m].thickness_source == "measured" for m in mem):
            continue                     # nothing replaced: the pieces keep the model value and still join
        if basis == "replaced":          # only the pieces whose thickness the guard replaced
            meas = [m for m in mem if gw[m].thickness_source == "measured"]
        else:                            # every piece with a valid measurement, at the thickness the guard decided
            meas = [m for m in mem if not str((gw[m].guard or {}).get("path", "fallback")).startswith("fallback")
                    and (gw[m].guard or {}).get("path") != "kept_curtain"]
        _, n, _ = G.seg_frame(run.a, run.b)
        L = {m: G.seg_frame(pw[m].a, pw[m].b)[2] for m in mem}
        wsum = sum(L[m] for m in meas)
        if wsum <= 0:
            continue

        def mid(w):
            return 0.5 * (np.asarray(w.a[:2], float) + np.asarray(w.b[:2], float))

        def off(m):
            return float((mid(gw[m]) - mid(pw[m])) @ n)

        t = sum(float(gw[m].thickness_px) * L[m] for m in meas) / wsum
        sft = sum(off(m) * L[m] for m in meas) / wsum
        for m in mem:
            w = gw[m]
            if abs(float(w.thickness_px) - t) <= 1e-9 and abs(off(m) - sft) <= 1e-9:
                continue
            g = dict(w.guard or {})
            g["pool"] = {"run": run.id, "n_pieces": len(mem), "n_measured": len(meas),
                         "t_before_px": _r(w.thickness_px), "shift_px": _r(sft), "build_params_sha1": bsha}
            w.guard = g
            w.thickness_px = float(t)
            w.thickness_source = "measured"
            d = sft * n
            w.a = [float(v) for v in np.asarray(pw[m].a[:2], float) + d]
            w.b = [float(v) for v in np.asarray(pw[m].b[:2], float) + d]
            changed += 1
    return changed


def guard(plan: Plan, sheet_gray, mode: str = "scan", params: dict | str | Path | None = None,
          convention: str | None = None, wparams: dict | None = None) -> Plan:
    """A copy of `plan` with the guard applied to every wall (module docstring). `sheet_gray` is the sheet
    as uint8 H x W (sheet frame) or an l5.io.Sheet; `params` a loaded dict, a file path or None (default).
    `convention` (l5.measure.wallconv): None or 'outlined' = the outlined measurement (the default);
    'filled' (drafting mode) = no outline stroke: ws = 0 and the drafting block of wallconv.filled_block(wparams)."""
    P = params if isinstance(params, dict) else load_params(params)
    gray, dpi = _gray(sheet_gray)
    out = copy.deepcopy(plan)
    auto = None
    if mode == "auto":
        mode, auto = choose_mode(gray, out, P, dpi)
    if mode not in ("scan", "drafting"):
        raise ValueError(f"unknown guard mode {mode!r}")
    ppm = out.scale.px_per_m if out.scale else None
    p = P[mode]
    if mode == "scan":
        ink, thr, lw = scan.sheet_ink(gray, p)
        sheet_rec = {"ink_threshold": thr, "stroke_px": lw}
    else:
        dk = drafting.darkness(gray)
        if convention == "filled":       # no outline stroke to read or subtract (l5.measure.wallconv)
            from .wallconv import filled_block
            p = filled_block(p, wparams)
            d = float(dpi or p["default_dpi"])
            sw = {"ws": 0.0, "n_ws": 0, "wc": p["curtain_mm"] * d / 25.4, "n_wc": 0,
                  "ws_source": "convention_filled", "wc_source": "renderer"}
        else:
            walls, curt = _walls_for_strokes(out)
            sw = drafting.stroke_widths(dk, walls, curt, p, dpi)
        sheet_rec = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sw.items()}
    ids = _next_ids(out)
    appended: list[Wall] = []
    openings = [(o.a, o.b) for o in out.doors + out.windows if o.a is not None and o.b is not None]
    for w in out.walls:
        t0 = float(w.thickness_px or 0)
        w.thickness_model_px = t0 if t0 > 0 else None
        if t0 <= 0 or list(w.a) == list(w.b):
            if t0 <= 0:
                w.thickness_px = _fallback_t(out, P)
                w.thickness_source = "fallback"
            w.guard = {"mode": mode, "path": "fallback_degenerate", "n_stations": 0, "n_valid": 0}
            continue
        w.thickness_source = "model"
        if mode == "scan":
            w.guard = _guard_scan(w, ink, lw, ppm, p)
        else:
            w.guard, extra = _guard_drafting(w, dk, ppm, sw, p, openings)
            for j, lf in enumerate(extra, start=1):
                nw = Wall(id=next(ids), a=[float(v) for v in lf["a"]], b=[float(v) for v in lf["b"]],
                          thickness_px=float(lf["t"]), kind=w.kind, thickness_source="measured",
                          thickness_model_px=t0,
                          guard=dict(w.guard, leaf_index=j, split_from=w.id))
                appended.append(nw)
        w.guard["sheet"] = sheet_rec
        w.guard["params_sha1"] = P["_sha1"]
        if auto is not None:
            w.guard["auto"] = auto
    out.walls.extend(appended)
    n_pool = _pool_runs(plan, out, p.get("pool_basis", "valid")) if p.get("pool_runs", False) else 0
    n_rep = sum(w.thickness_source == "measured" for w in out.walls)
    log.info("guard %s plan %s: %d walls, %d measured, %d leaves added, %d pooled", mode, out.plan_id,
             len(out.walls), n_rep, len(appended), n_pool)
    return out


def guard_state(state, sheet_gray, mode: str = "scan", params=None, conventions: dict | None = None,
                wparams: dict | None = None):
    """The guard over every plan of a State (a copy). `conventions`: {plan_id: 'outlined' | 'filled'} (None =
    the outlined default)."""
    out = copy.deepcopy(state)
    P = params if isinstance(params, dict) else load_params(params)
    out.plans = [guard(p, sheet_gray, mode, P, (conventions or {}).get(p.plan_id), wparams) for p in state.plans]
    return out
