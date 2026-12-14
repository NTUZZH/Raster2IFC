"""Fit the record's wall geometry to the drawn ink after the thickness guard (no model call).

The multimodal model decides which walls exist and roughly where they run; this step measures where the
drawn bands actually lie and moves the record onto them. It runs on a guarded state and the sheet image and
returns a copy of each plan with every changed wall carrying guard['fit'] = {steps applied, evidence}.

Frames and units: sheet pixels (x right, y down); offsets across a wall along the left normal of a -> b.

Pixel convention. The sheets are rasterised with the pixel-area convention of the renderer (Matplotlib Agg,
and SVG in general): pixel (r, c) covers [c, c + 1] x [r, r + 1], so its centre lies at (c + 0.5, r + 0.5) in
sheet coordinates, while the image samplers (cv2.remap) read pixel (r, c) at coordinate (c, r). The shared readers
(l5.measure.drafting, l5.measure.scan) sample through l5.measure.scan.sample_px, which subtracts the pixel centre,
so a band centre read here is a sheet coordinate; their 1-D closing is centred, so the scan band centre needs no
correction either. Thickness readings do not depend on either; axis positions do.

Ink model (drafting mode, the guard's and the verifier's: l5.measure.drafting.bands). A cut wall is a closed
outline polygon of stroke width ws (read from the sheet by the guard) centred on the polygon edges, usually
hatched. Per station the profile across the wall gives bands; the fit reads either
  band:  the band that contains the axis or lies within 0.5 t + 2 px of it, wider than ws + stroke_tol px
         (an outline polygon with its hatch): centre = band middle, thickness = band width - ws;
  pair:  no such band, but one single stroke (width <= ws + stroke_tol) on each side of the axis (an outlined
         wall without hatch): centre = mid-point of the two stroke centres, thickness = their distance.
Stations inside a door or window on the wall line are skipped (the drawing shows the opening symbol), and a
station whose measured face (centre +- thickness / 2) lies inside another wall's or opening's band (buffered by
hidden_pad px) is rejected: the renderer draws the outline of the union of touching elements, so a shared face
carries no stroke (the verifier's hidden-face rule). Scan mode reads l5.measure.scan.stations (solid, outlined
or layered bands; thickness = band width) with the same aggregation.

Aggregation per wall: the stations of the more frequent reading kind; thickness tm = median; a station agrees
when its thickness lies within agree_px of tm; the reading is valid when at least max(min_stations,
min_share x stations) agree. The centre offset c = median centre of the agreeing stations, its spread the
median absolute deviation.

Steps (each switchable, `steps` in fit_params.json):
  angle     (4) snap a wall to the sheet's dominant directions (length-weighted histogram of wall directions
            folded to [0, 90), refined by the weighted mean within 2 degrees of the peak; the dominant pair is
            the peak and the peak + 90) when it lies within snap_deg of one; rotation about the mid-point.
  recentre  (1) move the axis across by c when the reading is valid, |c| >= min_shift_px, the spread is at most
            max_spread_px and |c| is at most max_shift_band x the drawn band (the model's axis lies inside the
            drawn band); direction kept.
  (reading again) when the reading at the record's thickness t is invalid or implausible for t, the wall is read
            again with probe thicknesses reprobe x t (2 t, then t / 2): a record far too thin or too thick sizes
            the profile window and the plausibility window wrongly. A second reading is used only when it is
            plausible for its own probe thickness and the record's axis lies within reprobe_centre x its
            thickness of the band centre.
  thickness (2) for walls whose thickness the guard did not replace, or replaced by more than agree_px from the
            fit's reading, take tm when the reading is valid, |tm - t| >= min_change_px, tm / t lies within the
            guard's plausibility window [ratio_lo, ratio_hi] and, with a plan scale, tm lies within
            [m_lo, m_hi] metres (the guard's validity rules; for a second reading, the window of its probe thickness).
  pool      pieces that the build would join into one wall (l5.build.ifc_writer.join_collinear, host_openings,
            join_collinear on the pre-fit geometry, the build's own tolerances) take the length-weighted mean
            shift and thickness of their pieces with a valid reading, so a fitted wall line stays one wall.
  ends      (3) close T and L junctions: a wall end moves to the intersection X of its axis with a non-parallel
            wall's axis (at least min_junction_deg apart) when X lies on that wall's extent (extended by the
            bound), the gap or overrun |E X| exceeds the build's own snap distance and is at most
            close_frac x max(t_i, t_j) + close_abs_px, and the ink agrees: a gap is closed only when the drawn
            band of the wall continues over the gap (at least ink_share of the stations show a band of the
            wall's width), an overrun is trimmed only when the stretch beyond the far face of the other wall
            shows no band (at most 1 - ink_share of the stations). No wall is created or deleted.
  merge     (5, optional) two collinear pieces of equal fitted thickness (within agree_px) whose fitted axes lie
            within join_offset_px and whose facing ends are at most gap_frac x t apart with the band drawn
            over the gap (ink_share) and no door or window in the gap become one wall.
"""
from __future__ import annotations

import copy
import logging
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.strtree import STRtree
from shapely.ops import unary_union

from ..state import Plan, State
from . import drafting, scan
from .params import load_params as _load

log = logging.getLogger(__name__)
PARAMS_PATH = Path(__file__).with_name("fit_params.json")
STEPS = ("angle", "recentre", "thickness", "pool", "ends", "merge")


def load_params(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    return _load(path or PARAMS_PATH, overrides)


def _r(x, d=3):
    return None if x is None else round(float(x), d)


def _fitrec(w) -> dict:
    """The wall's guard['fit'] record (created when absent)."""
    if w.guard is None:
        w.guard = {}
    return w.guard.setdefault("fit", {})


def _band_poly(a, b, t):
    if t is None or t <= 0 or list(a) == list(b):
        return None
    try:
        return LineString([a, b]).buffer(t / 2.0, cap_style="flat")
    except Exception:
        return None


# ------------------------------------------------------------------ readings
class Hidden:
    """Union of the other walls' and every opening's band near a wall (buffered by pad), for the shared-face
    rule. Built once per plan from the geometry the reading is taken on."""

    def __init__(self, walls, openings, pad: float):
        self.items = [(w.id, _band_poly(w.a[:2], w.b[:2], float(w.thickness_px or 0))) for w in walls]
        self.items += [(None, _band_poly(a, b, t)) for a, b, t in openings]
        self.items = [(i, g) for i, g in self.items if g is not None]
        self.tree = STRtree([g for _, g in self.items]) if self.items else None
        self.pad = pad

    def of(self, w, reach: float):
        if self.tree is None:
            return None
        me = _band_poly(w.a[:2], w.b[:2], max(2 * reach, 1e-3))
        if me is None:
            return None
        gs = [self.items[k][1].buffer(self.pad) for k in self.tree.query(me) if self.items[k][0] != w.id]
        if not gs:
            return None
        u = unary_union(gs)
        shapely.prepare(u)
        return u


def _openings(plan: Plan, walls) -> list[tuple]:
    """(a, b, t) of the plan's doors and windows, t = thickness of the wall whose axis is nearest the mid-point."""
    out = []
    for o in plan.doors + plan.windows:
        if o.a is None or o.b is None:
            continue
        m = 0.5 * (np.asarray(o.a[:2], float) + np.asarray(o.b[:2], float))
        best, bd = 8.0, None
        for w in walls:
            a, b = np.asarray(w.a[:2], float), np.asarray(w.b[:2], float)
            d = b - a
            L2 = float(d @ d)
            if L2 < 1e-9:
                continue
            s = float(np.clip((m - a) @ d / L2, 0, 1))
            dist = float(np.hypot(*(a + s * d - m)))
            if bd is None or dist < bd:
                bd, best = dist, float(w.thickness_px or 8.0)
        out.append((list(o.a[:2]), list(o.b[:2]), best))
    return out


def read_wall(w, t0: float, ink, mode: str, ctx: dict, P: dict) -> dict:
    """Station readings of one wall and their aggregate (module docstring). Returns {valid, kind, n_stations,
    n_read, n_agree, t, centre, spread, slope, stations: [(s, centre, t)]}."""
    a = np.asarray(w.a[:2], float)
    b = np.asarray(w.b[:2], float)
    out = {"valid": False, "kind": None, "n_stations": 0, "n_read": 0, "n_agree": 0, "t": None, "centre": None,
           "spread": None, "slope": None}
    _, _, L, u, n = drafting.frame(a, b)
    if u is None or t0 <= 0:
        return out
    readings = []
    if mode == "drafting":
        dp, ws = ctx["draft_params"], ctx["ws"]
        skip = drafting.opening_spans(a, b, t0, [(np.asarray(oa), np.asarray(ob)) for oa, ob, _ in ctx["openings"]])
        st, bl, _ = drafting.bands(ink, a, b, t0, ws, dp, False, skip)
        out["n_stations"] = int(len(st))
        stroke_max = ws + P["stroke_tol_px"]
        near_lim = 0.5 * t0 + 2.0
        for s, bands in zip(st, bl):
            pick = None
            if bands:
                near = min(bands, key=lambda x: 0.0 if x[0] <= 0 <= x[1] else min(abs(x[0]), abs(x[1])))
                dist = 0.0 if near[0] <= 0 <= near[1] else min(abs(near[0]), abs(near[1]))
                wd = near[1] - near[0]
                if dist <= near_lim and stroke_max < wd <= dp["ratio_hi"] * t0 + ws:
                    pick = ("band", 0.5 * (near[0] + near[1]), wd - drafting._ws_sub(ws))
                elif P["pairs"] and not dp.get("filled"):     # a filled sheet has no stroke pairs (wallconv)
                    strokes = [0.5 * (lo + hi) for lo, hi in bands if hi - lo <= stroke_max]
                    left = [c for c in strokes if c < 0]
                    right = [c for c in strokes if c > 0]
                    if left and right:
                        cl, cr = max(left), min(right)
                        if cr - cl > ws:
                            pick = ("pair", 0.5 * (cl + cr), cr - cl)
            if pick is not None:
                readings.append((float(s),) + pick)
    else:
        sp = ctx["scan_params"]
        sr = scan.stations(ink, a, b, t0, sp)
        out["n_stations"] = int(sr["n_stations"])
        for s, lo, hi, kind in sr["valid"]:
            readings.append((float(s), kind, 0.5 * (lo + hi), hi - lo))
    hid = ctx["hidden"].of(w, max(t0, max((r[3] for r in readings), default=0.0)) / 2 + 4.0) if readings else None
    if hid is not None and readings:
        keep = []
        for s, kind, c, t in readings:
            p0 = a + s * u + (c - t / 2) * n
            p1 = a + s * u + (c + t / 2) * n
            if not (shapely.contains_xy(hid, p0[0], p0[1]) or shapely.contains_xy(hid, p1[0], p1[1])):
                keep.append((s, kind, c, t))
        out["n_hidden"] = len(readings) - len(keep)
        readings = keep
    out["n_read"] = len(readings)
    if not readings:
        return out
    kinds = {}
    for r in readings:
        kinds[r[1]] = kinds.get(r[1], 0) + 1
    kind = max(kinds, key=kinds.get)
    if mode == "scan":                                   # one kind family on scans: every scan reading counts
        sel = readings
    else:
        sel = [r for r in readings if r[1] == kind]
    ts = np.array([r[3] for r in sel])
    tm = float(drafting._AGG(ts))
    ag = [r for r in sel if abs(r[3] - tm) <= P["agree_px"]]
    out.update(kind=kind, kinds=kinds, n_agree=len(ag), t=tm)
    if len(ag) < (1 if "nogate" in drafting.ABL else max(P["min_stations"], P["min_share"] * max(out["n_stations"], 1))):
        return out
    cs = np.array([r[2] for r in ag])
    ss = np.array([r[0] for r in ag])
    c = float(drafting._AGG(cs))
    out.update(valid=True, centre=c, spread=float(np.median(np.abs(cs - c))),
               t=float(drafting._AGG([r[3] for r in ag])), s_lo=float(ss.min()), s_hi=float(ss.max()))
    if len(ag) >= 5 and ss.max() - ss.min() > 1.0:
        out["slope"] = _theil_sen(ss, cs)
    return out


def _theil_sen(x: np.ndarray, y: np.ndarray, max_pairs: int = 4000) -> float:
    n = len(x)
    i, j = np.triu_indices(n, 1)
    if len(i) > max_pairs:
        k = np.linspace(0, len(i) - 1, max_pairs).astype(int)
        i, j = i[k], j[k]
    dx = x[j] - x[i]
    ok = np.abs(dx) > 1e-9
    return float(np.median((y[j] - y[i])[ok] / dx[ok])) if ok.any() else 0.0


# ------------------------------------------------------------------ steps
def dominant_directions(walls) -> float | None:
    """Dominant direction (degrees in [0, 90)) of the walls: the peak of the length-weighted histogram of
    directions folded to [0, 90) (0.5-degree bins, smoothed over three), refined to the length-weighted median
    direction within 2 degrees of it (a median, so a few skewed walls do not tilt the reference); None without
    walls."""
    ang, L = [], []
    for w in walls:
        d = np.asarray(w.b[:2], float) - np.asarray(w.a[:2], float)
        ln = float(np.hypot(*d))
        if ln < 1e-6:
            continue
        ang.append(math.degrees(math.atan2(d[1], d[0])) % 90.0)
        L.append(ln)
    if not ang:
        return None
    ang, L = np.asarray(ang), np.asarray(L)
    h, edges = np.histogram(ang, bins=180, range=(0, 90), weights=L)
    hs = h + np.roll(h, 1) + np.roll(h, -1)
    peak = edges[int(np.argmax(hs))] + 0.25
    dlt = (ang - peak + 45.0) % 90.0 - 45.0
    k = np.abs(dlt) < 2.0
    if not k.any():
        return float(peak % 90.0)
    o = np.argsort(dlt[k])                       # length-weighted median within 2 degrees of the peak
    cw = np.cumsum(L[k][o])
    return float((peak + dlt[k][o][int(np.searchsorted(cw, 0.5 * cw[-1]))]) % 90.0)


def snap_angle(w, theta0: float, snap_deg: float) -> float | None:
    """Rotate wall w about its mid-point onto the nearest of theta0 + k 90 degrees when within snap_deg;
    return the turn in degrees (None when not snapped)."""
    a, b = np.asarray(w.a[:2], float), np.asarray(w.b[:2], float)
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-6:
        return None
    ang = math.degrees(math.atan2(d[1], d[0]))
    dlt = (ang - theta0 + 45.0) % 90.0 - 45.0
    if abs(dlt) > snap_deg or abs(dlt) < 1e-9:
        return None
    new = math.radians(ang - dlt)
    m = 0.5 * (a + b)
    u = np.array([math.cos(new), math.sin(new)])
    w.a = [float(v) for v in m - 0.5 * L * u]
    w.b = [float(v) for v in m + 0.5 * L * u]
    return -dlt


def _shift(w, c: float):
    _, _, _, _, n = drafting.frame(w.a[:2], w.b[:2])
    d = c * n
    w.a = [float(v) for v in np.asarray(w.a[:2], float) + d]
    w.b = [float(v) for v in np.asarray(w.b[:2], float) + d]


def _thickness_ok(tm: float, t0: float, ppm, P: dict, g: dict) -> bool:
    if tm is None or tm <= 0 or t0 <= 0:
        return False
    if "nogate" in drafting.ABL:
        return True
    if not (P["ratio_lo"] <= tm / t0 <= P["ratio_hi"]):
        return False
    if ppm and not (P["m_lo"] <= tm / ppm <= P["m_hi"]):
        return False
    return True


def _runs(pre: Plan):
    """Lists of wall ids that the build would join into one wall on the geometry of `pre` (join, host, join)."""
    from ..build.ifc_writer import BOpening, _walls, host_openings, join_collinear, load_params as build_params
    BP = build_params()
    bw, _ = _walls(pre)
    runs, _ = join_collinear(bw, BP)
    ops = [BOpening(id=o.id, cls=c, a=np.asarray(o.a, float), b=np.asarray(o.b, float), state_host=None,
                    globalid_src=None)
           for c, items in (("IfcDoor", pre.doors), ("IfcWindow", pre.windows)) for o in items
           if o.a is not None and o.b is not None]
    host_openings(ops, runs, BP)
    runs, _ = join_collinear(runs, BP)
    return [list(r.members) for r in runs]


def _band_share(ink, a, b, t: float, mode: str, ctx: dict, P: dict) -> tuple[float, int]:
    """Share of stations along a -> b (sheet px) that show a band of thickness t (within agree_px + 1 px) near
    the axis, and the number of stations."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    if L < 2.0:
        return 0.0, 0
    pp = dict(ctx["draft_params"] if mode == "drafting" else ctx["scan_params"], end_skip=0.0)
    hits, n = 0, 0
    if mode == "drafting":
        ws = ctx["ws"]
        st, bl, _ = drafting.bands(ink, a, b, t, ws, pp, False, None)
        for bands in bl:
            n += 1
            for lo, hi in bands:
                if (lo <= 0 <= hi or min(abs(lo), abs(hi)) <= 0.5 * t + 2) and abs(hi - lo - ws - t) <= P["agree_px"] + 1.0:
                    hits += 1
                    break
    else:
        sr = scan.stations(ink, a, b, t, pp)
        n = sr["n_stations"]
        hits = sum(1 for _, lo, hi, _ in sr["valid"] if abs(hi - lo - t) <= P["agree_px"] + 1.0)
    return (hits / n if n else 0.0), n


def close_ends(plan: Plan, ink, mode: str, ctx: dict, P: dict, ppm: float | None) -> int:
    """Step 'ends' (module docstring). Moves are computed on the input geometry and applied together."""
    from ..build import geom as G
    from ..build.ifc_writer import load_params as build_params
    BP = build_params()
    k = ppm or BP["fallback_px_per_m"]
    walls = [w for w in plan.walls if w.kind == "wall"]
    geo = {w.id: (np.asarray(w.a[:2], float), np.asarray(w.b[:2], float), float(w.thickness_px)) for w in walls}
    moves = []
    for w in walls:
        a, b, ti = geo[w.id]
        u, _, L = G.seg_frame(a, b)
        if L < 1e-6:
            continue
        for end, E, uo in (("a", a, -u), ("b", b, u)):
            best = None
            for o in walls:
                if o.id == w.id:
                    continue
                oa, ob, tj = geo[o.id]
                uj, _, Lj = G.seg_frame(oa, ob)
                if Lj < 1e-6 or G.angle_between(u, uj) < P["min_junction_deg"]:
                    continue
                X = G.line_intersection(a, b, oa, ob)
                if X is None:
                    continue
                bound = P["close_frac"] * max(ti, tj) + P["close_abs_px"]
                snap = min(BP["snap_cap_m"] * k, BP["snap_factor"] * max(ti, tj) + BP["snap_abs_px"])
                sx = G.project_t(X, oa, ob)
                if sx < -bound or sx > Lj + bound:
                    continue
                dlt = float((X - E) @ uo)               # > 0: gap (end short of X), < 0: overrun
                if abs(dlt) <= snap or abs(dlt) > bound:
                    continue
                if dlt < 0 and (L + dlt) < 0.5 * L:      # trimming may not remove half the wall
                    continue
                if best is None or abs(dlt) < abs(best[1]):
                    best = (o.id, dlt, X, tj)
            if best is None:
                continue
            oid, dlt, X, tj = best
            if dlt > 0:      # gap: the wall's band must continue up to the near face of the other wall
                q = X - uo * (0.5 * tj)
                if float((q - E) @ uo) < 1.0:
                    share, nst = 1.0, 1
                else:
                    share, nst = _band_share(ink, E, q, ti, mode, ctx, P)
                ok = nst > 0 and share >= P["ink_share"]
            else:            # overrun: beyond the far face of the other wall there must be no band
                q = X + uo * (0.5 * tj)
                if float((E - q) @ uo) < 1.0:
                    share, nst, ok = 0.0, 1, True
                else:
                    share, nst = _band_share(ink, q, E, ti, mode, ctx, P)
                    ok = nst > 0 and share <= 1.0 - P["ink_share"]
            if ok:
                moves.append((w, end, X, oid, dlt, share))
    for w, end, X, oid, dlt, share in moves:
        if end == "a":
            w.a = [float(v) for v in X]
        else:
            w.b = [float(v) for v in X]
        _fitrec(w).setdefault("ends", []).append({"end": end, "to": oid, "move_px": _r(dlt), "band_share": _r(share)})
    return len(moves)


# ------------------------------------------------------------------ one plan
def fit_plan(plan: Plan, sheet_gray, mode: str, params: dict | None = None, steps=None,
             dpi: float | None = None, gparams: dict | None = None, convention: str | None = None,
             wparams: dict | None = None) -> Plan:
    """A copy of `plan` with the fit steps applied (module docstring). `gparams`: the guard parameters the
    pipeline ran the guard with (default: l5/measure/params.json), so that overridden reading and plausibility
    values reach the fit as well. `convention`: None or 'outlined' = the outlined fit (the default);
    'filled' = ws 0 and the drafting block of l5.measure.wallconv.filled_block(wparams), as in the guard."""
    P = params if isinstance(params, dict) else load_params(params)
    F = P["fit"]
    on = {s: bool(F["steps"].get(s, False)) for s in STEPS} if steps is None else {s: (s in steps) for s in STEPS}
    gray = getattr(sheet_gray, "gray", sheet_gray)
    dpi = dpi if dpi is not None else getattr(sheet_gray, "dpi", None)
    out = copy.deepcopy(plan)
    pre = copy.deepcopy(plan)
    ppm = out.scale.px_per_m if out.scale else None
    from .guard import load_params as guard_params
    GP = gparams if gparams is not None else guard_params()
    if mode == "drafting" and convention == "filled":
        from .wallconv import filled_block
        ink = drafting.darkness(gray)
        ctx = {"draft_params": filled_block(GP["drafting"], wparams), "ws": 0.0}
        V = ctx["draft_params"]
    elif mode == "drafting":
        ink = drafting.darkness(gray)
        sheet_rec = next(((w.guard or {}).get("sheet") for w in out.walls if (w.guard or {}).get("sheet")), None)
        if sheet_rec and sheet_rec.get("ws"):
            ws = float(sheet_rec["ws"])
        else:
            from .guard import _walls_for_strokes
            wl, cu = _walls_for_strokes(out)
            ws = drafting.stroke_widths(ink, wl, cu, GP["drafting"], dpi)["ws"]
        ctx = {"draft_params": GP["drafting"], "ws": ws}
        V = GP["drafting"]
    else:
        ink, _, lw = scan.sheet_ink(gray, GP["scan"])
        ctx = {"scan_params": GP["scan"], "lw": lw}
        V = GP["scan"]
    rules = {"ratio_lo": V["ratio_lo"], "ratio_hi": V["ratio_hi"], "m_lo": V["m_lo"], "m_hi": V["m_hi"]}
    stats = {s: 0 for s in STEPS}

    def eligible(w):
        g = w.guard or {}
        return (w.kind == "wall" and float(w.thickness_px or 0) > 0 and list(w.a) != list(w.b)
                and g.get("path") != "leaves" and g.get("split_from") is None)

    if on["angle"]:
        th = dominant_directions([w for w in out.walls if w.kind == "wall"])
        if th is not None:
            for w in out.walls:
                if w.kind != "wall":
                    continue
                turn = snap_angle(w, th, F["snap_deg"])
                if turn is not None:
                    _fitrec(w)["angle"] = {"turn_deg": _r(turn, 4), "dominant_deg": _r(th, 4)}
                    stats["angle"] += 1

    shifts, thick = {}, {}
    if on["recentre"] or on["thickness"] or on["pool"] or on["merge"]:
        ctx["openings"] = _openings(out, out.walls)
        ctx["hidden"] = Hidden(out.walls, ctx["openings"], F["hidden_pad"])
        for w in out.walls:
            if not eligible(w):
                continue
            t0 = float(w.thickness_px)
            rd = read_wall(w, t0, ink, mode, ctx, F)
            t_ref = t0
            if not (rd["valid"] and _thickness_ok(rd["t"], t0, ppm, rules, w.guard)):
                for fac in F["reprobe"]:              # the record's thickness may be far off: read again
                    r2 = read_wall(w, fac * t0, ink, mode, ctx, F)
                    if (r2["valid"] and _thickness_ok(r2["t"], fac * t0, ppm, rules, w.guard)
                            and abs(r2["centre"]) <= F["reprobe_centre"] * r2["t"]):
                        rd, t_ref = dict(r2, reprobe=fac), fac * t0
                        break
            rec = {"kind": rd["kind"], "n_stations": rd["n_stations"], "n_read": rd["n_read"],
                   "n_agree": rd["n_agree"], "t_px": _r(rd["t"]), "centre_px": _r(rd["centre"]),
                   "spread_px": _r(rd["spread"]), "valid": rd["valid"], "pixel_centre": scan.PIXEL_CENTRE,
                   "reprobe": rd.get("reprobe")}
            if w.guard is None:
                w.guard = {}
            w.guard["fit"] = dict(w.guard.get("fit", {}), reading=rec)
            if not rd["valid"]:
                continue
            band = rd["t"] + (drafting._ws_sub(ctx.get("ws", 0.0)) if mode == "drafting" and rd["kind"] == "band" else 0.0)
            c = rd["centre"]
            if (on["recentre"] and abs(c) >= F["min_shift_px"] and rd["spread"] <= F["max_spread_px"]
                    and abs(c) <= F["max_shift_band"] * band):
                shifts[w.id] = c
            src_measured = w.thickness_source == "measured"
            if on["thickness"] and _thickness_ok(rd["t"], t_ref, ppm, rules, w.guard):
                dt = abs(rd["t"] - t0)
                if dt >= F["min_change_px"] and (not src_measured or dt > F["agree_px"]):
                    thick[w.id] = rd["t"]
            w.guard["fit"]["_valid_reading"] = (rd["centre"], rd["t"])
    byid = {w.id: w for w in out.walls}
    if on["pool"]:
        runs = _runs(pre)
        for mem in runs:
            mem = [m for m in mem if m in byid]
            if len(mem) < 2:
                continue
            L = {m: float(np.hypot(*(np.asarray(byid[m].b[:2], float) - np.asarray(byid[m].a[:2], float))))
                 for m in mem}
            if not any(m in shifts or m in thick for m in mem):
                continue
            # common frame: the run's longest piece
            ref = max(mem, key=lambda m: L[m])
            _, _, _, _, nref = drafting.frame(byid[ref].a[:2], byid[ref].b[:2])
            val = [m for m in mem if "_valid_reading" in ((byid[m].guard or {}).get("fit") or {})]
            if not val:
                continue
            wsum = sum(L[m] for m in val)

            def sgn(m):
                _, _, _, _, nm = drafting.frame(byid[m].a[:2], byid[m].b[:2])
                return 1.0 if float(nm @ nref) >= 0 else -1.0
            if on["recentre"] and any(m in shifts for m in mem):
                c_run = sum(sgn(m) * shifts.get(m, 0.0) * L[m] for m in val) / wsum
                for m in mem:
                    shifts[m] = sgn(m) * c_run
                    _fitrec(byid[m])["pool"] = {"run_ref": ref, "n_pieces": len(mem), "n_valid": len(val)}
            if on["thickness"] and any(m in thick for m in mem):
                t_run = sum(thick.get(m, float(byid[m].thickness_px)) * L[m] for m in val) / wsum
                for m in mem:
                    thick[m] = t_run
                    _fitrec(byid[m]).setdefault("pool", {"run_ref": ref, "n_pieces": len(mem),
                                                                            "n_valid": len(val)})
            stats["pool"] += 1
    for m, c in shifts.items():
        if abs(c) < 1e-9:
            continue
        w = byid[m]
        _fitrec(w)["recentre"] = {"shift_px": _r(c), "axis_before": [[_r(v) for v in w.a[:2]], [_r(v) for v in w.b[:2]]]}
        _shift(w, c)
        stats["recentre"] += 1
    for m, t in thick.items():
        w = byid[m]
        if abs(t - float(w.thickness_px)) < 1e-9:
            continue
        _fitrec(w)["thickness"] = {"t_before_px": _r(w.thickness_px), "t_px": _r(t),
                                       "source_before": w.thickness_source}
        w.thickness_px = float(t)
        w.thickness_source = "measured"
        stats["thickness"] += 1
    for w in out.walls:
        f = (w.guard or {}).get("fit")
        if f is not None:
            f.pop("_valid_reading", None)
    if on["merge"]:
        stats["merge"] = merge_collinear(out, ink, mode, ctx, F)
    if on["ends"]:
        if "openings" not in ctx:
            ctx["openings"] = _openings(out, out.walls)
        stats["ends"] = close_ends(out, ink, mode, ctx, F, ppm)
    out.refinement = dict(out.refinement or {}, fit={"steps": [s for s in STEPS if on[s]], "counts": stats,
                                                       "params_sha1": P["_sha1"], "mode": mode})
    log.info("fit %s plan %s: %s", mode, out.plan_id, stats)
    return out


def merge_collinear(plan: Plan, ink, mode: str, ctx: dict, F: dict) -> int:
    """Step 'merge' (module docstring): join pairs of collinear pieces across an inked gap. Returns the number
    of merges; the absorbed wall is removed and recorded on the kept one."""
    from ..build import geom as G
    from ..build.ifc_writer import load_params as build_params
    BP = build_params()
    ops = [(np.asarray(o.a[:2], float), np.asarray(o.b[:2], float)) for o in plan.doors + plan.windows
           if o.a is not None and o.b is not None]
    n_merge = 0
    changed = True
    while changed:
        changed = False
        walls = [w for w in plan.walls if w.kind == "wall" and (w.guard or {}).get("split_from") is None]
        for i, wi in enumerate(walls):
            ai, bi = np.asarray(wi.a[:2], float), np.asarray(wi.b[:2], float)
            ui, _, Li = G.seg_frame(ai, bi)
            for wj in walls[i + 1:]:
                if abs(float(wi.thickness_px) - float(wj.thickness_px)) > F["agree_px"]:
                    continue
                aj, bj = np.asarray(wj.a[:2], float), np.asarray(wj.b[:2], float)
                uj, _, Lj = G.seg_frame(aj, bj)
                if G.angle_between(ui, uj) > BP["parallel_deg"]:
                    continue
                if max(G.perp_dist(aj, ai, bi), G.perp_dist(bj, ai, bi)) > BP["join_offset_px"]:
                    continue
                sj = sorted((G.project_t(aj, ai, bi), G.project_t(bj, ai, bi)))
                if sj[0] >= Li:
                    g0, g1 = Li, sj[0]
                elif sj[1] <= 0:
                    g0, g1 = sj[1], 0.0
                else:
                    continue                      # overlapping pieces are the build's join
                gap = g1 - g0
                t = 0.5 * (float(wi.thickness_px) + float(wj.thickness_px))
                if gap <= BP["join_gap_px"] or gap > F["gap_frac"] * t:
                    continue
                p0, p1 = ai + ui * g0, ai + ui * g1
                if any(max(G.perp_dist(oa, ai, bi), G.perp_dist(ob, ai, bi)) <= t / 2 + 2
                       and min(G.project_t(oa, ai, bi), G.project_t(ob, ai, bi)) < g1
                       and max(G.project_t(oa, ai, bi), G.project_t(ob, ai, bi)) > g0 for oa, ob in ops):
                    continue
                share, nst = _band_share(ink, p0, p1, t, mode, ctx, F)
                if nst == 0 or share < F["ink_share"]:
                    continue
                keep, lose = (wi, wj) if Li >= Lj else (wj, wi)
                ak, bk = np.asarray(keep.a[:2], float), np.asarray(keep.b[:2], float)
                uk, _, _ = G.seg_frame(ak, bk)
                s = [0.0, float((bk - ak) @ uk), float((np.asarray(lose.a[:2]) - ak) @ uk),
                     float((np.asarray(lose.b[:2]) - ak) @ uk)]
                keep.a = [float(v) for v in ak + min(s) * uk]
                keep.b = [float(v) for v in ak + max(s) * uk]
                keep.guard = keep.guard or {}
                keep.guard.setdefault("fit", {}).setdefault("merged", []).append(
                    {"absorbed": lose.id, "gap_px": _r(gap), "band_share": _r(share)})
                plan.walls = [w for w in plan.walls if w.id != lose.id]
                for o in plan.doors + plan.windows:
                    if o.host_wall == lose.id:
                        o.host_wall = keep.id
                n_merge += 1
                changed = True
                break
            if changed:
                break
    return n_merge


def fit_state(state: State, sheet, mode: str, params=None, steps=None, gparams: dict | None = None,
              conventions: dict | None = None, wparams: dict | None = None) -> State:
    out = copy.deepcopy(state)
    P = params if isinstance(params, dict) else load_params(params)
    out.plans = [fit_plan(p, sheet, mode, P, steps, gparams=gparams, convention=(conventions or {}).get(p.plan_id),
                          wparams=wparams) for p in state.plans]
    out.contract = dict(out.contract, fit={"mode": mode, "params_sha1": P["_sha1"],
                                           "steps": list(steps) if steps is not None else
                                           [s for s in STEPS if P["fit"]["steps"].get(s)]})
    return out
