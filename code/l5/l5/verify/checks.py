"""Per-element checks of a plan against the input drawing, with no reference model.

Frames and units: everything here is in the SHEET frame (pixels of the input image, x right, y down);
thickness, offsets and lengths in sheet px. Maps are sampled in the pixel-area frame of l5.measure.scan
(PIXEL_CENTRE subtracted before sampling) and 1-D closings use its centred element. Ported from stage0_src/verify.py (K3); every constant is read
from l5/verify/params.json.

Ink maps (one per sheet). ink = (grey < T) or (grey < local mean - local_drop and grey < local_max), T the
per-sheet Otsu threshold clipped to 100..210 (l5.measure.scan.sheet_ink); closed = ink closed with a square
of close_k x stroke width (bridges hatching); faint = ink or (grey < local mean - faint_drop and grey <
faint_max), used for door arcs only.

Elements to check. Scan mode (`rendered_back=None`): the plan's own elements; doors and windows take the
thickness of the wall whose axis is nearest to their mid-point (the rasteriser's rule). Drafting mode with
`rendered_back`: the elements as BUILT, read from the map.json of the built IFC rendered back by the project
renderer (wall_outline polygons -> axis and thickness, door and window symbols -> jamb-to-jamb segments,
column polygons, room_name anchors), mapped into the sheet frame through the build's model->sheet affine,
so that joins, hosting and thickness as built are what is checked. In drafting mode the drawn band of a
wall is its thickness plus one outline stroke (outline_mm at the sheet dpi), and the checks compare the
drawn band with t_drawn = t + outline.

Evidence per class (the `evidence` object of each report element; all px values sheet px):
  wall:   support (share of stations whose drawn band agrees with the predicted band by IoU >= station_agree),
          band_agreement (median station IoU), drawn_width_px, drawn_offset_px (median drawn band width and
          centre), mean_fill, paper_share, overrun [left, right], n_stations, n_valid, longest_unsupported,
          offset_* (axis-offset test: offset_median_px, offset_share, offset_limit_px, offset_n), reason.
  door:   arc, arc_kind, solid_inside, paper_inside, jambs, jamb_width_ratio, problems, notes.
  window: support (pattern share), peaks, the door fields except the arc.
  room:   edge_support, interior_wall_share, interior_wall_len_px, label_inside, problems, notes.
  column: fill (interior ink share), edge_support.
  all:    geom ({a, b, t} or {polygon}), hard_fail (a failure that does not depend on the main threshold),
          in_doubt_box (the element meets a focus box of the refinement stage; evidence only).
Verdicts (report-v1): supported, suspect_thickness, suspect_position, unsupported. The element `score` is
the number the main threshold is applied to; at the main threshold, flagged (verdict != supported) equals
hard_fail or score < threshold, so a scorer can re-derive the flags at other thresholds from the scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, Polygon, box as sbox

from ..io import canvas_scale
from ..measure import drafting as mdraft
from ..measure import scan as mscan
from ..raster import poly_ok, raster_fill, seg_geom

SEVERITY = {"unsupported": 0, "suspect_position": 1, "suspect_thickness": 2, "supported": 3}


# ------------------------------------------------------------------ ink
@dataclass
class Ink:
    """Ink maps of one sheet (bool H x W) and the sheet statistics."""
    ink: np.ndarray
    closed: np.ndarray
    faint: np.ndarray
    scan_ink: np.ndarray          # float32 ink map of l5.measure.scan (Otsu only), for the axis-offset profiles
    thr: float
    lw: float
    f: dict | None = None         # float32 copies of ink, closed and faint for sampling

    def __post_init__(self):
        self.f = {"ink": self.ink.astype(np.float32), "closed": self.closed.astype(np.float32),
                  "faint": self.faint.astype(np.float32)}


def ink_maps(gray: np.ndarray, P: dict, scan_params: dict, close_px: float | None = None) -> Ink:
    """Ink maps; `close_px` (drafting: from the outline width) replaces close_k x stroke width as the side of
    the 2-D closing square."""
    q = P["ink"]
    scan_ink, thr, lw = mscan.sheet_ink(gray, scan_params)
    base = scan_ink > 0.5
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (q["local_block"], q["local_block"]))
    ink = base | ((g < mean - q["local_drop"]) & (g < q["local_max"]))
    k = max(3, int(round(close_px if close_px else q["close_k"] * lw)))
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    faint = ink | ((g < mean - q["faint_drop"]) & (g < q["faint_max"]))
    return Ink(ink=ink, closed=closed, faint=faint, scan_ink=scan_ink, thr=float(thr), lw=float(lw))


def sample(m: np.ndarray, pts) -> np.ndarray:
    """Bilinear sample of map m (H x W) at points (..., 2) given as (x, y); outside reads 0. Pass float32 maps
    (Ink.f) on large sheets: a bool map is converted on every call."""
    pts = np.asarray(pts, float)
    if m.dtype != np.float32:
        m = m.astype(np.float32)
    return ndi.map_coordinates(m, [pts[..., 1].ravel() - mscan.PIXEL_CENTRE, pts[..., 0].ravel() - mscan.PIXEL_CENTRE],
                               order=1, mode="constant", cval=0.0).reshape(pts.shape[:-1])


def close1d_rows(mask: np.ndarray, k: float) -> np.ndarray:
    """1-D closing of each row over k samples (zero padding, K3 rule), centred element (l5.measure.scan.closing_rows)."""
    k = int(round(k))
    if k <= 1:
        return mask
    m = np.pad(mask.astype(np.uint8), ((0, 0), (k, k)), mode="constant")
    return mscan.closing_rows(m, k)[:, k:-k] > 0


frame = mscan.frame
runs1d = mscan.runs


# ------------------------------------------------------------------ elements (scan mode)
def opening_thickness(walls: list[dict], a, b, fallback: float) -> float:
    """Thickness of the wall whose axis is nearest to the opening's mid-point (first in order on ties)."""
    lines = [(LineString([w["a"], w["b"]]), w["t"]) for w in walls if w["a"] != w["b"] and w["t"] > 0]
    if not lines:
        return fallback
    mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return min(lines, key=lambda lt: lt[0].distance(mid))[1]


def elements_from_plan(plan, size: list[int]) -> dict:
    """Walls, columns, doors, windows and rooms of a plan as check records (sheet px)."""
    walls = [{"id": w.id, "cls": "wall", "a": [float(v) for v in w.a], "b": [float(v) for v in w.b],
              "t": float(w.thickness_px or 0), "kind": w.kind, "globalid": w.globalid, "part": str(getattr(w, "part", None) or "cut")}
             for w in plan.walls]
    ppm = plan.scale.px_per_m if plan.scale else None
    fb = 0.2 * ppm if ppm else 4.0 / canvas_scale(size)
    ops = {}
    for key, cls in (("doors", "door"), ("windows", "window")):
        ops[key] = []
        for o in getattr(plan, key):
            a, b = [float(v) for v in o.a], [float(v) for v in o.b]
            ops[key].append({"id": o.id, "cls": cls, "a": a, "b": b, "t": opening_thickness(walls, a, b, fb),
                             "globalid": o.globalid})
    rooms = [{"id": r.id, "cls": "room", "name": r.name, "outdoor": bool(r.outdoor), "geom": poly_ok(r.polygon),
              "globalid": r.globalid} for r in plan.rooms]
    cols = [{"id": c.id, "cls": "column", "geom": poly_ok(c.polygon), "globalid": c.globalid} for c in plan.columns]
    return {"walls": walls, "doors": ops["doors"], "windows": ops["windows"], "rooms": rooms, "columns": cols}


# ------------------------------------------------------------------ walls
def opening_spans(w: dict, openings: list[dict]) -> list[tuple[float, float]]:
    """Intervals along the wall (px) covered by openings lying on the wall line."""
    a, b, L, u, n = frame(w["a"], w["b"])
    spans = []
    if L == 0:
        return spans
    for o in openings:
        oa, ob = np.asarray(o["a"], float), np.asarray(o["b"], float)
        d = ob - oa
        lo = float(np.hypot(*d))
        if lo == 0 or abs(float(np.dot(d / lo, u))) < math.cos(math.radians(15)):
            continue
        if max(abs(np.dot(oa - a, n)), abs(np.dot(ob - a, n))) > w["t"] / 2 + 3:
            continue
        s0, s1 = sorted([float(np.dot(oa - a, u)), float(np.dot(ob - a, u))])
        if s1 > 0 and s0 < L:
            spans.append((s0, s1))
    return spans


def axis_offset(w: dict, t: float, ink: Ink, mode: str, ctx: dict, P: dict) -> dict:
    """Axis-offset test: the drawn band centre per station from the thickness guard's
    profiles (l5.measure scan or drafting reading) against the predicted axis. Returns offset_* evidence and
    'off' (bool): more than share_<mode> of at least min_stations measured stations lie farther than
    max(min_px, frac_<mode> t) from the axis (per-mode values: params.json, block offset)."""
    q = P["offset"]
    frac, share_max = q[f"frac_{mode}"], q[f"share_{mode}"]
    lim = max(q["min_px"], frac * t)
    if mode == "drafting":
        return _face_offset(w, t, ctx, q, lim, ctx.get("openings"))
    sr = mscan.stations(ink.scan_ink, w["a"], w["b"], t, ctx["scan_params"])
    cen = [0.5 * (x[1] + x[2]) for x in sr["valid"]]
    n = len(cen)
    out = {"offset_n": n, "offset_limit_px": round(lim, 2), "offset_median_px": None, "offset_share": None}
    if n == 0:
        return out | {"off": False}
    c = np.asarray(cen)
    share = float((np.abs(c) > lim).mean())
    out.update(offset_median_px=round(float(np.median(c)), 2), offset_share=round(share, 3))
    return out | {"off": bool(n >= q["min_stations"] and share > share_max)}


def hidden_faces(w: dict, st: np.ndarray, faces, ctx: dict) -> np.ndarray:
    """Bool (stations, len(faces)): the face point (offset f across the wall at station s) lies inside another
    wall's or opening's band (ctx['hidden_of'], drafting only), where the renderer draws no face line."""
    out = np.zeros((len(st), len(faces)), bool)
    hid = ctx.get("hidden_of", lambda _w: None)(w)
    if hid is None or not len(st):
        return out
    a, b, L, u, n = frame(w["a"], w["b"])
    for j, f in enumerate(faces):
        pts = a[None, :] + st[:, None] * u[None, :] + f * n[None, :]
        out[:, j] = shapely.contains_xy(hid, pts[:, 0], pts[:, 1])
    return out


def wall_outline(w: dict, ctx: dict) -> float:
    """Outline stroke width of a wall on a drafted sheet, px: the cut-wall weight, or the thin weight for walls
    below the cut plane, railings and curtain walls (the renderer draws all three with thin lines; a built
    railing is drawn back as a below-cut footprint outline)."""
    if ctx.get("mode") == "drafting" and ("below" in str(w.get("part", "")) or w.get("kind") in ("curtain", "railing")):
        return ctx.get("outline_thin", ctx["outline"])
    return ctx["outline"]


def _face_offset(w: dict, t: float, ctx: dict, q: dict, lim: float, openings: list[dict] | None = None) -> dict:
    """Drafting form of the axis-offset test: each face of the predicted wall (offsets -t/2 and +t/2, t the
    thickness without the outline) should carry an outline stroke (the renderer centres the stroke on the
    polygon edge). When t <= merged_frac x outline, or fewer than two strokes lie within t/2 + outline of the
    axis at a station, the two strokes have merged into one dark run and its centre is compared with the axis. Stations inside an opening on the wall line are skipped, and a face point that lies inside
    another wall's or opening's band (ctx['hidden'], buffered by hidden_pad px) is not tested: the renderer
    draws the outline of the union of touching walls, so a shared face carries no stroke. A station is off when
    a tested face has no stroke centre within lim; the offset estimate of a station is the mean deviation of the
    nearest strokes from the tested faces."""
    ow = wall_outline(w, ctx)
    reach = t / 2 + lim + ow + 2.0
    st, strokes = mdraft.strokes(ctx["dk"], w["a"], w["b"], reach, ow, ctx["draft_params"])
    a, b, L, u, n = frame(w["a"], w["b"])
    keep = np.ones(len(st), bool)
    for s0, s1 in opening_spans(w, openings or []):
        keep &= ~((st >= s0 - 1) & (st <= s1 + 1))
    faces = np.array([-t / 2, t / 2])
    hidden = hidden_faces(w, st, faces, ctx)
    merged = t <= q["merged_frac"] * ow
    offs, off_st, n_hidden = [], [], 0
    for i, cs in enumerate(strokes):
        if not keep[i]:
            continue
        test = ~hidden[i]
        if not test.any():
            n_hidden += 1
            continue
        if not cs:
            continue
        c = np.asarray(cs)
        near = c[np.abs(c) <= t / 2 + ow]
        if merged or len(near) < 2:     # the two face strokes merge into one run centred on the axis
            if not test.all():
                continue
            pool = near if len(near) else c
            dev = [float(pool[int(np.argmin(np.abs(pool)))])]
        else:
            dev = []
            for j in np.flatnonzero(test):
                d = c - faces[j]
                dev.append(float(d[int(np.argmin(np.abs(d)))]))
        off_st.append(any(abs(x) > lim for x in dev))
        offs.append(float(np.mean(dev)))
    k = len(off_st)
    out = {"offset_n": k, "offset_limit_px": round(lim, 2), "offset_median_px": None, "offset_share": None,
           "offset_basis": "faces", "offset_hidden_stations": n_hidden}
    if k == 0:
        return out | {"off": False}
    share = float(np.mean(off_st))
    out.update(offset_median_px=round(float(np.median(offs)), 2), offset_share=round(share, 3))
    return out | {"off": bool(k >= q["min_stations"] and share > q["share_drafting"])}


def check_wall(w: dict, ink: Ink, openings: list[dict], mode: str, ctx: dict, P: dict) -> dict:
    """Station agreement of the drawn ink band with the predicted band, the K3 verdicts and the axis-offset
    test. Returns {verdict, score, hard_fail, evidence}."""
    q = P["wall"]
    a, b, L, u, n = frame(w["a"], w["b"])
    ow = wall_outline(w, ctx)
    t = w["t"] + ow                                 # drawn band: thickness plus one outline stroke (drafting)
    ev = {"length_px": round(L, 1), "t_px": round(w["t"], 2), "t_drawn_px": round(t, 2)}
    if L < 2 or w["t"] <= 0:
        return {"verdict": "unsupported", "score": 0.0, "hard_fail": True, "evidence": ev | {"reason": "degenerate"}}
    skip = min(t, 0.3 * L)
    st = np.arange(skip, L - skip + 1e-6, q["station_step"])
    if st.size == 0:
        st = np.array([L / 2])
    keep = np.ones(st.size, bool)
    for s0, s1 in opening_spans(w, openings):
        keep &= ~((st >= s0 - 1) & (st <= s1 + 1))
    if keep.sum() == 0:
        return {"verdict": "supported", "score": 1.0, "hard_fail": False,
                "evidence": ev | {"reason": "covered by openings", "n_stations": 0}}
    st = st[keep]
    half = t / 2.0
    step = q["step_n"]
    w_out = float(np.clip(q["out_w_frac"] * t, q["out_w_min"], q["out_w_max"]))
    reach = half + max(q["margin_min"], q["margin_frac"] * t)
    offs = np.arange(-reach, reach + 1e-6, step)
    pts = a[None, None, :] + st[:, None, None] * u[None, None, :] + offs[None, :, None] * n[None, None, :]
    prof = sample(ink.f["closed"], pts) >= 0.5
    prof = close1d_rows(prof, max(2.0, q["close1d"] * t) / step)
    inband = np.abs(offs) <= half
    fill = prof[:, inband].mean(axis=1)
    left = (offs <= -half - q["out_gap"]) & (offs >= -half - q["out_gap"] - w_out)
    right = (offs >= half + q["out_gap"]) & (offs <= half + q["out_gap"] + w_out)
    ov = [float((prof[:, left].mean(axis=1) >= q["out_fill"]).mean()),
          float((prof[:, right].mean(axis=1) >= q["out_fill"]).mean())]
    agree = np.zeros(st.size)
    width = np.full(st.size, np.nan)
    centre = np.full(st.size, np.nan)
    open_end = np.zeros(st.size, bool)
    nO = offs.size
    tol = max(1.5, q["merge_tol"] * t)
    hidden = hidden_faces(w, st, (-half, half), ctx) if mode == "drafting" else np.zeros((st.size, 2), bool)
    for i, row in enumerate(prof):
        rr = [(offs[s0] - step / 2, offs[s1 - 1] + step / 2, s0 == 0 or s1 == nO) for s0, s1 in runs1d(row)]
        if hidden[i, 0]:                 # shared face: ink beyond it belongs to the neighbour
            rr = [(max(r[0], -half), r[1], False) for r in rr if r[1] > -half]
        if hidden[i, 1]:
            rr = [(r[0], min(r[1], half), False) for r in rr if r[0] < half]
        rr = [r for r in rr if r[1] > -half - tol and r[0] < half + tol]
        if not rr:
            continue
        lo, hi = min(r[0] for r in rr), max(r[1] for r in rr)
        if hidden[i, 0]:
            lo = -half
        if hidden[i, 1]:
            hi = half
        open_end[i] = any(r[2] for r in rr)
        o = min(hi, half) - max(lo, -half)
        agree[i] = max(0.0, o) / (max(hi, half) - min(lo, -half))
        width[i], centre[i] = hi - lo, (hi + lo) / 2
    both = hidden.all(axis=1)            # inside other elements on both sides: no evidence either way
    if both.all():
        return {"verdict": "supported", "score": 1.0, "hard_fail": False,
                "evidence": ev | {"reason": "covered by other elements", "n_stations": int(st.size)}}
    valid = ~open_end & ~both
    n_valid = int(valid.sum())
    ambiguous = n_valid < max(3, q["ambig_share"] * st.size)
    use = ~both if ambiguous else valid
    sup = agree >= q["station_agree"]
    support = float(sup[use].mean())
    med_agree = float(np.median(agree[use]))
    ink_any = q["ink_any_drafting"] if mode == "drafting" else q["ink_any"]
    paper = float((fill[use] < ink_any).mean())
    if mode == "drafting" and w.get("kind") == "curtain" and q["curtain_presence_drafting"]:
        present = float((fill >= ink_any).mean())
        ev.update(presence=round(present, 3), n_stations=int(st.size), drawn_width_px=None)
        if present >= q["support_min"]:
            return {"verdict": "supported", "score": present, "hard_fail": False,
                    "evidence": ev | {"reason": "curtain line present"}}
        if q["curtain_ends_drafting"]:   # a curtain wall cut only at its end mullions
            se = min(t, L / 3)
            ends = []
            for s0 in (0.0, L - se):
                sts = np.arange(s0, s0 + se + 1e-6, 1.0)
                pe = a[None, None, :] + sts[:, None, None] * u[None, None, :] + offs[inband][None, :, None] * n[None, None, :]
                ends.append(float(((sample(ink.f["closed"], pe) >= 0.5).mean(axis=1) >= ink_any).mean()))
            ev.update(end_presence=[round(v, 3) for v in ends])
            if min(ends) >= q["curtain_end_share"]:     # score on the end rule's scale: 1 at the share
                return {"verdict": "supported", "score": min(1.0, min(ends) / q["curtain_end_share"]), "hard_fail": False,
                        "evidence": ev | {"reason": "curtain end mullions present"}}
        return {"verdict": "unsupported", "score": present, "hard_fail": False,
                "evidence": ev | {"reason": "no ink in the band"}}
    wm = float(np.nanmedian(width[use])) if np.isfinite(width[use]).any() else 0.0
    cm = float(np.nanmedian(centre[use])) if np.isfinite(centre[use]).any() else 0.0
    longest, cur = 0, 0
    for v in sup[use]:
        cur = 0 if v else cur + 1
        longest = max(longest, cur)
    ev.update(support=round(support, 3), band_agreement=round(med_agree, 3), mean_fill=round(float(fill.mean()), 3),
              paper_share=round(paper, 3), drawn_width_px=round(wm, 2), drawn_offset_px=round(cm, 2),
              overrun=[round(v, 3) for v in ov], ambiguous=bool(ambiguous), n_stations=int(st.size),
              n_valid=n_valid, longest_unsupported=round(longest * q["station_step"] / L, 3))
    off = axis_offset(w, w["t"], ink, mode, ctx, P)
    ev.update({k: v for k, v in off.items() if k != "off"})
    if paper >= q["paper_share"]:
        return {"verdict": "unsupported", "score": support, "hard_fail": True, "evidence": ev | {"reason": "no ink in the band"}}
    line_w = q["line_frac_drafting"] * ow if mode == "drafting" else q["line_lw"] * ink.lw
    if wm <= line_w:
        return {"verdict": "unsupported", "score": support, "hard_fail": True, "evidence": ev | {"reason": "single line"}}
    thick = wm < q["thick_ratio"] * t and abs(cm) < q["centred_frac"] * t
    thin = wm > q["thin_ratio"] * t
    if (q["thick_always"] and thick) or (q["thin_always"] and thin):
        return {"verdict": "suspect_thickness", "score": support, "hard_fail": True,
                "evidence": ev | {"reason": "too thick" if thick else "too thin"}}
    if support >= q["support_min"]:
        if off["off"]:
            return {"verdict": "suspect_position", "score": support, "hard_fail": True,
                    "evidence": ev | {"reason": "axis off the drawn band centre"}}
        return {"verdict": "supported", "score": support, "hard_fail": False, "evidence": ev | {"reason": "ok"}}
    if thick:
        verdict, reason = "suspect_thickness", "too thick"
    elif thin:
        verdict, reason = "suspect_thickness", "too thin"
    else:
        verdict, reason = "suspect_position", "shifted"
    return {"verdict": verdict, "score": support, "hard_fail": bool(off["off"]),
            "evidence": ev | {"reason": reason, "axis_off": bool(off["off"])}}


# ------------------------------------------------------------------ doors and windows
def band_profiles(o: dict, m: np.ndarray, t: float, step_n: float, margin: float = 0.0, step: float = 2.0,
                  end_skip: float = 0.15, along: float = 2.0):
    a, b, L, u, n = frame(o["a"], o["b"])
    if L < 2:
        return None, None, L
    half = t / 2.0 + margin
    st = np.arange(end_skip * L, (1 - end_skip) * L + 1e-6, step)
    if st.size == 0:
        st = np.array([L / 2])
    offs = np.arange(-half, half + 1e-6, step_n)
    alg = np.arange(-along, along + 1e-6, 1.0)
    pts = (a[None, None, None, :] + (st[:, None, None, None] + alg[None, None, :, None]) * u
           + offs[None, :, None, None] * n)
    return sample(m, pts).mean(axis=2), offs, L


def arc_score(o: dict, faint: np.ndarray, P: dict, t: float = 0.0, mode: str = "scan") -> tuple[float, str | None]:
    """Best share of rays (arc_deg_lo..hi from the wall) that hit ink on one ring of constant radius
    (arc_r_lo..hi x width from either jamb) or on two half-width rings (double door), either side. The ring
    centres are the jamb points on the axis moved towards the swing side by k t for k in hinge_offsets_<mode>
    (0 = on the axis, K3; 0.5 = on the wall face, where drafted hinges sit). With exclude_band_<mode>, ring
    samples within t/2 + band_pad px of the door axis (the host wall's own drawn band) are not evidence, and a
    ray with no sample outside the band leaves the share; fewer than min_rays_share of the rays left gives 0."""
    q = P["door"]
    a0, b0, L, u, n = frame(o["a"], o["b"])
    if L < 6:
        return 0.0, None
    excl = (t / 2 + q["band_pad"]) if (q.get(f"exclude_band_{mode}") and t > 0) else None
    best = (0.0, None)
    for k in q[f"hinge_offsets_{mode}"]:
        for sgn in (1, -1):
            sc = _arc_rings(a0 + sgn * k * t * n, b0 + sgn * k * t * n, L, u, sgn * n, faint, q, (a0, n, excl))
            if sc[0] > best[0]:
                best = sc
    return best


def _arc_rings(a, b, L, u, m, faint, q, band=None) -> tuple[float, str | None]:
    th = np.radians(np.arange(q["arc_deg_lo"], q["arc_deg_hi"] + 1, 3))
    a0, n0, excl = band if band is not None else (None, None, None)

    def ring(h, d, m, rs):
        best = 0.0
        dirs = np.cos(th)[:, None] * d[None, :] + np.sin(th)[:, None] * m[None, :]
        for r in rs:
            rr = np.array([r - 1.5, r - 0.75, r, r + 0.75, r + 1.5])
            pts = h[None, None, :] + rr[None, :, None] * dirs[:, None, :]
            hit = sample(faint, pts) >= 0.5
            if excl is None:
                sc = float(hit.any(axis=1).mean())
            else:
                ok = np.abs((pts - a0) @ n0) > excl
                rays = ok.any(axis=1)
                if rays.sum() < q["min_rays_share"] * th.size:
                    continue
                sc = float((hit & ok).any(axis=1)[rays].mean())
            best = max(best, sc)
        return best

    best = (0.0, None)
    rs1 = np.arange(q["arc_r_lo"] * L, q["arc_r_hi"] * L + 1e-6, 1.0)
    rs2 = np.arange(q["arc_r2_lo"] * L, q["arc_r2_hi"] * L + 1e-6, 1.0)
    for h, d in ((a, u), (b, -u)):
        sc = ring(h, d, m, rs1)
        if sc > best[0]:
            best = (sc, "single")
    s1, s2 = ring(a, u, m, rs2), ring(b, -u, m, rs2)
    if (s1 + s2) / 2 > best[0]:
        best = ((s1 + s2) / 2, "double")
    return best


def _band_extent(row, offs, half, tol, step_n):
    rr = [(offs[s0] - step_n / 2, offs[s1 - 1] + step_n / 2) for s0, s1 in runs1d(row)]
    rr = [r for r in rr if r[1] > -half - tol and r[0] < half + tol]
    if not rr:
        return None
    return min(r[0] for r in rr), max(r[1] for r in rr)


def jambs(o: dict, closed: np.ndarray, t: float, P: dict) -> list[dict]:
    """Wall band just beyond both ends: solid share, drawn width, and whether the opening pattern continues."""
    q, qw = P["opening"], P["wall"]
    step_n = qw["step_n"]
    a, b, L, u, n = frame(o["a"], o["b"])
    half = t / 2.0
    reach = half + max(qw["margin_min"], qw["margin_frac"] * t)
    offs = np.arange(-reach, reach + 1e-6, step_n)
    inband = np.abs(offs) <= half
    depth = max(4.0, min(q["jamb_depth"] * t + 2.0, 0.5 * L))
    inner_st = np.arange(0.15 * L, 0.85 * L + 1e-6, 2.0)
    inner_mean = sample(closed, a + inner_st[:, None, None] * u + offs[None, :, None] * n).mean(axis=0)
    out = []
    for side, base, dirn in (("a", a, -u), ("b", b, u)):
        st = np.arange(2.0, depth + 1e-6, 1.0)
        prof = sample(closed, base + st[:, None, None] * dirn + offs[None, :, None] * n)
        rows = close1d_rows(prof >= 0.5, max(2.0, qw["close1d"] * t) / step_n)
        fill = rows[:, inband].mean(axis=1)
        solid = float((fill >= q["jamb_fill"]).mean())
        ext = [_band_extent(r, offs, half, max(1.5, qw["merge_tol"] * t), step_n) for r in rows]
        widths = [e[1] - e[0] for e in ext if e]
        pm = prof.mean(axis=0)
        cont = float(np.corrcoef(pm, inner_mean)[0, 1]) if pm.std() > 1e-3 and inner_mean.std() > 1e-3 else 0.0
        out.append({"side": side, "solid": round(solid, 3), "width_px": round(float(np.median(widths)) if widths else 0.0, 2),
                    "continues": round(cont, 3)})
    return out


def opening_common(o: dict, ink: Ink, t: float, P: dict, mode: str = "scan") -> tuple[dict, list[tuple[str, str]]]:
    """Wall-continues and jamb-thickness tests shared by doors and windows; problems as (text, verdict)."""
    q = P["opening"]
    solid_map = ink.f["ink"] if (mode == "drafting" and q["solid_raw_drafting"]) else ink.f["closed"]
    prof, offs, L = band_profiles(o, solid_map, t, P["wall"]["step_n"], end_skip=0.15)
    fill = (prof >= 0.5).mean(axis=1)
    jb = jambs(o, ink.f["closed"], t, P)
    solid_inside = float((fill >= q["open_solid"]).mean())
    paper_inside = float((fill < P["wall"]["ink_any"]).mean())
    widths = [j["width_px"] for j in jb if j["solid"] >= 0.5]
    wr = (float(np.median(widths)) / t) if widths and t > 0 else None
    problems, notes = [], []
    if solid_inside >= (q["solid_share_drafting"] if mode == "drafting" else q["solid_share"]):
        problems.append(("wall continues through the opening", "suspect_position"))
    if wr is not None and not (q["jamb_ratio_lo"] <= wr <= q["jamb_ratio_hi"]):
        problems.append(("thickness differs from the wall at the ends", "suspect_thickness"))
    if not any(j["solid"] >= 0.5 for j in jb):
        notes.append("no wall band at either end")
    if any(j["solid"] < 0.5 and j["continues"] >= q["continue_corr"] for j in jb):
        notes.append("opening pattern continues past an end")
    ev = {"length_px": round(L, 1), "solid_inside": round(solid_inside, 3), "paper_inside": round(paper_inside, 3),
          "jambs": jb, "jamb_width_ratio": None if wr is None else round(wr, 3), "notes": notes}
    return ev, problems


def _opening_verdict(problems: list[tuple[str, str]], main_fail: tuple[str, str] | None) -> tuple[str, bool]:
    allp = problems + ([main_fail] if main_fail else [])
    if not allp:
        return "supported", False
    return min((v for _, v in allp), key=SEVERITY.get), bool(problems)


def check_door(o: dict, ink: Ink, ctx: dict, P: dict) -> dict:
    t = o["t"] + ctx["outline"]
    _, _, L, _, _ = frame(o["a"], o["b"])
    ev = {"t_px": round(o["t"], 2), "t_drawn_px": round(t, 2)}
    if L < P["opening"]["min_len"] or o["t"] <= 0:
        return {"verdict": "unsupported", "score": 0.0, "hard_fail": True,
                "evidence": ev | {"problems": ["degenerate"], "arc": 0.0}}
    info, problems = opening_common(o, ink, t, P, ctx["mode"])
    arc, kind = arc_score(o, ink.f["faint"], P, t, ctx["mode"])
    arc_min = P["door"].get(f"arc_min_{ctx['mode']}", P["door"]["arc_min"])
    main = ("no swing arc", "unsupported") if arc < arc_min else None
    verdict, hard = _opening_verdict(problems, main)
    ev.update(info, arc=round(arc, 3), arc_kind=kind, problems=[p for p, _ in problems + ([main] if main else [])])
    return {"verdict": verdict, "score": float(arc), "hard_fail": hard, "evidence": ev}


def _glass_stations(o: dict, rows: np.ndarray, offs: np.ndarray, t: float, ctx: dict, P: dict):
    """Drafting window pattern per station (rows: ink across the drawn band, offsets offs px from the window
    axis). The renderer draws a window as a white frame rectangle with two glazing lines at the axis, 0.2 x the
    window depth apart, so a station is good when ink lies within glass_zone px of the axis (glass half-gap +
    half a glazing line + glass_pad px) and no ink run is wider than the drawn band + merged_extra_px. A plain
    wall leaves the axis white (unfilled) or crosses it only at its hatch lines; in thin walls the outline
    strokes cover the axis as well, and the test cannot tell a window from a wall there."""
    q = P["window"]
    px_mm = ctx["outline"] / P["drafting"]["outline_mm"]
    zone = 0.1 * o["t"] + 0.5 * q["glass_mm"] * px_mm + q["glass_pad"]
    mid = np.abs(offs) <= zone
    step_n = P["wall"]["step_n"]
    good, peaks = [], []
    for row in rows:
        rr = runs1d(row)
        wmax = max([(e - s) * step_n for s, e in rr], default=0.0)
        peaks.append(len(rr))
        good.append(bool(row[mid].any()) and wmax <= t + q["merged_extra_px"])
    return good, peaks


def check_window(o: dict, ink: Ink, ctx: dict, P: dict) -> dict:
    q = P["window"]
    t = o["t"] + ctx["outline"]
    _, _, L, _, _ = frame(o["a"], o["b"])
    ev = {"t_px": round(o["t"], 2), "t_drawn_px": round(t, 2)}
    if L < P["opening"]["min_len"] or o["t"] <= 0:
        return {"verdict": "unsupported", "score": 0.0, "hard_fail": True,
                "evidence": ev | {"problems": ["degenerate"], "support": 0.0}}
    info, problems = opening_common(o, ink, t, P, ctx["mode"])
    step_n = P["wall"]["step_n"]
    prof, offs, _ = band_profiles(o, ink.f["ink"], t, step_n, margin=2.0, end_skip=0.1)
    if ctx["mode"] == "drafting" and q["glass_test_drafting"]:
        good, peaks = _glass_stations(o, prof >= 0.5, offs, t, ctx, P)
    else:
        lo_n, wlim = q["lines_lo"], max(q["line_max"] * t, 2.5 * ink.lw)
        good, peaks = [], []
        for row in prof >= 0.5:
            rr = runs1d(row)
            wmax = max([(e - s) * step_n for s, e in rr], default=0.0)
            peaks.append(len(rr))
            good.append(lo_n <= len(rr) <= q["lines_hi"] and wmax <= wlim)
    support = float(np.mean(good))
    main = ("no thin glazing lines", "unsupported") if support < q["support_min"] else None
    if ctx["mode"] == "drafting" and main is None and q["continues_needs_no_glazing_drafting"]:
        problems = [p for p in problems if p[0] != "wall continues through the opening"]
    verdict, hard = _opening_verdict(problems, main)
    ev.update(info, support=round(support, 3), peaks=int(np.median(peaks)),
              problems=[p for p, _ in problems + ([main] if main else [])])
    return {"verdict": verdict, "score": support, "hard_fail": hard, "evidence": ev}


# ------------------------------------------------------------------ rooms and columns
def _window_mask(g, shape) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    H, W = shape
    x0, y0, x1, y1 = [int(v) for v in g.bounds]
    x0, y0 = max(0, x0 - 1), max(0, y0 - 1)
    x1, y1 = min(W, x1 + 2), min(H, y1 + 2)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), bool), (0, 0, 0, 0)
    return raster_fill(g, (x1 - x0, y1 - y0), offset=(x0, y0)), (x0, y0, x1, y1)


def perimeter_support(g, closed: np.ndarray, open_mask: np.ndarray, step: float, edge_out: float,
                      shared=None) -> float:
    """Share of perimeter stations with ink within edge_out px outside or 1 px inside (stations inside an
    opening count as supported, and so do stations inside `shared`, the other rooms' boundaries buffered:
    a boundary between two spaces that the drawing does not draw)."""
    ext = LineString(list(g.exterior.coords))
    Pm = ext.length
    st = np.arange(0, Pm, step)
    if len(st) == 0:
        return 0.0
    pts = np.array([ext.interpolate(s).coords[0] for s in st])
    nxt = np.array([ext.interpolate(min(s + 1.0, Pm)).coords[0] for s in st])
    prv = np.array([ext.interpolate(max(s - 1.0, 0)).coords[0] for s in st])
    d = nxt - prv
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    probe = pts + 2.0 * nrm
    inside = shapely.contains_xy(g, probe[:, 0], probe[:, 1])
    nrm[inside] *= -1
    offs = np.arange(-1.0, edge_out + 1e-6, 0.5)
    sp = pts[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    hit = (sample(closed, sp) >= 0.5).any(axis=1)
    H, W = closed.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
    ok = hit | open_mask[yi, xi]
    if shared is not None:
        ok |= shapely.contains_xy(shared, pts[:, 0], pts[:, 1])
    return float(ok.mean())


def edge_supports(g, closed: np.ndarray, open_mask: np.ndarray, step: float, edge_out: float, min_len: float,
                  shared=None, bands=None) -> list[dict]:
    """Per polygon edge longer than min_len px (exterior ring, sheet px): the share of its stations (step px
    apart) with ink within edge_out px outside or 1 px inside, stations in an opening, in `shared` or in
    `bands` (the plan's wall bands, buffered) counting as on ink (the rule of perimeter_support, edge by edge,
    plus the wall bands: an edge along a wall of the plan is a room boundary however the wall is drawn, e.g. a
    curtain wall drawn as one thin line on its axis). Returns [{index, a, b, length_px, share}]."""
    cs = list(g.exterior.coords)
    out = []
    H, W = closed.shape
    for k in range(len(cs) - 1):
        a, b = np.asarray(cs[k], float), np.asarray(cs[k + 1], float)
        L = float(np.hypot(*(b - a)))
        if L <= min_len:
            continue
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        if shapely.contains_xy(g, *(mid + 2.0 * nrm)):
            nrm = -nrm
        st = np.arange(step / 2, L, step)
        pts = a[None, :] + st[:, None] * u[None, :]
        offs = np.arange(-1.0, edge_out + 1e-6, 0.5)
        sp = pts[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        ok = (sample(closed, sp) >= 0.5).any(axis=1)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
        ok |= open_mask[yi, xi]
        if shared is not None:
            ok |= shapely.contains_xy(shared, pts[:, 0], pts[:, 1])
        if bands is not None:
            ok |= shapely.contains_xy(bands, pts[:, 0], pts[:, 1])
        out.append({"index": k, "a": [round(float(v), 1) for v in a], "b": [round(float(v), 1) for v in b],
                    "length_px": round(L, 1), "share": round(float(ok.mean()), 3)})
    return out


def check_room(r: dict, ink: Ink, wall_like: np.ndarray, open_mask: np.ndarray, anchors: list, t_med: float,
               labels_on_sheet: bool, P: dict, shared=None, bands=None, wall_dirs=None) -> dict:
    q = P["room"]
    g = r["geom"]
    ev = {"name": r["name"], "outdoor": r["outdoor"]}
    if g is None:
        return {"verdict": "unsupported", "score": 0.0, "hard_fail": True, "evidence": ev | {"problems": ["degenerate"]}}
    edge = perimeter_support(g, ink.f["closed"], open_mask, q["step"], q["edge_out"], shared)
    inner = g.buffer(-max(3.0, 0.75 * t_med))
    wall_len, wall_share = 0.0, 0.0
    if not inner.is_empty and inner.area > 0:
        m, (x0, y0, x1, y1) = _window_mask(inner, ink.closed.shape)
        if m.size:
            wl = wall_like[y0:y1, x0:x1] & m
            wall_share = float(wl.sum() / max(1, m.sum()))
            if wl.any():
                n_lab, _, stats, _ = cv2.connectedComponentsWithStats(wl.astype(np.uint8), connectivity=8)
                if n_lab > 1:
                    wall_len = float(max(max(stats[i, 2], stats[i, 3]) for i in range(1, n_lab)))
    label = None
    if r["name"] and anchors:
        cand = [p for nm, p in anchors if nm == r["name"]]
        if cand:
            label = bool(any(g.contains(Point(p)) for p in cand))
    problems = []
    main = ("edge not on ink", "suspect_position") if edge < q["edge_min"] else None
    weak = []
    if q["edge_rule"]:
        es = edge_supports(g, ink.f["closed"], open_mask, q["step"], q["edge_out"], q["edge_len_t"] * t_med, shared, bands)
        weak = [e for e in es if e["share"] < q["edge_share_min"]]
        if wall_dirs is not None and len(wall_dirs) and q["edge_parallel_deg"] > 0:
            cmax = math.cos(math.radians(q["edge_parallel_deg"]))
            for e in weak:      # an edge along the plan's wall directions may be an undrawn space boundary
                d = np.subtract(e["b"], e["a"], dtype=float)
                d /= max(1e-9, float(np.hypot(*d)))
                e["along_walls"] = bool(np.max(np.abs(wall_dirs @ d)) >= cmax)
            weak = [e for e in weak if not e["along_walls"]]
        if weak:
            problems.append(("edge off the drawing", "suspect_position"))
    if label is False:
        problems.append(("label anchor outside", "suspect_position"))
    if not r["name"] and not r["outdoor"] and labels_on_sheet:
        problems.append(("no room label found inside", "suspect_position"))
    notes = []
    if wall_len >= q["wall_len"] * math.sqrt(g.area) and wall_len >= 3 * t_med:
        notes.append("wall-like ink inside")
    if not r["name"] and not r["outdoor"] and labels_on_sheet:
        notes.append("unnamed indoor room on a plan whose other rooms carry names")
    verdict, hard = _opening_verdict(problems, main)
    ev.update(area_px=round(g.area, 1), edge_support=round(edge, 3), interior_wall_share=round(wall_share, 4),
              interior_wall_len_px=round(wall_len, 1), label_inside=label, weak_edges=weak,
              problems=[p for p, _ in problems + ([main] if main else [])], notes=notes)
    return {"verdict": verdict, "score": edge, "hard_fail": hard, "evidence": ev}


def check_column(c: dict, ink: Ink, open_mask: np.ndarray, P: dict) -> dict:
    """Interior ink share and perimeter-on-ink share; score = the larger (filled or outlined columns)."""
    g = c["geom"]
    if g is None:
        return {"verdict": "unsupported", "score": 0.0, "hard_fail": True, "evidence": {"problems": ["degenerate"]}}
    m, (x0, y0, x1, y1) = _window_mask(g, ink.closed.shape)
    fill = float((ink.closed[y0:y1, x0:x1] & m).sum() / max(1, m.sum())) if m.size else 0.0
    edge = perimeter_support(g, ink.f["closed"], open_mask, P["room"]["step"], P["room"]["edge_out"])
    score = max(fill, edge)
    ok = score >= P["column"]["fill_min"]
    return {"verdict": "supported" if ok else "unsupported", "score": score, "hard_fail": False,
            "evidence": {"fill": round(fill, 3), "edge_support": round(edge, 3)}}


# ------------------------------------------------------------------ unexplained ink
def mask_of(geoms, shape, pad: float = 0.0) -> np.ndarray:
    H, W = shape
    m = np.zeros((H, W), bool)
    for g in geoms:
        if g is None or g.is_empty:
            continue
        gg = g.buffer(pad) if pad else g
        x0, y0, x1, y1 = gg.bounds
        x0, y0 = max(0, int(x0) - 1), max(0, int(y0) - 1)
        x1, y1 = min(W, int(math.ceil(x1)) + 2), min(H, int(math.ceil(y1)) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        m[y0:y1, x0:x1] |= raster_fill(gg, (x1 - x0, y1 - y0), offset=(x0, y0))
    return m


def unexplained(ink: Ink, wall_g, open_g, room_g, col_g, wall_like, box_px, ppm, t_med, P) -> tuple:
    """Share of ink in the building box (text-like components masked) farther than cover_pad from every
    element, and the missed boxes: wall-like unexplained components at least miss_len t long and miss_area
    t^2 in area (t = median wall thickness), sorted by ink area, largest first. Returns (share, missed,
    opening mask padded by cover_pad, the building box clipped to the sheet)."""
    q = P["unexplained"]
    H, W = ink.ink.shape
    bx0, by0 = max(0, int(min(box_px[0], box_px[2]))), max(0, int(min(box_px[1], box_px[3])))
    bx1, by1 = min(W, int(max(box_px[0], box_px[2]))), min(H, int(max(box_px[1], box_px[3])))
    box = np.zeros((H, W), bool)
    box[by0:by1, bx0:bx1] = True
    wall_mask = mask_of(wall_g, (H, W))
    open_mask = mask_of(open_g, (H, W), pad=q["cover_pad"])
    text_max = max(q["text_max_lw"] * ink.lw, q["text_max_m"] * ppm if ppm else 0)
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(ink.ink.astype(np.uint8), connectivity=8)
    touch = np.zeros(n_lab, bool)
    touch[np.unique(lab[wall_mask])] = True
    small = (np.maximum(stats[:, 2], stats[:, 3]) <= text_max) & ~touch
    small[0] = False
    text = small[lab]
    cover = mask_of(list(wall_g) + list(col_g), (H, W), pad=q["cover_pad"]) | open_mask
    room_edges = mask_of([g.exterior.buffer(q["cover_pad"]) for g in room_g if g is not None], (H, W))
    ink_box = ink.closed & box & ~text
    unexpl = ink_box & ~cover & ~room_edges
    share = float(unexpl.sum() / max(1, ink_box.sum()))
    miss_src = wall_like & box & ~cover & ~text
    n2, _, st2, _ = cv2.connectedComponentsWithStats(miss_src.astype(np.uint8), connectivity=8)
    missed = []
    for i in range(1, n2):
        x, y, w_, h_, area = [int(v) for v in st2[i]]
        if max(w_, h_) >= q["miss_len"] * t_med and area >= q["miss_area"] * t_med ** 2:
            missed.append({"box": [x, y, x + w_, y + h_], "ink_px": area, "length_px": max(w_, h_)})
    missed.sort(key=lambda m: -m["ink_px"])
    return share, missed, open_mask, [bx0, by0, bx1, by1]


# ------------------------------------------------------------------ doubt boxes
def doubt_boxes_of(plan) -> list[list[float]]:
    """Focus boxes of the refinement rounds (sheet px), from plan.refinement['rounds'][*]['focus'][*]['box_sheet']."""
    out = []
    ref = getattr(plan, "refinement", None) or {}
    for rnd in ref.get("rounds", []) or []:
        for b in rnd.get("focus", []) or []:
            bb = b.get("box_sheet") if isinstance(b, dict) else None
            if bb and len(bb) == 4:
                out.append([float(v) for v in bb])
    return out


def in_any_box(g, boxes: list) -> bool:
    if g is None or not boxes:
        return False
    return any(g.intersects(sbox(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))) for b in boxes)


def element_geom(rec: dict):
    """Shapely geometry of a check record (sheet px): the band for walls and openings, the polygon otherwise."""
    if rec["cls"] in ("wall", "door", "window"):
        return seg_geom(rec["a"], rec["b"], max(float(rec["t"]), 1e-3))
    return rec.get("geom")
