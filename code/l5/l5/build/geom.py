"""Plane geometry shared by the build step, the read-back and the IFC-level scorer.

Every function here is frame-agnostic: it works on 2-D points in whatever frame the caller
uses (sheet pixels, x right, y down, in the build step; model metres in the read-back).
Lengths come back in the units of the input.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union


def as_xy(p: Sequence[float]) -> np.ndarray:
    return np.asarray(p[:2], dtype=float)


def unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else None


def seg_frame(a, b) -> tuple[np.ndarray, np.ndarray, float]:
    """(u, n, length): unit vector a -> b, its left normal (-u_y, u_x), and |b - a|."""
    a, b = as_xy(a), as_xy(b)
    d = b - a
    L = float(np.hypot(*d))
    u = d / L if L > 1e-12 else np.array([1.0, 0.0])
    return u, np.array([-u[1], u[0]]), L


def angle_between(u1: np.ndarray, u2: np.ndarray) -> float:
    """Angle in degrees between two undirected lines, in [0, 90]."""
    c = abs(float(np.clip(u1 @ u2, -1.0, 1.0)))
    return math.degrees(math.acos(min(1.0, c)))


def perp_dist(p, a, b) -> float:
    """Distance of point p from the infinite line through a and b."""
    u, n, _ = seg_frame(a, b)
    return abs(float((as_xy(p) - as_xy(a)) @ n))


def project_t(p, a, b) -> float:
    """Coordinate of p along the line a -> b, in length units, 0 at a."""
    u, _, _ = seg_frame(a, b)
    return float((as_xy(p) - as_xy(a)) @ u)


def line_intersection(a1, b1, a2, b2) -> np.ndarray | None:
    """Intersection of the infinite lines a1-b1 and a2-b2, None when parallel."""
    p, r = as_xy(a1), as_xy(b1) - as_xy(a1)
    q, s = as_xy(a2), as_xy(b2) - as_xy(a2)
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12 * max(1.0, float(np.hypot(*r)) * float(np.hypot(*s))):
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    return p + t * r


def interval_overlap(i1: tuple[float, float], i2: tuple[float, float]) -> float:
    lo, hi = max(min(i1), min(i2)), min(max(i1), max(i2))
    return max(0.0, hi - lo)


def polys_of(g) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]


def band_polygon(a, b, t: float, ext_a: float = 0.0, ext_b: float = 0.0) -> Polygon:
    """Rectangle of width t centred on segment a-b, extended by ext_a before a and ext_b after b."""
    u, n, L = seg_frame(a, b)
    a, b = as_xy(a) - ext_a * u, as_xy(b) + ext_b * u
    h = 0.5 * t * n
    return Polygon([a - h, b - h, b + h, a + h])


# ------------------------------------------------------------------ wall runs from a cut polygon
def _line_intervals(geom, p0: np.ndarray, u: np.ndarray, span: tuple[float, float]) -> list[tuple[float, float]]:
    """Intervals (coordinates along u from p0) where the line p0 + s u lies inside geom."""
    s0, s1 = span
    ln = LineString([p0 + (s0 - 1.0) * u, p0 + (s1 + 1.0) * u])
    hit = geom.intersection(ln)
    out = []
    for g in getattr(hit, "geoms", [hit]):
        if g.is_empty or g.geom_type != "LineString":
            continue
        c = np.asarray(g.coords)
        t = (c - p0) @ u
        out.append((float(t.min()), float(t.max())))
    out.sort()
    return out


def straight_run(geom, n_st: int = 41) -> dict | None:
    """Axis of a geometry read as ONE straight band (rule S), with width statistics.

    Direction u = long side of the minimum rotated rectangle of the geometry's convex hull,
    oriented to point right (or down when vertical).  ``widths`` = envelope width across u at
    ``n_st`` stations (empty stations skipped).  The axis lies at the middle of the envelope,
    taken as the median mid-point of the stations whose width is within 15 % of the median width
    (all stations when none qualifies).  Its ends are the first and last points where that line
    lies inside the geometry, spanning gaps such as openings, so a mitred end stops where the
    axis meets the mitre, as in the source model; when the line covers less than half the
    extent, the full extent along u is used.  ``jambs`` = lengths of the boundary edges that are
    perpendicular to u (within 5 degrees), at least half the rectangle's short side long and
    strictly inside the extent along u, collected only when the geometry has several pieces (the
    cut faces next to an opening).  Returns None for an empty geometry.
    """
    if geom is None or geom.is_empty:
        return None
    rect = geom.convex_hull.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    if max(l1, l2) < 1e-9:
        return None
    u = unit(e1 if l1 >= l2 else e2)
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    n = np.array([-u[1], u[0]])
    short = min(l1, l2)
    allc = np.asarray([q for pg in polys_of(geom) for q in pg.exterior.coords])
    su, sn = allc @ u, allc @ n
    s_lo, s_hi = float(su.min()), float(su.max())
    widths, mids = [], []
    for s in np.linspace(s_lo, s_hi, n_st + 2)[1:-1]:
        cc = s * u
        hit = geom.intersection(LineString([cc - 1e5 * n, cc + 1e5 * n]))
        if hit.is_empty:
            continue
        pts = np.asarray([q for g in getattr(hit, "geoms", [hit]) for q in getattr(g, "coords", [])])
        if len(pts) < 2:
            continue
        tt = pts @ n
        widths.append(float(tt.max() - tt.min()))
        mids.append(0.5 * float(tt.max() + tt.min()))
    widths, mids = np.asarray(widths), np.asarray(mids)
    w_med = float(np.median(widths)) if len(widths) else short
    near = np.abs(widths - w_med) <= max(0.15 * w_med, 0.75) if len(widths) else np.zeros(0, bool)
    m = float(np.median(mids[near])) if near.any() else 0.5 * (float(sn.min()) + float(sn.max()))
    # jamb edges (outlines split by openings only): boundary edges perpendicular to u, inside the
    # extent, at least half the rectangle's short side long
    jambs = []
    for pg in (polys_of(geom) if len(polys_of(geom)) > 1 else []):
        pg = pg.simplify(0.05)              # merge collinear edges (a jamb drawn as two edges)
        for ring in [pg.exterior] + list(pg.interiors):
            cc = np.asarray(ring.coords)[:, :2]
            for p, q in zip(cc[:-1], cc[1:]):
                d = q - p
                L = float(np.hypot(*d))
                if L < 0.5 * short or abs(float(d @ u)) / L > math.sin(math.radians(5.0)):
                    continue
                sm = 0.5 * float((p + q) @ u)
                if s_lo + 0.5 < sm < s_hi - 0.5:
                    jambs.append(L)
    p0 = m * n
    iv = _line_intervals(geom, p0, u, (s_lo, s_hi))
    if iv and (iv[-1][1] - iv[0][0]) >= 0.5 * (s_hi - s_lo):
        a_s, b_s = iv[0][0], iv[-1][1]
    else:
        a_s, b_s = s_lo, s_hi
    return {"a": (p0 + a_s * u).tolist(), "b": (p0 + b_s * u).tolist(), "u": u, "n": n, "p0": p0,
            "s_ab": (a_s, b_s), "intervals": iv,
            "width_median": w_med, "widths": widths, "jambs": jambs, "rect_short": short,
            "extent": (s_lo, s_hi), "straight": bool(w_med >= 0.8 * short)}


def paired_runs(geom, min_len: float = 2.0, ang_deg: float = 5.0) -> list[dict]:
    """Straight runs of a bent band outline by face pairing (rule P, for L-, T- or U-shaped outlines).

    Every boundary edge at least ``min_len`` long is paired with the nearest anti-parallel edge
    (within ``ang_deg``) whose projection overlaps it and whose strip between the two edges lies
    inside the geometry; the pair gives a run whose axis is the mid-line over the overlap and
    whose thickness is the edge distance.  Runs on the same line with the same thickness
    (within 1 unit) are merged; each run is then extended along its axis while the axis stays
    inside the geometry, so at an L corner it reaches the outer face.  Runs shorter than their
    own thickness are dropped, and so is a run whose axis mid-point lies inside the band of a
    longer run (a step, flange or pilaster of that run).
    """
    edges = []
    for pg in polys_of(geom):
        from shapely.geometry.polygon import orient
        pg = orient(pg, 1.0)
        for ring in [pg.exterior] + list(pg.interiors):
            c = np.asarray(ring.coords)[:, :2]
            for p, q in zip(c[:-1], c[1:]):
                d = q - p
                L = float(np.hypot(*d))
                if L >= min_len:
                    edges.append((p, q, d / L, L))
    runs = []
    cos_tol = math.cos(math.radians(ang_deg))
    for i, (p, q, u, L) in enumerate(edges):
        best = None
        for j, (p2, q2, u2, L2) in enumerate(edges):
            if i == j or float(u @ u2) > -cos_tol:
                continue
            n = np.array([-u[1], u[0]])            # interior side of a CCW exterior edge
            d = float((0.5 * (p2 + q2) - p) @ n)
            if d <= 0.5:
                continue
            s_i = (0.0, L)
            s_j = tuple(sorted((float((p2 - p) @ u), float((q2 - p) @ u))))
            lo, hi = max(s_i[0], s_j[0]), min(s_i[1], s_j[1])
            if hi - lo < min_len:
                continue
            mid = p + 0.5 * (lo + hi) * u + 0.5 * d * n
            if not geom.buffer(0.25).contains(Point(mid)):
                continue
            if best is None or d < best[0]:
                best = (d, lo, hi, n)
        if best is None:
            continue
        d, lo, hi, n = best
        a = p + lo * u + 0.5 * d * n
        b = p + hi * u + 0.5 * d * n
        runs.append({"a": a, "b": b, "t": d})
    # merge runs on one line with one thickness
    merged: list[dict] = []
    for r in sorted(runs, key=lambda r: -float(np.hypot(*(r["b"] - r["a"])))):
        u, n, L = seg_frame(r["a"], r["b"])
        for m in merged:
            if angle_between(u, m["u"]) <= ang_deg and abs(float((r["a"] - m["p0"]) @ m["n"])) <= 1.0 \
                    and abs(r["t"] - m["t"]) <= 1.0:
                s = [float((r["a"] - m["p0"]) @ m["u"]), float((r["b"] - m["p0"]) @ m["u"])]
                m["lo"], m["hi"] = min(m["lo"], *s), max(m["hi"], *s)
                break
        else:
            if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
                u, n = -u, -n
            p0 = r["a"]
            s = [0.0, float((r["b"] - p0) @ u)]
            merged.append({"p0": p0, "u": u, "n": n, "t": r["t"], "lo": min(s), "hi": max(s)})
    ext = []
    for m in merged:
        iv = _line_intervals(geom, m["p0"], m["u"], (m["lo"], m["hi"]))
        lo, hi = m["lo"], m["hi"]
        for s0, s1 in iv:
            if s0 <= lo + 0.5 <= s1 + 1e-6:
                lo = min(lo, s0)
            if s0 - 1e-6 <= hi - 0.5 <= s1:
                hi = max(hi, s1)
        if hi - lo < m["t"]:
            continue
        ext.append({"a": m["p0"] + lo * m["u"], "b": m["p0"] + hi * m["u"], "thickness": m["t"]})
    # a run whose axis mid-point lies inside a longer run's band is a step or flange of that run
    ext.sort(key=lambda r: -float(np.hypot(*(r["b"] - r["a"]))))
    out = []
    for r in ext:
        mid = Point(0.5 * (r["a"] + r["b"]))
        if any(band_polygon(q["a"], q["b"], q["thickness"]).buffer(0.5).contains(mid) for q in out):
            continue
        out.append(r)
    return [{"a": r["a"].tolist(), "b": r["b"].tolist(), "thickness": r["thickness"]} for r in out]


def union_polys(polys: Iterable[Polygon]):
    ps = [p if p.is_valid else p.buffer(0) for p in polys]
    ps = [p for p in ps if not p.is_empty]
    return unary_union(ps) if ps else None
