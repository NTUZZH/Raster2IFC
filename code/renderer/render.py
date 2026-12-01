#!/usr/bin/env python
"""Drafting-style floor-plan renderer for IFC models, with a primitive-to-GlobalId map.

Usage
-----
  render.py --ifc <file> --storey <name|index> --out <dir>
            [--section z=<m>] [--style tier0|tier1] [--reuse <map.json>]
            [--rotate auto|none] [--scale N] [--threads N]
  render.py --ifc <file> --list            (print the storeys with their indices)

The storey index counts the IfcBuildingStorey entities sorted by elevation, from 0.
``--section z=<m>`` sets the plan cut height above the storey elevation (default 1.2 m).
``--section x=<m>`` or ``y=<m>`` draws a vertical section through the whole building on
that model plane instead (section_view.py; cut polygons, storey level marks, title block;
its map.json maps (s, z) = (coordinate along the plane, height) to pixels).
``--reuse`` (alias ``--reuse-tags``) reads the map of an earlier render of the same storey and
keeps its sheet frame (scale, rotation, origin), every surviving element's tag text and tag
offset, and every room label's anchor, so a re-render after an edit changes only the
primitives of the edited elements (a new element gets the next unused number).  Always pass
it when rendering an after-state that will be diffed against a before-state.

Outputs in <dir>: sheet.svg, sheet.png (A3 landscape, 300 dpi, 4961 x 3508 px, greyscale),
map.json.  Coordinate convention (also written into map.json):
    rotated model coords  (xr, yr) = R(rotation_deg) . (x, y)
    px = px_per_m * (xr - origin_xy_m[0]),   py = px_per_m * (origin_xy_m[1] - yr)
i.e. origin_xy_m is the rotated model point that falls on pixel (0, 0), the top-left corner.
The 2x3 affine matrices model_to_px and px_to_model in map.json encode the same mapping and
are the simplest thing to use.  SVG user units are points: svg = px * 72 / 300.

Primitives in map.json (kind / part; every element-bound one carries its GlobalId and
ifc_class; points_px are image pixels):
  wall_outline / cut | below_cut | cut_fallback | curtain_cut   closed section polygon of the
      wall (holes_px for holes; drawn_lines_px = the face lines actually drawn after joins)
  column           closed section polygon (solid fill)
  door_leaf, door_swing   leaf line and 90-degree swing arc (operation, width_m, hinge_px)
  door_frame / subframe   outline of a door object that only frames another door
  window / frame | glass | subframe
  tag / box | leader      text = mark (D<storey>-nn, W<storey>-nn), offset_m, overlap flag
  room_name        text box of an IfcSpace label (text, anchor_px, anchor_m, font)
  grid / line | bubble    IfcGrid GlobalId with axis_tag
  dim / overall_horizontal | overall_vertical   globalid null, value_m, refs = extreme walls
  title_block, north_arrow, scale_bar           globalid null
  section_cut, level      (vertical sections only)

Tiers: tier0 draws cut walls, columns, doors and windows only.  tier1 (default) adds wall
hatching, room names and areas, door and window tags with leaders, grid lines and bubbles,
overall dimension strings, a title block, a north arrow and a scale bar.

Geometry: every element is meshed once with the IfcOpenShell geometry iterator (world
coordinates, metres).  Walls and columns are sectioned by intersecting their triangles with
the horizontal cut plane; the resulting segments are polygonised and kept by an even-odd
test.  A wall whose mesh does not cross the cut but sits on the storey is drawn as a thin
outline of its plan footprint (part "below_cut").  Door and window symbols are built in
the frame (u along the host wall, n across it) taken from the element's local placement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon, Circle, Arc  # noqa: E402,F401

import ifcopenshell  # noqa: E402
import ifcopenshell.geom  # noqa: E402
import ifcopenshell.util.element as uel  # noqa: E402
import ifcopenshell.util.placement as uplace  # noqa: E402
import ifcopenshell.util.unit as uunit  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import (LineString, MultiLineString, MultiPolygon, Point,  # noqa: E402
                              Polygon, box)
from shapely.ops import polygonize, unary_union  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

# ----------------------------------------------------------------------------------------
# Sheet constants (A3 landscape at 300 dpi)
# ----------------------------------------------------------------------------------------
DPI = 300
W_PX, H_PX = 4961, 3508
MM = DPI / 25.4                        # px per paper millimetre
PT_PER_MM = 72.0 / 25.4
SCALES = [20, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 1000]
# drawing frame in paper mm (border, title strip on the right)
BORDER = (20.0, 10.0, 410.0, 287.0)    # x0, y0, x1, y1
TITLE_X0 = 340.0                       # title strip from here to BORDER x1
DRAW_AREA = (24.0, 14.0, TITLE_X0 - 4.0, 283.0)
PLAN_PAD_MM = 26.0                     # room for tags, dimension strings and grid bubbles (paper mm)

# line weights in paper mm
LW = {"border": 0.7, "wall_cut": 0.50, "wall_below": 0.18, "column": 0.35, "door_leaf": 0.35,
      "door_swing": 0.13, "window": 0.18, "window_glass": 0.25, "grid": 0.13, "dim": 0.13,
      "tag": 0.18, "leader": 0.13, "hatch": 0.10, "title": 0.25}
FONT = {"room": 8.5, "area": 6.5, "tag": 6.0, "grid": 9.0, "dim": 6.5, "title": 8.0,
        "title_big": 13.0, "title_small": 6.5}

CUT_DEFAULT = 1.2
GRID_OVERRUN_MM = 12.0               # paper mm a grid line runs past the plan extents
DOUBLE_LEAF_MIN_W = 1.6             # m; an undefined door wider than this is drawn as two leaves
SUBORDINATE_OVERLAP = 0.6          # share of a door/window hull inside another one -> frame only
TAG_SIZE_MM = (7.5, 3.6)               # door tag box (w, h); window tag hexagon similar
EPS_JOIN = 0.012                       # m, tolerance for hiding wall faces at joins

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "svg.fonttype": "none",
    "hatch.linewidth": LW["hatch"] * PT_PER_MM,
    "hatch.color": "black",
    "path.simplify": False,
})


def lw(name):
    return LW[name] * PT_PER_MM


# ----------------------------------------------------------------------------------------
# Model access
# ----------------------------------------------------------------------------------------
class Model:
    """An opened IFC file with unit scale, storeys and lazily computed meshes."""

    def __init__(self, path, threads=4):
        self.path = path
        self.f = ifcopenshell.open(path)
        self.scale = uunit.calculate_unit_scale(self.f)
        self.threads = threads
        self.settings = ifcopenshell.geom.settings()
        self.settings.set("use-world-coords", True)
        self.meshes = {}               # GlobalId -> (verts Nx3, faces Mx3)

    # -- storeys ------------------------------------------------------------------------
    def storey_z(self, st):
        try:
            m = uplace.get_local_placement(st.ObjectPlacement)
            return float(m[2, 3]) * self.scale
        except Exception:
            return float(st.Elevation or 0.0) * self.scale

    def storeys(self):
        sts = list(self.f.by_type("IfcBuildingStorey"))
        sts.sort(key=lambda s: (self.storey_z(s), s.Name or ""))
        return sts

    def pick_storey(self, spec):
        sts = self.storeys()
        if re.fullmatch(r"-?\d+", spec.strip()) and not any((s.Name or "") == spec for s in sts):
            return sts[int(spec)], int(spec) % len(sts)
        for i, s in enumerate(sts):
            if (s.Name or "").strip().lower() == spec.strip().lower():
                return s, i
        for i, s in enumerate(sts):
            if spec.strip().lower() in (s.Name or "").lower():
                return s, i
        raise SystemExit(f"storey {spec!r} not found; storeys: {[s.Name for s in sts]}")

    # -- meshes -------------------------------------------------------------------------
    def mesh_all(self, products):
        todo = [p for p in products if p.GlobalId not in self.meshes]
        if not todo:
            return
        it = ifcopenshell.geom.iterator(self.settings, self.f, self.threads, include=todo)
        if it.initialize():
            while True:
                sh = it.get()
                v = np.asarray(sh.geometry.verts, dtype=float).reshape(-1, 3)
                fc = np.asarray(sh.geometry.faces, dtype=int).reshape(-1, 3)
                if len(v) and len(fc):
                    self.meshes[sh.guid] = (v, fc)
                if not it.next():
                    break
        for p in todo:                 # iterator may skip some; mark them as meshless
            self.meshes.setdefault(p.GlobalId, None)

    def mesh(self, p):
        if p.GlobalId not in self.meshes:
            try:
                sh = ifcopenshell.geom.create_shape(self.settings, p)
                v = np.asarray(sh.geometry.verts, dtype=float).reshape(-1, 3)
                fc = np.asarray(sh.geometry.faces, dtype=int).reshape(-1, 3)
                self.meshes[p.GlobalId] = (v, fc) if len(v) and len(fc) else None
            except Exception:
                self.meshes[p.GlobalId] = None
        return self.meshes[p.GlobalId]

    def placement(self, p):
        try:
            m = np.array(uplace.get_local_placement(p.ObjectPlacement), dtype=float)
            m[:3, 3] *= self.scale
            return m
        except Exception:
            return None


def storey_of(el):
    """Containment / aggregation (and door -> opening -> wall hosting) up to a storey."""
    cur = el
    for _ in range(10):
        if cur is None:
            return None
        if cur.is_a("IfcBuildingStorey"):
            return cur
        nxt = None
        try:
            nxt = uel.get_container(cur)
        except Exception:
            nxt = None
        if nxt is None:
            nxt = uel.get_aggregate(cur)
        if nxt is None:
            for r in getattr(cur, "FillsVoids", ()) or ():
                try:
                    nxt = r.RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement
                except Exception:
                    pass
        cur = nxt
    return None


def host_of(el):
    """(opening, host element) of a door or window, either may be None."""
    for r in getattr(el, "FillsVoids", ()) or ():
        op = r.RelatingOpeningElement
        for v in getattr(op, "VoidsElements", ()) or ():
            return op, v.RelatingBuildingElement
        return op, None
    return None, None


# ----------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------
def section(v, f, z):
    """Polygons of the horizontal cut of a closed mesh at height z (even-odd rule)."""
    tri = v[f]
    d = tri[:, :, 2] - z
    s = d > 0
    cnt = s.sum(1)
    m = (cnt == 1) | (cnt == 2)
    if not m.any():
        return None
    tri, d, s = tri[m], d[m], s[m]
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = tri[:, i], tri[:, j]
        da, db = d[:, i], d[:, j]
        # canonical order (lexicographic on coordinates) so shared edges give identical points
        swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1])) | \
               ((a[:, 0] == b[:, 0]) & (a[:, 1] == b[:, 1]) & (a[:, 2] > b[:, 2]))
        a2 = np.where(swap[:, None], b, a)
        b2 = np.where(swap[:, None], a, b)
        da2 = np.where(swap, db, da)
        db2 = np.where(swap, da, db)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = da2 / (da2 - db2)
        with np.errstate(invalid="ignore"):
            p = a2[:, :2] + t[:, None] * (b2[:, :2] - a2[:, :2])
        pts.append((s[:, i] != s[:, j], p))
    segs = []
    for k in range(len(tri)):
        q = [p[k] for c, p in pts if c[k]]
        if len(q) == 2 and np.hypot(*(q[0] - q[1])) > 1e-7:
            segs.append(q)
    if not segs:
        return None
    segs = np.round(np.asarray(segs), 6)
    lines = unary_union(MultiLineString([tuple(map(tuple, sg)) for sg in segs]))
    faces = list(polygonize(lines))
    if not faces:
        return None
    # even-odd: ray from a face's interior point towards +x, count crossings with the segments
    x1, y1, x2, y2 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    keep = []
    for fc in faces:
        if fc.area < 1e-6:
            continue
        p = fc.representative_point()
        px, py = p.x, p.y
        cond = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        n = int(np.count_nonzero(cond & (xi > px)))
        if n % 2 == 1:
            keep.append(fc)
    if not keep:
        return None
    u = unary_union(keep)
    return u if not u.is_empty else None


def projection(v, f):
    """Plan projection: union of all non-degenerate projected triangles."""
    tri = v[f][:, :, :2]
    a = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) -
                     (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    tri = tri[a > 1e-9]
    if len(tri) == 0:
        return None
    polys = shapely.polygons(tri)
    u = shapely.union_all(polys)
    return None if u.is_empty else u


def footprint(v, f):
    """Plan footprint from the near-horizontal triangles (floor faces of a space or wall)."""
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1)
    k = norm > 1e-12
    tri, n, norm = tri[k], n[k], norm[k]
    tri = tri[np.abs(n[:, 2]) / norm > 0.5]
    if len(tri) == 0:
        return None
    u = shapely.union_all(shapely.polygons(tri[:, :, :2]))
    u = u.buffer(0.003, join_style=2).buffer(-0.003, join_style=2)
    return None if u.is_empty else u


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]


def lines_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, LineString):
        return [g]
    out = []
    for x in getattr(g, "geoms", []):
        out += lines_of(x)
    return out


def unit2(v):
    v = np.asarray(v[:2], dtype=float)
    n = np.hypot(*v)
    return v / n if n > 1e-9 else None


# ----------------------------------------------------------------------------------------
# Sheet: transform, drawing and the primitive map
# ----------------------------------------------------------------------------------------
class Sheet:
    def __init__(self, rot_deg, scale_den, origin):
        self.rot = math.radians(rot_deg)
        self.rot_deg = rot_deg
        self.scale_den = scale_den
        self.ppm = 1000.0 / scale_den * MM
        self.origin = origin           # rotated model coords of pixel (0,0)
        c, s = math.cos(self.rot), math.sin(self.rot)
        self.R = np.array([[c, -s], [s, c]])
        k = self.ppm
        ox, oy = origin
        # px = k*(c x - s y - ox), py = k*(oy - (s x + c y))
        self.A = np.array([[k * c, -k * s, -k * ox], [-k * s, -k * c, k * oy]])
        Ainv = np.linalg.inv(np.vstack([self.A, [0, 0, 1]]))
        self.Ainv = Ainv[:2]
        self.prims = []
        self.fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W_PX)
        self.ax.set_ylim(H_PX, 0)
        self.ax.set_axis_off()
        self.renderer = self.fig.canvas.get_renderer()
        self.text_boxes = []           # shapely boxes (px) of placed text, for collisions

    # coordinates
    def to_px(self, xy):
        xy = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2]
        return xy @ self.A[:, :2].T + self.A[:, 2]

    def to_model(self, pxy):
        pxy = np.atleast_2d(np.asarray(pxy, dtype=float))
        return pxy @ self.Ainv[:, :2].T + self.Ainv[:, 2]

    def rotate(self, xy):
        return np.atleast_2d(xy)[:, :2] @ self.R.T

    # map
    def add(self, kind, gid, pts_px, cls=None, part=None, closed=False, **extra):
        rec = {"id": len(self.prims), "kind": kind, "globalid": gid,
               "points_px": [[round(float(x), 2), round(float(y), 2)] for x, y in pts_px]}
        if cls:
            rec["ifc_class"] = cls
        if part:
            rec["part"] = part
        if closed:
            rec["closed"] = True
        rec.update(extra)
        self.prims.append(rec)
        return rec

    # drawing primitives (px coordinates)
    def line(self, pts, w, style="-", dashes=None):
        pts = np.asarray(pts)
        ln, = self.ax.plot(pts[:, 0], pts[:, 1], color="black", lw=w, ls=style,
                           solid_capstyle="butt", solid_joinstyle="miter")
        if dashes:
            ln.set_dashes(dashes)
        return ln

    def poly(self, pts, w=0.0, fill=None, hatch=None, edge=True):
        p = MplPolygon(np.asarray(pts), closed=True, fill=fill is not None or hatch is not None,
                       facecolor=fill if fill else "none", edgecolor="black" if edge and w > 0 else "none",
                       lw=w, hatch=hatch, joinstyle="miter")
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size, ha="center", va="center", weight="normal", check=True):
        t = self.ax.text(x, y, s, fontsize=size, ha=ha, va=va, weight=weight, color="black",
                         linespacing=1.1, multialignment="center")
        bb = t.get_window_extent(self.renderer)
        # display coords: origin bottom-left in px at DPI; convert to image px (y down)
        b = box(bb.x0, H_PX - bb.y1, bb.x1, H_PX - bb.y0)
        return t, b

    def text_free(self, b, pad=4.0):
        bb = b.buffer(pad)
        return not any(bb.intersects(o) for o in self.text_boxes)

    def save(self, out):
        svg = os.path.join(out, "sheet.svg")
        png = os.path.join(out, "sheet.png")
        self.fig.savefig(svg, dpi=DPI, metadata={"Date": None})
        self.fig.savefig(png, dpi=DPI)
        plt.close(self.fig)
        from PIL import Image
        im = Image.open(png).convert("L")
        im.save(png, optimize=True, dpi=(DPI, DPI))
        return im.size


def box_pts(b):
    x0, y0, x1, y1 = b.bounds
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ----------------------------------------------------------------------------------------
# Plan content
# ----------------------------------------------------------------------------------------
def dominant_rotation(polys):
    """Angle (deg) that turns the length-weighted dominant wall direction to horizontal.

    Edge directions are folded to [0, 90); the peak of a 0.5-degree histogram is refined by
    the length-weighted mean of the edges within 2 degrees of it.
    """
    ang, L = [], []
    for p in polys:
        xy = np.asarray(p.exterior.coords)
        d = np.diff(xy, axis=0)
        ang.append(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0)
        L.append(np.hypot(d[:, 0], d[:, 1]))
    if not ang:
        return 0.0
    ang, L = np.concatenate(ang), np.concatenate(L)
    h, edges = np.histogram(ang, bins=180, range=(0, 90), weights=L)
    hs = h + np.roll(h, 1) + np.roll(h, -1)
    peak = (edges[int(np.argmax(hs))] + 0.25)
    dlt = (ang - peak + 45.0) % 90.0 - 45.0
    k = np.abs(dlt) < 2.0
    theta = peak + float(np.sum(dlt[k] * L[k]) / max(np.sum(L[k]), 1e-9))
    theta = theta % 90.0
    return -theta if theta < 45.0 else 90.0 - theta


def collect(model, st, cut_rel):
    """Select and mesh the storey's elements; return the plan geometry in model coords."""
    f = model.f
    sts = model.storeys()
    z0 = model.storey_z(st)
    above = [model.storey_z(s) for s in sts if model.storey_z(s) > z0 + 0.5]
    z1 = min(above) if above else z0 + 4.0
    zc = z0 + cut_rel + 1.37e-4        # tiny offset keeps vertices off the plane

    walls = list(f.by_type("IfcWall"))
    cws = list(f.by_type("IfcCurtainWall"))
    cols = list(f.by_type("IfcColumn"))
    doors = list(f.by_type("IfcDoor"))
    wins = list(f.by_type("IfcWindow"))
    spaces = list(f.by_type("IfcSpace"))
    def start_z(e):
        P = model.placement(e)
        return float(P[2, 3]) if P is not None else -1e9
    cws = [cw for cw in cws if start_z(cw) < zc]   # their parts are many; skip those above the cut
    cw_parts = {}
    for cw in cws:
        parts = []
        for r in getattr(cw, "IsDecomposedBy", ()) or ():
            parts += [p for p in r.RelatedObjects if p.is_a("IfcProduct")]
        cw_parts[cw.GlobalId] = parts
    allparts = [p for ps in cw_parts.values() for p in ps]
    model.mesh_all(walls + cws + cols + doors + wins + spaces + allparts)

    st_gid = st.GlobalId
    contained = {}
    for e in walls + cws + cols + doors + wins + spaces:
        s = storey_of(e)
        contained[e.GlobalId] = s.GlobalId if s is not None else None

    def zr(m):
        return float(m[0][:, 2].min()), float(m[0][:, 2].max())

    skipped = []
    out = {"z0": z0, "z1": z1, "zc": zc, "walls": [], "cols": [], "doors": [], "wins": [],
           "spaces": [], "skipped": skipped}

    # walls (and curtain walls through their parts)
    for w in walls + cws:
        meshes = [model.meshes.get(w.GlobalId)]
        if w.is_a("IfcCurtainWall") or meshes[0] is None:
            meshes += [model.meshes.get(p.GlobalId) for p in cw_parts.get(w.GlobalId, [])]
        meshes = [m for m in meshes if m is not None]
        if not meshes:
            if contained.get(w.GlobalId) == st_gid:
                skipped.append({"globalid": w.GlobalId, "class": w.is_a(), "reason": "no_geometry"})
            continue
        lo = min(zr(m)[0] for m in meshes)
        hi = max(zr(m)[1] for m in meshes)
        if lo < zc < hi:
            g = unary_union([x for m in meshes for x in [section(*m, zc)] if x is not None])
            if g is None or g.is_empty:
                g = unary_union([x for m in meshes for x in [footprint(*m)] if x is not None])
                part = "cut_fallback"
            else:
                part = "cut"
            if g is None or g.is_empty:
                skipped.append({"globalid": w.GlobalId, "class": w.is_a(), "reason": "empty_section"})
                continue
            out["walls"].append({"el": w, "geom": g, "part": part, "curtain": w.is_a("IfcCurtainWall")})
        elif contained.get(w.GlobalId) == st_gid and hi <= zc and hi > z0 - 0.05:
            g = unary_union([x for m in meshes for x in [footprint(*m)] if x is not None])
            if g is not None and not g.is_empty:
                out["walls"].append({"el": w, "geom": g, "part": "below_cut",
                                     "curtain": w.is_a("IfcCurtainWall")})
        elif contained.get(w.GlobalId) == st_gid:
            skipped.append({"globalid": w.GlobalId, "class": w.is_a(), "reason": "above_cut"})

    for c in cols:
        m = model.meshes.get(c.GlobalId)
        if m is None:
            continue
        lo, hi = zr(m)
        if lo < zc < hi:
            g = section(*m, zc)
            if g is not None:
                out["cols"].append({"el": c, "geom": g})

    for d in doors:
        m = model.meshes.get(d.GlobalId)
        if m is None:
            if contained.get(d.GlobalId) == st_gid:
                skipped.append({"globalid": d.GlobalId, "class": "IfcDoor", "reason": "no_geometry"})
            continue
        lo, hi = zr(m)
        if (lo < zc < hi) or (contained.get(d.GlobalId) == st_gid and z0 - 0.5 <= lo < z1):
            out["doors"].append({"el": d, "mesh": m})
    for w in wins:
        m = model.meshes.get(w.GlobalId)
        if m is None:
            if contained.get(w.GlobalId) == st_gid:
                skipped.append({"globalid": w.GlobalId, "class": "IfcWindow", "reason": "no_geometry"})
            continue
        lo, hi = zr(m)
        if (lo < z1 - 0.3 and hi > z0 + 0.3) or contained.get(w.GlobalId) == st_gid:
            if lo >= z1 - 0.3 and contained.get(w.GlobalId) != st_gid:
                continue
            out["wins"].append({"el": w, "mesh": m})

    # spaces: contained in the storey; drop containers (a space covering >= 2 others)
    sp = []
    for s in spaces:
        if contained.get(s.GlobalId) != st_gid:
            continue
        m = model.meshes.get(s.GlobalId)
        if m is None:
            skipped.append({"globalid": s.GlobalId, "class": "IfcSpace", "reason": "no_geometry"})
            continue
        g = footprint(*m)
        if g is None or g.area < 0.5:
            skipped.append({"globalid": s.GlobalId, "class": "IfcSpace", "reason": "degenerate_footprint"})
            continue
        sp.append({"el": s, "geom": g})
    if sp:
        tree = STRtree([s["geom"] for s in sp])
        for i, s in enumerate(sp):
            inside = 0
            for j in tree.query(s["geom"]):
                if j != i and sp[j]["geom"].area < s["geom"].area and \
                        s["geom"].intersection(sp[j]["geom"]).area > 0.5 * sp[j]["geom"].area:
                    inside += 1
            s["container"] = inside >= 2
        for s in sp:
            if s["container"]:
                skipped.append({"globalid": s["el"].GlobalId, "class": "IfcSpace", "reason": "container_space"})
            else:
                out["spaces"].append(s)
    return out


def opening_frame(model, el, mesh, wall_geoms):
    """Frame of a door or window in plan: u along the wall, n across it, extents in (u, n)."""
    P = model.placement(el)
    op, host = host_of(el)
    u = None
    if P is not None:
        u = unit2(P[:3, 0])
    if u is None and host is not None:
        Ph = model.placement(host)
        if Ph is not None:
            u = unit2(Ph[:3, 0])
    if u is None:
        u = np.array([1.0, 0.0])
    n = np.array([-u[1], u[0]])
    v = mesh[0][:, :2]
    pu, pn = v @ u, v @ n
    a, b = float(pu.min()), float(pu.max())
    c, d = float(pn.min()), float(pn.max())
    # wall faces next to the opening: section of the host wall in two strips beyond the jambs
    face = None
    if host is not None and host.GlobalId in wall_geoms:
        g = wall_geoms[host.GlobalId]
        mid_n = 0.5 * (c + d)
        strips = []
        for lo, hi in ((a - 0.35, a + 0.02), (b - 0.02, b + 0.35)):
            corners = [lo * u + (mid_n - 1.5) * n, hi * u + (mid_n - 1.5) * n,
                       hi * u + (mid_n + 1.5) * n, lo * u + (mid_n + 1.5) * n]
            strips.append(Polygon(corners))
        hit = g.intersection(unary_union(strips))
        if not hit.is_empty:
            hn = np.asarray([pt for pg in polys_of(hit) for pt in pg.exterior.coords]) @ n \
                if polys_of(hit) else None
            if hn is not None and len(hn):
                face = (float(hn.min()), float(hn.max()))
    if face is None and op is not None:
        mo = model.mesh(op)
        if mo is not None:
            on = mo[0][:, :2] @ n
            face = (max(float(on.min()), c - 0.6), min(float(on.max()), d + 0.6))
    if face is None or face[1] - face[0] < 0.02:
        face = (c, d)
    sign = 1.0
    if P is not None:
        y = unit2(P[:3, 1])
        if y is not None and float(y @ n) < 0:
            sign = -1.0
    return {"u": u, "n": n, "a": a, "b": b, "c": face[0], "d": face[1], "ysign": sign, "body_n": (c, d),
            "host": host.GlobalId if host is not None else None,
            "opening": op.GlobalId if op is not None else None}


def door_operation(d):
    """OperationType of the door or its type; when undefined, a guess from the name
    (sliding / double in English, Dutch, German), marked with a trailing '?'."""
    op = getattr(d, "OperationType", None)
    if not op or op in ("NOTDEFINED", "USERDEFINED"):
        t = uel.get_type(d)
        op = getattr(t, "OperationType", None) if t is not None else op
    op = op or "NOTDEFINED"
    if op in ("NOTDEFINED", "USERDEFINED"):
        nm = ((d.Name or "") + " " + (getattr(d, "ObjectType", None) or "")).lower()
        if re.search(r"slid|schuif|schiebe", nm):
            op = "SLIDING_TO_LEFT?" if not re.search(r"double|dbl|dubbel|center|centre", nm) else "DOUBLE_DOOR_SLIDING?"
        elif re.search(r"double|dbl|dubbel|doppel", nm):
            op = "DOUBLE_DOOR_SINGLE_SWING?"
    return op


def door_symbol(model, d, fr, scale_unit):
    """Leaves and swing arcs of a door, as model-coordinate polylines."""
    u, n = fr["u"], fr["n"]
    W = getattr(d, "OverallWidth", None)
    W = float(W) * scale_unit if W else None
    a, b = fr["a"], fr["b"]
    if not W or W > (b - a) + 0.05 or W < 0.3 * (b - a):
        W = b - a
    mid = 0.5 * (a + b)
    a2, b2 = mid - W / 2, mid + W / 2
    op = door_operation(d)
    s = fr["ysign"]                    # swing towards local +y
    nf = fr["d"] if s > 0 else fr["c"]
    hinge_left = "RIGHT" not in op     # IFC: LEFT = hinges on -x side seen along +y
    xsign = 1.0
    P = model.placement(d)
    if P is not None:
        xs = unit2(P[:3, 0])
        if xs is not None and float(xs @ u) < 0:
            xsign = -1.0
    double = op.startswith("DOUBLE_DOOR") or \
        (op in ("NOTDEFINED", "USERDEFINED") and W > DOUBLE_LEAF_MIN_W)
    if double:
        leaves = [(a2, +1, W / 2), (b2, -1, W / 2)]
    else:
        left_is_a = (xsign > 0)
        h = a2 if (hinge_left == left_is_a) else b2
        leaves = [(h, +1 if h == a2 else -1, W)]
    sliding = "SLIDING" in op or "FOLDING" in op
    out = []
    for hu, dirn, w in leaves:
        H = hu * u + nf * n
        if sliding:                    # leaf drawn in the door body's mid-plane
            Hm = hu * u + 0.5 * sum(fr["body_n"]) * n
            leaf = [Hm, Hm + (dirn * w) * u]
            out.append(("leaf", np.array(leaf), hu, w))
            continue
        tip = H + s * w * n
        out.append(("leaf", np.array([H, tip]), hu, w))
        # arc from the open tip to the closed position
        t = np.linspace(0, math.pi / 2, 24)
        arc = [H + w * (math.cos(tt) * s * n + math.sin(tt) * dirn * u) for tt in t]
        out.append(("swing", np.array(arc), hu, w))
    return out, op, W, nf


def wall_visible_lines(walls, scale_den, step=0.02, probe=0.015):
    """Per wall: boundary pieces not hidden by adjacent walls, in model coords.

    The boundary is cut into pieces of at most ``step`` metres.  A piece is hidden when the
    point just outside it (``probe`` metres along the outward normal) lies inside another
    cut wall: that piece separates two walls, as at a T-joint, a corner overlap or two
    collinear walls meeting end to end.  The cut walls then read as one continuous poche,
    as in a drafted plan, while every face that borders a room stays drawn.
    """
    from shapely.geometry.polygon import orient
    geoms = [w["geom"] for w in walls]
    tree = STRtree(geoms)
    res = []
    for i, w in enumerate(walls):
        g = w["geom"]
        if w["part"] == "below_cut":
            res.append(lines_of(g.boundary))
            continue
        others = [geoms[j] for j in tree.query(g.buffer(probe * 3))
                  if j != i and walls[j]["part"] != "below_cut"]
        ou = unary_union(others) if others else None
        pieces = []
        for pg in polys_of(g):
            pg = orient(pg, 1.0)
            for ring in [pg.exterior] + list(pg.interiors):
                xy = np.asarray(ring.coords)[:, :2]
                pts = [xy[0]]
                for p, q in zip(xy[:-1], xy[1:]):
                    L = float(np.hypot(*(q - p)))
                    k = max(1, int(math.ceil(L / step)))
                    for t in range(1, k + 1):
                        pts.append(p + (q - p) * t / k)
                pts = np.asarray(pts)
                d = np.diff(pts, axis=0)
                L = np.hypot(d[:, 0], d[:, 1])
                ok = L > 1e-9
                if ou is None:
                    hid = np.zeros(len(d), bool)
                else:
                    nrm = np.zeros_like(d)
                    nrm[ok] = np.c_[d[ok, 1], -d[ok, 0]] / L[ok, None]   # outward for CCW
                    mid = 0.5 * (pts[:-1] + pts[1:]) + probe * nrm
                    hid = shapely.contains_xy(ou, mid[:, 0], mid[:, 1])
                # runs of visible pieces -> polylines (ring may wrap around)
                vis = ~hid & ok
                if vis.all():
                    pieces.append(LineString(pts))
                    continue
                start = int(np.argmin(vis)) if not vis.all() else 0   # first hidden index
                order = np.r_[np.arange(start, len(d)), np.arange(0, start)]
                run = []
                for k in order:
                    if vis[k]:
                        if not run:
                            run = [pts[k]]
                        run.append(pts[k + 1])
                    elif run:
                        pieces.append(LineString(run))
                        run = []
                if run:
                    pieces.append(LineString(run))
        out = []
        for ln in pieces:
            if ln.length <= 0.005:
                continue
            out.append(ln.simplify(1e-4))
        res.append(out)
    return res


# ----------------------------------------------------------------------------------------
# The render
# ----------------------------------------------------------------------------------------
def load_reuse(path):
    """Frame, tag texts/offsets and room-label anchors of an earlier render (see --reuse)."""
    if not path:
        return None
    m = json.load(open(path))
    tags, rooms, status = {}, {}, {}
    for p in m["primitives"]:
        if p["kind"] in ("door_leaf", "door_frame", "window") and p.get("globalid"):
            status[p["globalid"]] = p.get("part") == "subframe"
        if p["kind"] == "tag" and p.get("part") == "box":
            tags[p["globalid"]] = {"text": p["text"], "offset_m": p.get("offset_m")}
        elif p["kind"] == "room_name":
            rooms[p["globalid"]] = {"anchor_m": p.get("anchor_m"), "font": p.get("font")}
    return {"sheet": m["sheet"], "tags": tags, "rooms": rooms, "subframe": status}


def subordinates(items, reach=0.10, keep=None):
    """GlobalIds of doors/windows whose plan hull lies mostly (SUBORDINATE_OVERLAP) within
    ``reach`` metres of another one of the same class: sub-frames such as ArchiCAD
    'stelkozijn' objects beside the real door or window.  An element that fills an opening and carries an OverallWidth is always a real
    door or window (stacked windows stay separate); the others found inside one are drawn
    as frames only, untagged.
    With ``keep`` (from --reuse) every known element keeps its earlier status."""
    rows = []
    for e in items:
        h = shapely.MultiPoint(e["mesh"][0][:, :2]).convex_hull
        el = e["el"]
        hosted = bool(getattr(el, "FillsVoids", None))
        w = getattr(el, "OverallWidth", None)
        zr = (float(e["mesh"][0][:, 2].min()), float(e["mesh"][0][:, 2].max()))
        rows.append(((0 if hosted else 1), (0 if w else 1), -h.area, el.GlobalId, h, zr, hosted and bool(w)))
    rows.sort(key=lambda t: t[:4])

    prim, sub = [], set()
    keep = keep or {}
    for r in rows:
        if r[3] in keep:
            (sub.add(r[3]) if keep[r[3]] else prim.append(r))
    for r in rows:
        gid, h, zr = r[3], r[4], r[5]
        if gid in keep:
            continue
        if not r[6] and h.area > 1e-6 and any(h.intersection(p[4].buffer(reach)).area > SUBORDINATE_OVERLAP * h.area
                                              for p in prim if p[4].distance(h) < reach):
            sub.add(gid)
        else:
            prim.append(r)
    return sub


def render(args):
    t0 = time.time()
    model = Model(args.ifc, threads=args.threads)
    st, st_idx = model.pick_storey(args.storey)
    cut_rel = CUT_DEFAULT
    if args.section:
        mm = re.fullmatch(r"\s*([xyz])\s*=\s*([-\d.]+)\s*", args.section)
        if not mm:
            raise SystemExit("--section takes z=<m> (plan cut height), x=<m> or y=<m> (vertical section)")
        if mm.group(1) in "xy":
            import section_view
            return section_view.render_section(args, mm.group(1), float(mm.group(2)))
        cut_rel = float(mm.group(2))
    tier1 = args.style != "tier0"
    reuse = load_reuse(args.reuse)
    geo = collect(model, st, cut_rel)
    t_geom = time.time() - t0
    walls, cols, doors, wins, spaces = geo["walls"], geo["cols"], geo["doors"], geo["wins"], geo["spaces"]

    # rotation, extents and scale (or the frame of the earlier render) -------------------
    allg = [w["geom"] for w in walls] + [c["geom"] for c in cols] + [s["geom"] for s in spaces]
    for e in doors + wins:
        allg.append(shapely.MultiPoint(e["mesh"][0][:, :2]).convex_hull)
    if not allg:
        raise SystemExit(f"storey {st.Name!r} has nothing to draw at cut {cut_rel} m")
    U = unary_union(allg)
    if reuse:
        rs = reuse["sheet"]
        rot, scale_den, origin = rs["rotation_deg"], rs["scale_denominator"], tuple(rs["origin_xy_m"])
    else:
        cut_polys = [p for w in walls if w["part"] != "below_cut" for p in polys_of(w["geom"])]
        rot = dominant_rotation(cut_polys) if (args.rotate == "auto" and cut_polys) else 0.0
        rot = 0.0 if abs(rot) < 1.0 else round(rot, 3)
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    R = np.array([[c, -s_], [s_, c]])
    hull = np.asarray(U.convex_hull.exterior.coords if U.convex_hull.geom_type == "Polygon"
                      else U.envelope.exterior.coords)
    hr = hull[:, :2] @ R.T
    xmin, ymin = hr.min(0)
    xmax, ymax = hr.max(0)
    if not reuse:
        ext_w, ext_h = xmax - xmin, ymax - ymin
        aw = DRAW_AREA[2] - DRAW_AREA[0] - 2 * PLAN_PAD_MM
        ah = DRAW_AREA[3] - DRAW_AREA[1] - 2 * PLAN_PAD_MM
        scale_den = next((sd for sd in SCALES if ext_w * 1000 / sd <= aw and ext_h * 1000 / sd <= ah),
                         SCALES[-1])
        if args.scale:
            scale_den = args.scale
        ppm0 = 1000.0 / scale_den * MM
        cx_px = (DRAW_AREA[0] + DRAW_AREA[2]) / 2 * MM
        cy_px = (DRAW_AREA[1] + DRAW_AREA[3]) / 2 * MM
        cxm, cym = (xmin + xmax) / 2, (ymin + ymax) / 2
        # origin rounded to the millimetre so the numbers in map.json are readable
        origin = (round(cxm - cx_px / ppm0, 3), round(cym + cy_px / ppm0, 3))
    sh = Sheet(rot, scale_den, origin)
    ppm = sh.ppm
    T = sh.to_px
    rtags = reuse["tags"] if reuse else {}
    rrooms = reuse["rooms"] if reuse else {}
    scale_unit = model.scale
    stats = {"walls_cut": 0, "walls_below_cut": 0, "curtain_walls": 0, "columns": 0, "doors": 0,
             "door_subframes": 0, "windows": 0, "window_subframes": 0, "spaces_labelled": 0,
             "spaces_label_outside_room": 0, "spaces_dropped_label": 0, "tags": 0,
             "tags_overlapping": 0, "grids_axes": 0}

    # walls ------------------------------------------------------------------------------
    vis = wall_visible_lines(walls, scale_den) if walls else []
    wall_geoms = {w["el"].GlobalId: w["geom"] for w in walls}
    for w, vlines in zip(walls, vis):
        el = w["el"]
        below = w["part"] == "below_cut"
        for pg in polys_of(w["geom"]):
            ring = T(np.asarray(pg.exterior.coords))
            holes = [T(np.asarray(h.coords)).round(2).tolist() for h in pg.interiors]
            if not below:
                if tier1 and not w["curtain"]:
                    sh.poly(ring, w=0, fill="white", hatch="//////" if scale_den <= 100 else "////////")
                elif w["curtain"]:
                    sh.poly(ring, w=0, fill="white")
            drawn = []
            for ln in vlines:
                if ln.distance(pg) < 1e-6:
                    pts = T(np.asarray(ln.coords))
                    sh.line(pts, lw("wall_below" if below else ("window" if w["curtain"] else "wall_cut")))
                    drawn.append(pts.round(2).tolist())
            sh.add("wall_outline", el.GlobalId, ring[:-1], cls=el.is_a(),
                   part=("curtain_" if w["curtain"] else "") + w["part"], closed=True,
                   holes_px=holes, drawn_lines_px=drawn)
        stats["walls_below_cut" if below else "walls_cut"] += 1
        stats["curtain_walls"] += int(w["curtain"])

    for col in cols:
        el = col["el"]
        for pg in polys_of(col["geom"]):
            ring = T(np.asarray(pg.exterior.coords))
            sh.poly(ring, w=lw("column"), fill="0.15")
            sh.add("column", el.GlobalId, ring[:-1], cls=el.is_a(), closed=True)
        stats["columns"] += 1

    # doors ------------------------------------------------------------------------------
    anchors = {}                       # gid -> (anchor model xy, outward unit vector, class, u)
    obstacles = []                     # px polygons of door symbols, for label placement
    subd = subordinates(doors, keep=reuse["subframe"] if reuse else None)
    for dd in doors:
        el = dd["el"]
        if el.GlobalId in subd:
            h = shapely.MultiPoint(dd["mesh"][0][:, :2]).convex_hull
            if h.geom_type == "Polygon":
                p = T(np.asarray(h.exterior.coords))
                sh.line(p, lw("window"))
                sh.add("door_frame", el.GlobalId, p[:-1], cls="IfcDoor", part="subframe", closed=True)
            stats["door_subframes"] += 1
            continue
        fr = opening_frame(model, el, dd["mesh"], wall_geoms)
        parts, op, W, nf = door_symbol(model, el, fr, scale_unit)
        allp = []
        for kind, pts, hu, w in parts:
            p = T(pts)
            allp.append(p)
            sh.line(p, lw("door_leaf" if kind == "leaf" else "door_swing"))
            sh.add("door_" + kind, el.GlobalId, p, cls="IfcDoor", operation=op,
                   width_m=round(w, 3), hinge_px=[round(float(x), 2) for x in T(fr["u"] * hu + fr["n"] * nf)[0]])
        obstacles.append(shapely.MultiPoint(np.vstack(allp)).convex_hull)
        mid = 0.5 * (fr["a"] + fr["b"]) * fr["u"] + 0.5 * (fr["c"] + fr["d"]) * fr["n"]
        anchors[el.GlobalId] = (mid, -fr["ysign"] * fr["n"], "IfcDoor", fr["u"])
        stats["doors"] += 1

    # windows ----------------------------------------------------------------------------
    subw = subordinates(wins, keep=reuse["subframe"] if reuse else None)
    for ww in wins:
        el = ww["el"]
        fr = opening_frame(model, el, ww["mesh"], wall_geoms)
        u, n, a, b, c_, d_ = fr["u"], fr["n"], fr["a"], fr["b"], fr["c"], fr["d"]
        rect = np.array([a * u + c_ * n, b * u + c_ * n, b * u + d_ * n, a * u + d_ * n])
        pr = T(rect)
        if el.GlobalId in subw:
            sh.line(np.vstack([pr, pr[:1]]), lw("window"))
            sh.add("window", el.GlobalId, pr, cls="IfcWindow", part="subframe", closed=True)
            stats["window_subframes"] += 1
            continue
        sh.poly(pr, w=0, fill="white")
        sh.line(np.vstack([pr, pr[:1]]), lw("window"))
        sh.add("window", el.GlobalId, pr, cls="IfcWindow", part="frame", closed=True)
        mn = 0.5 * (c_ + d_)
        gap = max(0.2 * (d_ - c_), 0.012)
        for k, off in enumerate((-gap / 2, gap / 2)):
            g = T(np.array([a * u + (mn + off) * n, b * u + (mn + off) * n]))
            sh.line(g, lw("window_glass") if k == 0 else lw("window"))
            sh.add("window", el.GlobalId, g, cls="IfcWindow", part="glass")
        mid = 0.5 * (a + b) * u + mn * n
        anchors[el.GlobalId] = (mid, n, "IfcWindow", u)
        stats["windows"] += 1

    # pixel geometry for label collision tests
    wall_px = unary_union([Polygon(T(np.asarray(pg.exterior.coords)))
                           for w in walls if w["part"] != "below_cut" for pg in polys_of(w["geom"])]
                          + [Polygon(T(np.asarray(pg.exterior.coords)))
                             for c in cols for pg in polys_of(c["geom"])]) if walls else Polygon()
    door_px = unary_union(obstacles) if obstacles else Polygon()
    blocked = unary_union([wall_px, door_px])
    centre_xy = np.asarray(U.centroid.coords[0])

    if tier1:
        # room names -----------------------------------------------------------------------
        for s in sorted(spaces, key=lambda s: (-s["geom"].area, s["el"].GlobalId)):
            place_room_label(sh, s, blocked, rrooms.get(s["el"].GlobalId), stats)

        # tags ---------------------------------------------------------------------------
        def spatial_key(g):
            p = sh.rotate(anchors[g][0])[0]
            return (round(-p[1] / 3.0), p[0], g)
        for cls, prefix in (("IfcDoor", "D"), ("IfcWindow", "W")):
            gids = sorted([g for g in anchors if anchors[g][2] == cls], key=spatial_key)
            used = set()
            for g in gids:
                if g in rtags:
                    mm_ = re.match(rf"{prefix}{st_idx}-(\d+)$", rtags[g]["text"])
                    if mm_:
                        used.add(int(mm_.group(1)))
            if reuse:                  # never re-issue a number an earlier sheet used
                for t in rtags.values():
                    mm_ = re.match(rf"{prefix}{st_idx}-(\d+)$", t["text"])
                    if mm_:
                        used.add(int(mm_.group(1)))
            nxt = 1
            for g in gids:
                el = model.f.by_guid(g)
                tagattr = (getattr(el, "Tag", None) or "").strip()
                if g in rtags:
                    text = rtags[g]["text"]
                elif re.fullmatch(r"[A-Za-z]{1,2}[-.]?\d{1,3}[A-Za-z]?", tagattr):
                    text = tagattr
                else:
                    while nxt in used:
                        nxt += 1
                    text = f"{prefix}{st_idx}-{nxt:02d}"
                    used.add(nxt)
                place_tag(sh, g, text, anchors[g], cls, blocked, rtags.get(g), stats, centre_xy)

        # grids ------------------------------------------------------------------------------
        draw_grids(sh, model, st, (xmin, ymin, xmax, ymax), R, stats)

        # overall dimensions ---------------------------------------------------------------
        draw_dims(sh, walls, R, stats)

        # title block --------------------------------------------------------------------
        draw_title(sh, model, st, st_idx, scale_den, geo["z0"], cut_rel, rot, args)
    else:
        sh.line(np.array([[BORDER[0], BORDER[1]], [BORDER[2], BORDER[1]], [BORDER[2], BORDER[3]],
                          [BORDER[0], BORDER[3]], [BORDER[0], BORDER[1]]]) * MM, lw("border"))

    t_draw = time.time() - t0 - t_geom
    os.makedirs(args.out, exist_ok=True)
    size = sh.save(args.out)
    t_total = time.time() - t0

    sha = hashlib.sha1(open(args.ifc, "rb").read()).hexdigest()
    meta = {"sheet": {
        "storey": st.Name, "storey_globalid": st.GlobalId, "storey_index": st_idx,
        "storey_elevation_m": round(geo["z0"], 4), "cut_height_m": cut_rel,
        "cut_z_m": round(geo["z0"] + cut_rel, 4), "scale": f"1:{scale_den}", "scale_denominator": scale_den,
        "origin_xy_m": list(origin), "px_per_m": round(ppm, 6), "rotation_deg": rot,
        "model_to_px": np.round(sh.A, 9).tolist(), "px_to_model": np.round(sh.Ainv, 9).tolist(),
        "transform": "xr,yr = R(rotation_deg)*(x,y); px = px_per_m*(xr-origin_xy_m[0]); "
                     "py = px_per_m*(origin_xy_m[1]-yr)",
        "image_size_px": list(size), "dpi": DPI, "paper": "A3 landscape", "svg_units_per_px": 72 / DPI,
        "style": args.style, "ifc": os.path.abspath(args.ifc), "ifc_sha1": sha, "schema": model.f.schema,
        "frame_reused_from": os.path.abspath(args.reuse) if args.reuse else None, "units": "m"},
        "stats": stats, "skipped": geo["skipped"],
        "timing_s": {"geometry": round(t_geom, 2), "drawing": round(t_draw, 2), "total": round(t_total, 2)},
        "primitives": sh.prims}
    json.dump(meta, open(os.path.join(args.out, "map.json"), "w"), indent=1)
    print(json.dumps({"out": args.out, "storey": st.Name, "scale": f"1:{scale_den}", "rotation": rot,
                      "primitives": len(sh.prims), "stats": stats, "skipped": len(geo["skipped"]),
                      "seconds": round(t_total, 1)}))


def wrap_label(label, width=13):
    """Break a long room name into at most two lines at a space, '+', '-' or '/' near the middle."""
    if len(label) <= width:
        return label
    mid = len(label) // 2
    cuts = [i for i, ch in enumerate(label) if ch in " +-/"]
    if not cuts:
        return label
    cut = min(cuts, key=lambda i: abs(i - mid))
    if label[cut] == " ":
        return label[:cut] + "\n" + label[cut + 1:]
    return label[:cut + 1] + "\n" + label[cut + 1:]


def place_room_label(sh, s, blocked, prev, stats):
    """Room name and area at the room's pole of inaccessibility, or the nearest free spot."""
    el = s["el"]
    T = sh.to_px
    long_ = (getattr(el, "LongName", None) or "").strip()
    name = long_ or (el.Name or "").strip()
    num = (el.Name or "").strip() if long_ else ""
    if num and (len(num) > 8 or num == name):
        num = ""
    area = qto_area(el) or s["geom"].area
    label = wrap_label(name[:28] if name else "ROOM")
    sub = (f"{num}  " if num else "") + f"{area:.1f} m²"
    pgs = polys_of(s["geom"])
    if not pgs:
        return
    pg = max(pgs, key=lambda p: p.area)
    gpx = Polygon(T(np.asarray(pg.exterior.coords)), [T(np.asarray(h.coords)) for h in pg.interiors])
    if not gpx.is_valid:
        gpx = gpx.buffer(0)
        if gpx.geom_type == "MultiPolygon":
            gpx = max(gpx.geoms, key=lambda g: g.area)
    try:
        pole = shapely.ops.polylabel(gpx, tolerance=5.0)
    except Exception:
        pole = gpx.representative_point()
    # candidate anchors: earlier anchor, the pole, then grid points inside the room by distance
    cands = []
    if prev and prev.get("anchor_m"):
        cands.append(np.asarray(T(np.asarray(prev["anchor_m"]))[0]))
    cands.append(np.array([pole.x, pole.y]))
    x0, y0, x1, y1 = gpx.bounds
    step = max(min(x1 - x0, y1 - y0) / 6.0, 15.0)
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    g = np.c_[gx.ravel(), gy.ravel()]
    if len(g):
        g = g[shapely.contains_xy(gpx, g[:, 0], g[:, 1])]
        g = g[np.argsort(np.hypot(g[:, 0] - pole.x, g[:, 1] - pole.y))][:40]
        cands += list(g)
    sizes = ((FONT["room"], FONT["area"]), (7.0, 5.5), (6.0, 5.0), (5.0, 4.5))
    if prev and prev.get("font"):
        sizes = (tuple(prev["font"]),) + sizes
    inside = gpx.buffer(2.0)

    def boxes(x, y, f1, f2):
        t1, b1 = sh.text(x, y, label, f1, va="bottom")
        t2, b2 = sh.text(x, y + 0.6 * MM, sub, f2, va="top")
        return t1, t2, b1.union(b2).envelope
    best = None
    for f1, f2 in sizes:
        for k, (x, y) in enumerate(cands):
            t1, t2, bb = boxes(x, y, f1, f2)
            ok_in = inside.contains(bb)
            ok_free = sh.text_free(bb, pad=2.0) and not bb.intersects(blocked)
            if ok_in and ok_free:
                best = (x, y, f1, f2, t1, t2, bb, True)
                break
            t1.remove()
            t2.remove()
        if best:
            break
    if best is None:
        # last resort: smallest size at the pole if it does not collide with other text
        f1, f2 = sizes[-1]
        t1, t2, bb = boxes(pole.x, pole.y, f1, f2)
        if sh.text_free(bb, pad=1.0):
            best = (pole.x, pole.y, f1, f2, t1, t2, bb, False)
        else:
            t1.remove()
            t2.remove()
            stats["spaces_dropped_label"] += 1
            return
    x, y, f1, f2, t1, t2, bb, fits = best
    sh.text_boxes.append(bb)
    am = sh.to_model([[x, y]])[0]
    sh.add("room_name", el.GlobalId, box_pts(bb), cls="IfcSpace", closed=True,
           text=f"{label.replace(chr(10), ' ')} | {sub}", anchor_px=[round(float(x), 2), round(float(y), 2)],
           anchor_m=[round(float(am[0]), 4), round(float(am[1]), 4)], font=[f1, f2], fits_room=bool(fits))
    stats["spaces_labelled"] += 1
    stats["spaces_label_outside_room"] += int(not fits)


def qto_area(sp):
    try:
        ps = uel.get_psets(sp)
    except Exception:
        return None
    for key in ("NetFloorArea", "GrossFloorArea", "NetArea", "Area"):
        for props in ps.values():
            v = props.get(key)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
    return None


def place_tag(sh, gid, text, anchor, cls, blocked, prev, stats, centre_xy):
    """A tag box (door: rectangle, window: hexagon) with a leader to the element centre.

    Candidate positions run outward from the element on both sides of the wall and slide
    along it; the first one clear of walls, door symbols and other text wins.  With --reuse
    the earlier offset is kept unconditionally so unedited tags do not move.
    """
    mid, outward, _, u = anchor
    if cls == "IfcWindow" and float((mid - centre_xy) @ outward) < 0:
        outward = -outward            # window tags go to the outside of the building
    a_px = sh.to_px(mid)[0]
    tw, th = TAG_SIZE_MM[0] * MM, TAG_SIZE_MM[1] * MM
    m_per_mm = sh.scale_den / 1000.0
    chosen, overlap = None, False
    if prev and prev.get("offset_m"):
        chosen = np.asarray(prev["offset_m"])
    else:
        cands = []
        for dist in (5.0, 7.5, 10.0, 13.0, 16.0):
            for side in (1, -1):
                for along in (0.0, 4.0, -4.0, 8.0, -8.0):
                    cands.append((side * dist * outward + along * u) * m_per_mm)
        for off in cands:
            c_px = sh.to_px(mid + off)[0]
            b = box(c_px[0] - tw / 2, c_px[1] - th / 2, c_px[0] + tw / 2, c_px[1] + th / 2)
            if sh.text_free(b, pad=3) and not b.intersects(blocked):
                chosen = off
                break
        if chosen is None:
            chosen, overlap = cands[0], True
    c_px = sh.to_px(mid + chosen)[0]
    b = box(c_px[0] - tw / 2, c_px[1] - th / 2, c_px[0] + tw / 2, c_px[1] + th / 2)
    if prev:
        overlap = not sh.text_free(b, pad=0)
    if cls == "IfcDoor":
        shape = box_pts(b)
    else:
        x0, y0, x1, y1 = b.bounds
        k = th / 2
        shape = [[x0, (y0 + y1) / 2], [x0 + k, y0], [x1 - k, y0], [x1, (y0 + y1) / 2], [x1 - k, y1], [x0 + k, y1]]
    sh.poly(np.asarray(shape), w=lw("tag"), fill="white")
    sh.text(c_px[0], c_px[1], text, FONT["tag"])
    sh.text_boxes.append(b)
    # leader from the box edge to the anchor
    L = LineString([c_px, a_px])
    hit = L.intersection(Polygon(shape).exterior)
    if hit.is_empty:
        sp = c_px
    elif hasattr(hit, "geoms"):
        sp = np.asarray(hit.geoms[0].coords[0])
    else:
        sp = np.asarray(hit.coords[0])
    lead = np.array([sp, a_px])
    sh.line(lead, lw("leader"))
    sh.ax.plot([a_px[0]], [a_px[1]], marker="o", ms=0.9 * PT_PER_MM, color="black")
    sh.add("tag", gid, shape, cls=cls, part="box", closed=True, text=text,
           offset_m=[round(float(x), 4) for x in chosen], overlap=bool(overlap))
    sh.add("tag", gid, lead, cls=cls, part="leader")
    stats["tags"] += 1
    stats["tags_overlapping"] += int(overlap)


def grid_axes(model, grid):
    """[(tag, p0_xy, p1_xy)] in world metres for the grid's axes."""
    P = model.placement(grid)
    if P is None:
        P = np.eye(4)
    out = []
    for attr in ("UAxes", "VAxes", "WAxes"):
        for ax in getattr(grid, attr, None) or ():
            crv = ax.AxisCurve
            pts = None
            try:
                if crv.is_a("IfcPolyline"):
                    pts = [tuple(p.Coordinates) for p in crv.Points]
                elif crv.is_a("IfcIndexedPolyCurve"):
                    pts = [tuple(p) for p in crv.Points.CoordList]
                elif crv.is_a("IfcLine"):
                    p0 = np.asarray(crv.Pnt.Coordinates, dtype=float)
                    dv = np.asarray(crv.Dir.Orientation.DirectionRatios, dtype=float) * crv.Dir.Magnitude
                    pts = [tuple(p0), tuple(p0 + dv)]
                elif crv.is_a("IfcTrimmedCurve") and crv.BasisCurve.is_a("IfcLine"):
                    p0 = np.asarray(crv.BasisCurve.Pnt.Coordinates, dtype=float)
                    pts = [tuple(p0), tuple(p0 + np.asarray(crv.BasisCurve.Dir.Orientation.DirectionRatios))]
            except Exception:
                pts = None
            if not pts or len(pts) < 2:
                continue
            q = []
            for p in (pts[0], pts[-1]):
                p = np.r_[np.asarray(p, dtype=float)[:3], [0, 0, 0]][:3] * model.scale
                w = P[:3, :3] @ p + P[:3, 3]
                q.append(w[:2])
            if np.hypot(*(q[1] - q[0])) < 1e-6:
                continue
            out.append(((ax.AxisTag or "").strip(), q[0], q[1]))
    return out


def draw_grids(sh, model, st, ext, R, stats):
    grids = list(model.f.by_type("IfcGrid"))
    if not grids:
        return
    mine = [g for g in grids if storey_of(g) is not None and storey_of(g).GlobalId == st.GlobalId]
    if not mine:
        mine = [g for g in grids if storey_of(g) is None] or grids
    xmin, ymin, xmax, ymax = ext
    margin = GRID_OVERRUN_MM * sh.scale_den / 1000.0     # grid lines run this far past the plan
    frame = box(xmin - margin, ymin - margin, xmax + margin, ymax + margin)   # rotated coords
    seen = set()
    r_b = 4.0 * MM                    # bubble radius px
    for g in mine:
        for tag, p0, p1 in grid_axes(model, g):
            q0, q1 = sh.rotate(p0)[0], sh.rotate(p1)[0]
            key = (tag, round(q0[0], 2), round(q0[1], 2), round(q1[0], 2), round(q1[1], 2))
            if key in seen:
                continue
            seen.add(key)
            dv = (q1 - q0) / np.hypot(*(q1 - q0))
            far = 1e4
            ln = LineString([q0 - far * dv, q1 + far * dv]).intersection(frame)
            if ln.is_empty or ln.length < 1e-3:
                continue
            e0, e1 = np.asarray(ln.coords[0]), np.asarray(ln.coords[-1])
            Rinv = R.T
            m0, m1 = e0 @ Rinv.T, e1 @ Rinv.T   # back to model coords
            p = sh.to_px(np.array([m0, m1]))
            sh.line(p, lw("grid"), dashes=[12 * lw("grid"), 3 * lw("grid"), 2 * lw("grid"), 3 * lw("grid")])
            sh.add("grid", g.GlobalId, p, cls="IfcGrid", part="line", axis_tag=tag)
            # bubble at the top end of a vertical-ish axis, at the left end of a horizontal-ish one
            vert = abs(p[1, 1] - p[0, 1]) > abs(p[1, 0] - p[0, 0])
            k = int(np.argmin(p[:, 1])) if vert else int(np.argmin(p[:, 0]))
            end, other = p[k], p[1 - k]
            dvp = (end - other) / np.hypot(*(end - other))
            c = end + dvp * r_b
            sh.ax.add_patch(Circle(c, r_b, fill=True, facecolor="white", edgecolor="black", lw=lw("grid") * 1.6))
            sh.text(c[0], c[1], tag or "?", FONT["grid"])
            circ = [[c[0] + r_b * math.cos(t), c[1] + r_b * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
            sh.add("grid", g.GlobalId, circ, cls="IfcGrid", part="bubble", closed=True, axis_tag=tag, text=tag,
                   centre_px=[round(float(c[0]), 2), round(float(c[1]), 2)], radius_px=round(r_b, 2))
            sh.text_boxes.append(Point(c).buffer(r_b))
            stats["grids_axes"] += 1


def draw_dims(sh, walls, R, stats):
    """Overall horizontal and vertical extents of the cut walls, architectural ticks."""
    cut = [w for w in walls if w["part"] != "below_cut"]
    if not cut:
        return
    pts = []
    owners = []
    for w in cut:
        for pg in polys_of(w["geom"]):
            xy = np.asarray(pg.exterior.coords)[:, :2] @ R.T
            pts.append(xy)
            owners += [w["el"].GlobalId] * len(xy)
    P = np.vstack(pts)
    owners = np.asarray(owners)
    xmin, ymin = P.min(0)
    xmax, ymax = P.max(0)
    Rinv = R.T
    off = 19.0 * MM                    # dimension line distance outside the extents (px), beyond the tags
    tick = 1.6 * MM
    # bottom horizontal
    a = sh.to_px(np.array([[xmin, ymin]]) @ Rinv.T)[0]
    b = sh.to_px(np.array([[xmax, ymin]]) @ Rinv.T)[0]
    ybot = max(sh.to_px(P @ Rinv.T)[:, 1]) + off
    segs = []
    # horizontal string
    hy = ybot
    h0, h1 = np.array([a[0], hy]), np.array([b[0], hy])
    allpx = sh.to_px(P @ Rinv.T)
    lowest = allpx[:, 1].max()
    leftmost = allpx[:, 0].min()
    for xpx in (a[0], b[0]):
        segs.append([[xpx, lowest + 2.0 * MM], [xpx, hy + 2.0 * MM]])
    segs.append([[a[0] - 2.0 * MM, hy], [b[0] + 2.0 * MM, hy]])
    for xpx in (a[0], b[0]):
        segs.append([[xpx - tick / 2, hy + tick / 2], [xpx + tick / 2, hy - tick / 2]])
    val = (xmax - xmin) * 1000
    sh.text((a[0] + b[0]) / 2, hy - 0.8 * MM, f"{val:,.0f}".replace(",", " "), FONT["dim"], va="bottom")
    sh.add("dim", None, [h0, h1], part="overall_horizontal", value_m=round(xmax - xmin, 4),
           text=f"{val:.0f}", refs=[str(owners[int(np.argmin(P[:, 0]))]), str(owners[int(np.argmax(P[:, 0]))])])
    # vertical string on the right (grid bubbles sit on the left and at the top)
    rightmost = allpx[:, 0].max()
    c_ = sh.to_px(np.array([[xmax, ymin]]) @ Rinv.T)[0]
    d_ = sh.to_px(np.array([[xmax, ymax]]) @ Rinv.T)[0]
    vx = rightmost + off
    for ypx in (c_[1], d_[1]):
        segs.append([[rightmost + 2.0 * MM, ypx], [vx + 2.0 * MM, ypx]])
    segs.append([[vx, c_[1] + 2.0 * MM], [vx, d_[1] - 2.0 * MM]])
    for ypx in (c_[1], d_[1]):
        segs.append([[vx - tick / 2, ypx + tick / 2], [vx + tick / 2, ypx - tick / 2]])
    val = (ymax - ymin) * 1000
    sh.ax.text(vx + 0.8 * MM, (c_[1] + d_[1]) / 2, f"{val:,.0f}".replace(",", " "), fontsize=FONT["dim"],
               rotation=90, ha="left", va="center", color="black")
    sh.add("dim", None, [[vx, c_[1]], [vx, d_[1]]], part="overall_vertical", value_m=round(ymax - ymin, 4),
           text=f"{val:.0f}", refs=[str(owners[int(np.argmin(P[:, 1]))]), str(owners[int(np.argmax(P[:, 1]))])])
    sh.ax.add_collection(LineCollection(segs, colors="black", linewidths=lw("dim")))


def draw_title(sh, model, st, st_idx, scale_den, z0, cut_rel, rot, args, drawing="FLOOR PLAN"):
    x0, y0, x1, y1 = BORDER
    L = lambda pts, w: sh.line(np.asarray(pts) * MM, w)  # noqa: E731
    L([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], lw("border"))
    L([[TITLE_X0, y0], [TITLE_X0, y1]], lw("title"))
    tx = (TITLE_X0 + x1) / 2
    proj = model.f.by_type("IfcProject")
    bld = model.f.by_type("IfcBuilding")
    pname = (proj[0].LongName or proj[0].Name or "") if proj else ""
    bname = (bld[0].LongName or bld[0].Name or "") if bld else ""
    fname = os.path.basename(args.ifc)
    # north arrow (plans only)
    north = np.array([0.0, 1.0])
    for ctx in model.f.by_type("IfcGeometricRepresentationContext"):
        tn = getattr(ctx, "TrueNorth", None)
        if tn is not None:
            r = tn.DirectionRatios
            north = np.array([float(r[0]), float(r[1])])
            break
    if drawing != "FLOOR PLAN":
        north = None
    nv = (sh.R @ north) if north is not None else np.array([0.0, 1.0])
    nv = nv / np.hypot(*nv)
    if north is not None:
        c = np.array([tx, y0 + 30.0])
        tip = c + np.array([nv[0], -nv[1]]) * 13.0
        tail = c - np.array([nv[0], -nv[1]]) * 13.0
        perp = np.array([nv[1], nv[0]])
        sh.ax.add_patch(Circle(c * MM, 13.0 * MM, fill=False, lw=lw("title"), edgecolor="black"))
        sh.poly(np.array([tip, c + perp * 4.5 - (tip - c) * 0.25, c - perp * 4.5 - (tip - c) * 0.25]) * MM,
                w=lw("title"), fill="black")
        sh.line(np.array([tail, c]) * MM, lw("title"))
        sh.text(*(tip + np.array([nv[0], -nv[1]]) * 4.0) * MM, "N", FONT["title_big"], weight="bold")
        sh.add("north_arrow", None, (np.array([tail, tip])) * MM, part="arrow",
               true_north_model=[round(float(x), 6) for x in north])
    # scale bar: 0..5 m at 1:<=100, 0..10/20 m otherwise
    span = max(x for x in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0) if x * 1000 / scale_den <= 52.0)
    bar_mm = span * 1000 / scale_den
    bx0, by = tx - bar_mm / 2, y0 + 62.0
    for k in range(5):
        xa, xb = bx0 + bar_mm * k / 5, bx0 + bar_mm * (k + 1) / 5
        sh.poly(np.array([[xa, by], [xb, by], [xb, by + 2.0], [xa, by + 2.0]]) * MM, w=lw("title"),
                fill="black" if k % 2 == 0 else "white")
    sh.text(bx0 * MM, (by + 5.0) * MM, "0", FONT["title_small"])
    sh.text((bx0 + bar_mm) * MM, (by + 5.0) * MM, f"{span:g} m", FONT["title_small"])
    sh.add("scale_bar", None, np.array([[bx0, by], [bx0 + bar_mm, by]]) * MM, length_m=span)
    # text fields, bottom of the strip
    plan = drawing == "FLOOR PLAN"
    rows = [("PROJECT", pname or "-"), ("BUILDING", bname or "-"), ("DRAWING", drawing),
            ("STOREY", f"{st.Name}  (level {z0:+.2f} m)" if plan else "all levels"),
            ("CUT PLANE", f"{cut_rel:.2f} m above storey level" if plan else "vertical, view along the plane normal"),
            ("SCALE", f"1:{scale_den} at A3"),
            ("SOURCE", fname), ("SHEET", f"A-{100 + st_idx}" if plan else "A-300")]
    ytop = y1 - 8.0 - len(rows) * 11.0
    L([[TITLE_X0, ytop], [x1, ytop]], lw("title"))
    for k, (lab, val) in enumerate(rows):
        yy = ytop + k * 11.0
        if k:
            L([[TITLE_X0, yy], [x1, yy]], lw("title") * 0.6)
        sh.text((TITLE_X0 + 2.0) * MM, (yy + 3.0) * MM, lab, FONT["title_small"], ha="left")
        v = val if len(val) <= 38 else val[:36] + "..."
        sh.text((TITLE_X0 + 2.0) * MM, (yy + 7.5) * MM, v, FONT["title"] if len(v) < 30 else FONT["title_small"],
                ha="left", weight="bold" if lab in ("DRAWING", "STOREY") else "normal")
        sh.add("title_block", None, np.array([[TITLE_X0, yy], [x1, yy], [x1, yy + 11.0], [TITLE_X0, yy + 11.0]]) * MM,
               part=lab.lower(), text=val, closed=True)
    # legend
    ly = y0 + 75.0
    sh.text((TITLE_X0 + 2.0) * MM, ly * MM, "LEGEND", FONT["title_small"], ha="left", weight="bold")
    items = [("D0-00", "door tag"), ("W0-00", "window tag"), ("A", "grid line")]
    for k, (sym, txt) in enumerate(items):
        yy = ly + 6.0 + 6.0 * k
        sh.text((TITLE_X0 + 22.0) * MM, yy * MM, txt, FONT["title_small"], ha="left")
        if k == 0:
            sh.poly(np.array([[TITLE_X0 + 4, yy - 1.8], [TITLE_X0 + 11.5, yy - 1.8], [TITLE_X0 + 11.5, yy + 1.8],
                              [TITLE_X0 + 4, yy + 1.8]]) * MM, w=lw("tag"), fill="white")
        elif k == 1:
            xa, xb, kk = TITLE_X0 + 4, TITLE_X0 + 11.5, 1.8
            sh.poly(np.array([[xa, yy], [xa + kk, yy - kk], [xb - kk, yy - kk], [xb, yy], [xb - kk, yy + kk],
                              [xa + kk, yy + kk]]) * MM, w=lw("tag"), fill="white")
        else:
            sh.ax.add_patch(Circle(((TITLE_X0 + 7.75) * MM, yy * MM), 2.5 * MM, fill=False, lw=lw("grid") * 1.6,
                                   edgecolor="black"))
        sh.text((TITLE_X0 + 7.75) * MM, yy * MM, sym if k < 2 else "A", 4.5)


def list_storeys(args):
    model = Model(args.ifc, threads=args.threads)
    for i, s in enumerate(model.storeys()):
        print(f"{i}\t{model.storey_z(s):+.3f}\t{s.Name}\t{s.GlobalId}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ifc", required=True)
    ap.add_argument("--storey")
    ap.add_argument("--out")
    ap.add_argument("--section", default=None, help="z=<m>: plan cut height above the storey (default 1.2)")
    ap.add_argument("--style", default="tier1", choices=["tier0", "tier1"])
    ap.add_argument("--reuse", "--reuse-tags", dest="reuse", default=None,
                    help="map.json of an earlier render of the same storey: keep its frame (scale, rotation, "
                         "origin), tag texts and offsets and room-label anchors, so that a re-render after an "
                         "edit differs only where the model changed")
    ap.add_argument("--rotate", default="auto", choices=["auto", "none"])
    ap.add_argument("--scale", type=int, default=None, help="force a scale denominator")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        return list_storeys(args)
    if args.storey is None or args.out is None:
        ap.error("--storey and --out are required unless --list")
    render(args)


if __name__ == "__main__":
    main()
