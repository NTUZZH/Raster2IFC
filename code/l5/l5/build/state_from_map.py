"""Ground-truth geometry state from a rendered sheet's map.json (and its source IFC).

This module is the one place in ``l5.build`` that reads ground truth: it IS the ground-truth
constructor used by the benchmark generator and the scorers.  Nothing in ``ifc_writer`` imports it.

Frames and units
----------------
Output: a geometry-v1 ``State`` in the SHEET frame of the rendered sheet (pixels, x right, y down,
origin top-left), thickness in sheet pixels.  Model coordinates (IFC world metres) are mapped to
sheet pixels with the renderer's 2 x 3 affine ``map.json:sheet.model_to_px`` (rotation included).

Rules
-----
Walls (one group per GlobalId of the ``wall_outline`` primitives, parts cut, cut_fallback,
below_cut, curtain_cut; the pieces of one wall split by openings are united first):
  * curtain walls (part ``curtain_*`` or class IfcCurtainWall): one straight run; thickness = the
    short side of the minimum rotated rectangle (the drawn envelope, mullions included); axis =
    the rectangle's centre line over the full extent.
  * other walls, rule S (``geom.straight_run``): direction = long side of the minimum rotated
    rectangle; thickness = median length of the jamb edges (cut faces next to an opening, edges
    perpendicular to the axis inside the extent) when the wall has any, else the median envelope
    width over 41 stations; axis = middle of the envelope; ends = where the axis leaves the
    outline (a mitred end stops at the mitre's mid-point, i.e. where the source axis ends).
  * rule G: a straight wall is split at a gap of its drawn outline that no drawn door or window
    explains (the void of an opening without a drawn filling); see ``_split_unexplained``.
  * rule P (``geom.paired_runs``) for bent outlines: used only when the median width is below
    0.8 of the rectangle's short side AND face pairing yields at least two runs that differ in
    direction by more than 20 degrees and are each at least twice their thickness long (an L or T
    wall modelled as one element).  Each run becomes its own wall with the same GlobalId.
Columns: one per ``column`` polygon.
Doors (``door_leaf``/``door_swing``, door_frame sub-frames excluded): points along the wall =
  hinge of every leaf and closed end of every swing arc (swing doors) or both ends of every leaf
  (sliding and folding doors, which have no swing).  Windows (``window`` part ``frame``, sub-frames
  excluded): the four frame corners.  The jamb-to-jamb segment is the extent of these points
  projected on the host wall's axis.  Host: the wall whose GlobalId the IFC names through
  IfcRelFillsElement -> IfcOpeningElement -> IfcRelVoidsElement (``host_source = "ifc"``); when the
  IFC is absent or names a wall that is not drawn (frame objects modelled as walls without
  geometry, proxies), a wall within 10 degrees whose axis passes within max(thickness, 0.25 m) of
  the opening's centre, preferring a wall whose drawn outline has a gap there (the opening's void),
  then the nearest axis (``host_source = "nearest"``); else null.
Provenance per element (IFC class, cut part, thickness rule, host source, IFC room label) is
kept in ``contract.element_info[plan_id][element_id]`` when it is not a schema field.  The wall's
cut part is the schema field ``Wall.part`` ("below_cut" or "cut"); states saved before that field
existed keep it in element_info, where the build step also looks.
Rooms (IFC required): the renderer's selection (IfcSpace contained in the storey, plan footprint
  from the near-horizontal mesh triangles closed by +-3 mm, footprint under 0.5 m2 dropped,
  container spaces covering at least two smaller spaces dropped); polygon = the largest footprint
  part mapped to sheet pixels.  ``name`` = the label as printed on the sheet (the IfcSpace LongName,
  else Name, cut at 28 characters, as the ``room_name`` primitive shows it) when the sheet prints
  it, else null (tier0 sheets print no names); ``ifc_name`` keeps the IFC label either way.
"""
from __future__ import annotations

import json
import logging
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from .. import __version__
from ..state import (CANVAS_VERSION, Column, Crop, Opening, Plan, Room, Scale, State, Wall,
                     assign_ids, file_sha1, validate_state)
from . import geom as G

log = logging.getLogger(__name__)

STRAIGHT_RATIO = 0.8          # median width / rectangle short side below this -> try rule P
BENT_MIN_ANGLE = 20.0         # degrees between runs for an outline to count as bent
SPACE_MIN_AREA_M2 = 0.5       # renderer's degenerate-footprint rule
HOST_ANGLE_DEG = 10.0
HOST_REACH_M = 0.25           # fallback host search distance across the wall, metres


# ------------------------------------------------------------------ helpers
def _load_map(map_json) -> tuple[dict, Path | None]:
    if isinstance(map_json, dict):
        return map_json, None
    p = Path(map_json)
    return json.loads(p.read_text()), p


def _affine(m: dict) -> np.ndarray:
    return np.asarray(m["sheet"]["model_to_px"], dtype=float)


def _to_px(A: np.ndarray, xy) -> np.ndarray:
    xy = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2]
    return xy @ A[:, :2].T + A[:, 2]


def _poly(prim: dict) -> Polygon:
    pg = Polygon(prim["points_px"], prim.get("holes_px") or [])
    return pg if pg.is_valid else pg.buffer(0)


def _r(p) -> list[float]:
    return [round(float(p[0]), 3), round(float(p[1]), 3)]


# ------------------------------------------------------------------ walls
def walls_from_map(prims: list[dict], px_per_m: float) -> list[Wall]:
    """Wall records (sheet px) from the wall_outline primitives, rules in the module docstring."""
    opening_pts = _opening_points(prims)
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for p in prims:
        if p["kind"] == "wall_outline":
            groups.setdefault(p["globalid"], []).append(p)
    out: list[Wall] = []
    for gid, ps in groups.items():
        part = ps[0].get("part", "cut")
        cls = ps[0].get("ifc_class")
        curtain = part.startswith("curtain") or cls == "IfcCurtainWall"
        kind = "curtain" if curtain else ("railing" if cls == "IfcRailing" else "wall")
        U = G.union_polys(_poly(p) for p in ps)
        r = G.straight_run(U)
        if r is None:
            log.warning("wall %s: empty outline, skipped", gid)
            continue
        extra = {"ifc_class": cls, "part": part, "pieces": len(ps)}
        if curtain:
            allc = np.asarray([q for pg in G.polys_of(U) for q in pg.exterior.coords])
            sn = allc @ r["n"]
            p0 = 0.5 * (float(sn.min()) + float(sn.max())) * r["n"]
            s_lo, s_hi = r["extent"]
            out.append(Wall(id="", a=_r(p0 + s_lo * r["u"]), b=_r(p0 + s_hi * r["u"]),
                            thickness_px=round(float(r["rect_short"]), 3), kind=kind,
                            thickness_source="ground_truth", globalid=gid))
            out[-1].__dict__.update(extra, thickness_rule="envelope")
            continue
        runs = None
        if not r["straight"]:
            pr = G.paired_runs(U)
            pr = [q for q in pr if math.dist(q["a"], q["b"]) >= 2.0 * q["thickness"]]
            if len(pr) >= 2:
                us = [G.seg_frame(q["a"], q["b"])[0] for q in pr]
                if max(G.angle_between(us[0], v) for v in us[1:]) > BENT_MIN_ANGLE:
                    runs = pr
        if runs:
            for k, q in enumerate(runs):
                out.append(Wall(id="", a=_r(q["a"]), b=_r(q["b"]), thickness_px=round(float(q["thickness"]), 3),
                                kind=kind, thickness_source="ground_truth", globalid=gid))
                out[-1].__dict__.update(extra, thickness_rule="paired", run=k)
            continue
        if r["jambs"]:
            t, rule = float(np.median(r["jambs"])), "jamb"
        else:
            t, rule = float(r["width_median"]), "median_width"
        spans = _split_unexplained(r, t, opening_pts, HOST_REACH_M * px_per_m)
        for k, (s0, s1) in enumerate(spans):
            out.append(Wall(id="", a=_r(r["p0"] + s0 * r["u"]), b=_r(r["p0"] + s1 * r["u"]), thickness_px=round(t, 3),
                            kind=kind, thickness_source="ground_truth", globalid=gid))
            out[-1].__dict__.update(extra, thickness_rule=rule)
            if len(spans) > 1:
                out[-1].__dict__.update(run=k, split="gap_without_opening")
    return out


def _opening_points(prims: list[dict]) -> list[np.ndarray]:
    """Along-wall points (sheet px) of every drawn door and window (sub-frames excluded)."""
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for p in prims:
        if p["kind"] in ("door_leaf", "door_swing") or (p["kind"] == "window" and p.get("part") == "frame"):
            groups.setdefault(p["globalid"], []).append(p)
    out = []
    for ps in groups.values():
        pts, _ = _door_points(ps) if ps[0]["kind"].startswith("door") else _window_points(ps)
        if len(pts) >= 2:
            out.append(pts)
    return out


def _split_unexplained(r: dict, t: float, opening_pts: list[np.ndarray], reach_px: float) -> list[tuple[float, float]]:
    """Axis spans (coordinates along r['u'] from r['p0']) of one straight wall, split at gaps of the
    drawn outline that no drawn door or window explains (rule G).

    A gap between consecutive inside-intervals of the axis line is considered when it is at least
    max(2 px, half the thickness) long and lies inside the axis extent.  It is explained when the
    points of a door or window whose centre lies within max(thickness, ``reach_px``) of the axis
    (the reach of the host fallback) overlap it, along the axis, by at least half of the shorter of the gap
    and the opening.  Unexplained gaps (voids of openings without a drawn filling, such as frames
    modelled as separate objects) end one wall and start the next, as a reader of the sheet would
    trace them.
    """
    a_s, b_s = r["s_ab"]
    iv = [(max(lo, a_s), min(hi, b_s)) for lo, hi in r["intervals"] if hi > a_s and lo < b_s]
    if len(iv) < 2:
        return [(a_s, b_s)]
    reach = max(t, reach_px)
    proj = []
    for pts in opening_pts:
        c = pts.mean(axis=0)
        if abs(float((c - r["p0"]) @ r["n"])) <= reach:
            su = (pts - r["p0"]) @ r["u"]
            proj.append((float(su.min()), float(su.max())))
    spans, start = [], iv[0][0]
    for (l0, h0), (l1, h1) in zip(iv[:-1], iv[1:]):
        g0, g1 = h0, l1
        glen = g1 - g0
        if glen < max(2.0, 0.5 * t):
            continue
        explained = any(G.interval_overlap((g0, g1), q) >= 0.5 * min(glen, q[1] - q[0]) for q in proj)
        if not explained:
            spans.append((start, g0))
            start = g1
    spans.append((start, iv[-1][1]))
    return [sp for sp in spans if sp[1] - sp[0] > 1e-6]


# ------------------------------------------------------------------ openings
def _door_points(ps: list[dict]) -> tuple[np.ndarray, np.ndarray | None]:
    """Points along the wall of one door (sheet px) and its along-wall direction (or None)."""
    leaves = [p for p in ps if p["kind"] == "door_leaf"]
    swings = [p for p in ps if p["kind"] == "door_swing"]
    pts, dirs = [], []
    if swings:
        for lf in leaves:
            pts.append(lf.get("hinge_px") or lf["points_px"][0])
        for sw in swings:
            pts.append(sw["points_px"][-1])
            h = np.asarray(sw.get("hinge_px") or sw["points_px"][-1], float)
            d = np.asarray(sw["points_px"][-1], float) - h
            if np.hypot(*d) > 1e-6:
                dirs.append(d / np.hypot(*d))
    else:
        for lf in leaves:
            pts += lf["points_px"][:2]
            d = np.asarray(lf["points_px"][1], float) - np.asarray(lf["points_px"][0], float)
            if np.hypot(*d) > 1e-6:
                dirs.append(d / np.hypot(*d))
    u = None
    if dirs:
        d0 = dirs[0]
        acc = sum((d if float(d @ d0) >= 0 else -d) for d in dirs)
        u = G.unit(acc)
    return np.asarray(pts, float), u


def _window_points(ps: list[dict]) -> tuple[np.ndarray, np.ndarray | None]:
    pts = np.asarray([q for p in ps for q in p["points_px"]], float)
    if len(pts) < 2:
        return pts, None
    fr = ps[0]["points_px"]
    e1 = np.asarray(fr[1], float) - np.asarray(fr[0], float)
    e2 = np.asarray(fr[2], float) - np.asarray(fr[1], float) if len(fr) > 2 else e1
    return pts, G.unit(e1 if np.hypot(*e1) >= np.hypot(*e2) else e2)


def _host_by_geometry(walls: list[Wall], c: np.ndarray, u: np.ndarray | None, outlines: dict,
                      reach_px: float) -> Wall | None:
    """Fallback host (sheet px): among walls within HOST_ANGLE_DEG of the opening whose axis passes
    within max(thickness, reach_px) of the opening's centre c and whose extent (plus half a
    thickness) contains c's projection, prefer the walls whose drawn outline has a gap at c (the
    opening's void), then the nearest axis."""
    best, bk = None, None
    for w in walls:
        wu, _, L = G.seg_frame(w.a, w.b)
        if u is not None and G.angle_between(u, wu) > HOST_ANGLE_DEG:
            continue
        d = G.perp_dist(c, w.a, w.b)
        s = G.project_t(c, w.a, w.b)
        if d > max(w.thickness_px, reach_px) or not (-0.5 * w.thickness_px <= s <= L + 0.5 * w.thickness_px):
            continue
        U = outlines.get(w.globalid)
        on_axis = Point(np.asarray(w.a, float) + s * wu)
        in_gap = U is not None and 0.0 < s < L and not U.buffer(0.5).contains(on_axis)
        key = (not in_gap, d)
        if bk is None or key < bk:
            best, bk = w, key
    return best


def _segment_on(w: Wall | None, pts: np.ndarray, u: np.ndarray | None) -> tuple[list, list]:
    """Extent of pts projected on the axis of w (or on their own line when w is None)."""
    if w is not None:
        a0 = np.asarray(w.a, float)
        wu, _, _ = G.seg_frame(w.a, w.b)
        s = (pts - a0) @ wu
        return _r(a0 + s.min() * wu), _r(a0 + s.max() * wu)
    c = pts.mean(axis=0)
    if u is None:
        u = np.array([1.0, 0.0])
    s = (pts - c) @ u
    return _r(c + s.min() * u), _r(c + s.max() * u)


def openings_from_map(prims: list[dict], walls: list[Wall], hosts: dict[str, str],
                      px_per_m: float) -> tuple[list[Opening], list[Opening]]:
    """Doors and windows (sheet px) from the map primitives; ``hosts`` = opening GlobalId -> host GlobalId."""
    outlines = {}
    for p in prims:
        if p["kind"] == "wall_outline":
            outlines.setdefault(p["globalid"], []).append(_poly(p))
    outlines = {k: G.union_polys(v) for k, v in outlines.items()}
    dgroups: "OrderedDict[str, list[dict]]" = OrderedDict()
    wgroups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for p in prims:
        if p["kind"] in ("door_leaf", "door_swing"):
            dgroups.setdefault(p["globalid"], []).append(p)
        elif p["kind"] == "window" and p.get("part") == "frame":
            wgroups.setdefault(p["globalid"], []).append(p)
    by_gid: dict[str, list[Wall]] = {}
    for w in walls:
        by_gid.setdefault(w.globalid, []).append(w)

    def make(gid, pts, u, cls, extra):
        c = pts.mean(axis=0)
        hg = hosts.get(gid)
        host, src = None, None
        if hg and hg in by_gid:
            cand = by_gid[hg]
            host = min(cand, key=lambda w: G.perp_dist(c, w.a, w.b) +
                       max(0.0, -G.project_t(c, w.a, w.b)) +
                       max(0.0, G.project_t(c, w.a, w.b) - G.seg_frame(w.a, w.b)[2]))
            src = "ifc"
        else:
            host = _host_by_geometry(walls, c, u, outlines, HOST_REACH_M * px_per_m)
            src = "nearest" if host is not None else None
        a, b = _segment_on(host, pts, u)
        o = Opening(id="", a=a, b=b, host_wall=None, globalid=gid)
        o.__dict__.update(extra, ifc_class=cls, host_source=src, host_globalid=hg,
                          _host_obj=host)
        return o

    doors = []
    for gid, ps in dgroups.items():
        pts, u = _door_points(ps)
        if len(pts) < 2:
            continue
        lf = next((p for p in ps if p["kind"] == "door_leaf"), ps[0])
        doors.append(make(gid, pts, u, "IfcDoor", {"operation": lf.get("operation"),
                                                   "leaves": sum(p["kind"] == "door_leaf" for p in ps)}))
    wins = []
    for gid, ps in wgroups.items():
        pts, u = _window_points(ps)
        if len(pts) < 2:
            continue
        wins.append(make(gid, pts, u, "IfcWindow", {}))
    return doors, wins


# ------------------------------------------------------------------ IFC reading (hosts and spaces)
def _storey_of(el, uel):
    """Containment / aggregation (and door -> opening -> wall hosting) up to a storey (renderer rule)."""
    cur = el
    for _ in range(10):
        if cur is None:
            return None
        if cur.is_a("IfcBuildingStorey"):
            return cur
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


def ifc_hosts(f) -> dict[str, str]:
    """Door/window GlobalId -> host element GlobalId through IfcRelFillsElement and IfcRelVoidsElement."""
    out = {}
    for el in list(f.by_type("IfcDoor")) + list(f.by_type("IfcWindow")):
        for r in getattr(el, "FillsVoids", ()) or ():
            op = r.RelatingOpeningElement
            for v in getattr(op, "VoidsElements", ()) or ():
                out[el.GlobalId] = v.RelatingBuildingElement.GlobalId
                break
            break
    return out


def _footprint(v: np.ndarray, fc: np.ndarray):
    """Plan footprint (model metres) from the near-horizontal triangles, closed by +-3 mm (renderer rule)."""
    import shapely
    tri = v[fc]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nn = np.linalg.norm(nrm, axis=1)
    k = nn > 1e-12
    tri, nrm, nn = tri[k], nrm[k], nn[k]
    tri = tri[np.abs(nrm[:, 2]) / nn > 0.5]
    if len(tri) == 0:
        return None
    u = shapely.union_all(shapely.polygons(tri[:, :, :2]))
    u = u.buffer(0.003, join_style=2).buffer(-0.003, join_style=2)
    return None if u.is_empty else u


def ifc_spaces(f, storey_gid: str, threads: int = 1) -> list[dict]:
    """Spaces drawn by the renderer on this storey: [{globalid, footprint (model m), ifc_name}]."""
    import ifcopenshell.geom
    import ifcopenshell.util.element as uel
    from shapely.strtree import STRtree
    spaces = [s for s in f.by_type("IfcSpace")
              if (lambda st: st is not None and st.GlobalId == storey_gid)(_storey_of(s, uel))]
    if not spaces:
        return []
    st = ifcopenshell.geom.settings()
    st.set("use-world-coords", True)
    meshes = {}
    it = ifcopenshell.geom.iterator(st, f, threads, include=spaces)
    if it.initialize():
        while True:
            sh = it.get()
            v = np.asarray(sh.geometry.verts, float).reshape(-1, 3)
            fc = np.asarray(sh.geometry.faces, int).reshape(-1, 3)
            if len(v) and len(fc):
                meshes[sh.guid] = (v, fc)
            if not it.next():
                break
    sp = []
    for s in spaces:
        m = meshes.get(s.GlobalId)
        if m is None:
            continue
        g = _footprint(*m)
        if g is None or g.area < SPACE_MIN_AREA_M2:
            continue
        long_ = (getattr(s, "LongName", None) or "").strip()
        name = long_ or (s.Name or "").strip()
        sp.append({"globalid": s.GlobalId, "geom": g, "ifc_name": name[:28] if name else "ROOM"})
    if sp:
        tree = STRtree([s["geom"] for s in sp])
        keep = []
        for i, s in enumerate(sp):
            inside = 0
            for j in tree.query(s["geom"]):
                if j != i and sp[j]["geom"].area < s["geom"].area and \
                        s["geom"].intersection(sp[j]["geom"]).area > 0.5 * sp[j]["geom"].area:
                    inside += 1
            if inside < 2:
                keep.append(s)
        sp = keep
    return sp


def rooms_from_ifc(spaces: list[dict], prims: list[dict], A: np.ndarray) -> list[Room]:
    """Room records (sheet px) from the IFC spaces, names as printed by the room_name primitives."""
    printed = {}
    for p in prims:
        if p["kind"] == "room_name" and p.get("globalid"):
            printed[p["globalid"]] = p.get("text", "").split(" | ")[0]
    order = {p["globalid"]: i for i, p in enumerate(q for q in prims if q["kind"] == "room_name")}
    spaces = sorted(spaces, key=lambda s: (order.get(s["globalid"], len(order)), s["globalid"]))
    rooms = []
    for s in spaces:
        pgs = G.polys_of(s["geom"])
        if not pgs:
            continue
        pg = max(pgs, key=lambda p: p.area)
        ring = _to_px(A, np.asarray(pg.exterior.coords)[:-1])
        holes = [[_r(q) for q in _to_px(A, np.asarray(h.coords)[:-1])] for h in pg.interiors]
        is_printed = s["globalid"] in printed
        if is_printed:
            shown = " ".join(printed[s["globalid"]].split())
            if shown.replace(" ", "") != s["ifc_name"].replace(" ", "").replace("\n", ""):
                log.warning("room %s: printed %r differs from IFC label %r", s["globalid"], shown, s["ifc_name"])
        r = Room(id="", name=s["ifc_name"] if is_printed else None, outdoor=False,
                 polygon=[_r(q) for q in ring], globalid=s["globalid"])
        r.__dict__.update(ifc_name=s["ifc_name"], name_printed=is_printed, holes=holes,
                          parts=len(pgs), area_m2=round(float(pg.area), 3))
        rooms.append(r)
    return rooms


# ------------------------------------------------------------------ entry point
class IfcSource:
    """An opened source IFC with its opening hosts and, per storey, the spaces the renderer draws
    (model metres), computed once and reused for every sheet rendered from that IFC."""

    def __init__(self, ifc_path: str | Path, threads: int = 1):
        import ifcopenshell
        self.path = str(ifc_path)
        self.threads = threads
        self.file = ifcopenshell.open(self.path)
        self._hosts: dict[str, str] | None = None
        self._spaces: dict[str, list[dict]] = {}
        self._sha1: str | None = None

    @property
    def hosts(self) -> dict[str, str]:
        if self._hosts is None:
            self._hosts = ifc_hosts(self.file)
        return self._hosts

    def spaces(self, storey_gid: str) -> list[dict]:
        if storey_gid not in self._spaces:
            self._spaces[storey_gid] = ifc_spaces(self.file, storey_gid, self.threads)
        return self._spaces[storey_gid]

    @property
    def sha1(self) -> str:
        if self._sha1 is None:
            self._sha1 = file_sha1(self.path)
        return self._sha1


def state_from_map(map_json, ifc_path: str | Path | None = None, sheet_png: str | Path | None = None,
                   threads: int = 1, ifc_source: IfcSource | None = None) -> State:
    """Ground-truth State (geometry-v1, sheet frame of the rendered sheet) from a renderer map.json.

    ``map_json``: path or loaded dict.  ``ifc_path``: the IFC the sheet was rendered from (default:
    the path recorded in map.json when it exists); needed for opening hosts and rooms.
    ``sheet_png``: the sheet image (default: sheet.png next to map.json).  ``ifc_source``: an opened
    ``IfcSource`` to reuse across sheets of one building (overrides ``ifc_path``).  Units: sheet pixels;
    ``plan.scale.px_per_m`` = the renderer's pixels per model metre.
    """
    m, mpath = _load_map(map_json)
    sh = m["sheet"]
    prims = m["primitives"]
    A = _affine(m)
    if ifc_path is None and sh.get("ifc") and Path(sh["ifc"]).exists():
        ifc_path = sh["ifc"]
    if sheet_png is None and mpath is not None:
        sheet_png = mpath.parent / "sheet.png"
    walls = walls_from_map(prims, float(sh["px_per_m"]))
    hosts: dict[str, str] = {}
    rooms: list[Room] = []
    if ifc_source is None and ifc_path is not None:
        ifc_source = IfcSource(ifc_path, threads)
    if ifc_source is not None:
        ifc_path = ifc_source.path
        hosts = ifc_source.hosts
    doors, wins = openings_from_map(prims, walls, hosts, float(sh["px_per_m"]))
    cols = []
    for p in prims:
        if p["kind"] == "column" and len(p["points_px"]) >= 3:
            c = Column(id="", polygon=[_r(q) for q in p["points_px"]], globalid=p["globalid"])
            cols.append(c)
    if ifc_source is not None:
        rooms = rooms_from_ifc(ifc_source.spaces(sh["storey_globalid"]), prims, A)

    pts = [q for w in walls for q in (w.a, w.b)] + [q for c in cols for q in c.polygon] + \
          [q for o in doors + wins for q in (o.a, o.b)] + [q for r in rooms for q in r.polygon]
    for p in prims:
        if p["kind"] == "wall_outline":
            pts += p["points_px"]
    P = np.asarray(pts, float) if pts else np.zeros((1, 2))
    box = [round(float(P[:, 0].min()), 2), round(float(P[:, 1].min()), 2),
           round(float(P[:, 0].max()), 2), round(float(P[:, 1].max()), 2)]
    W, H = (int(x) for x in sh["image_size_px"])
    plan = Plan(plan_id="p0", building_box_px=box, storey_name=sh.get("storey"),
                scale=Scale(px_per_m=float(sh["px_per_m"]), basis="ground_truth", confidence="high",
                            note=sh.get("scale")),
                crop=Crop(x0=box[0], y0=box[1], x1=box[2], y1=box[3], scale=1.0,
                          sent_size=[max(1, int(math.ceil(box[2] - box[0]))), max(1, int(math.ceil(box[3] - box[1])))]),
                walls=walls, columns=cols, doors=doors, windows=wins, rooms=rooms)
    assign_ids(plan)
    for o in doors + wins:
        h = o.__dict__.pop("_host_obj", None)
        o.host_wall = h.id if h is not None else None
    sheet = {"path": str(Path(sheet_png).resolve()) if sheet_png else "", "size_px": [W, H],
             "dpi": sh.get("dpi"),
             "sha1": file_sha1(sheet_png) if sheet_png and Path(sheet_png).exists() else None}
    contract = {"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": CANVAS_VERSION,
                "pipeline_version": f"l5-{__version__}", "source": "ground_truth",
                "map_json": str(mpath.resolve()) if mpath else None,
                "ifc": str(Path(ifc_path).resolve()) if ifc_path else None,
                "ifc_sha1": sh.get("ifc_sha1"), "storey_globalid": sh.get("storey_globalid"),
                "style": sh.get("style"), "scale_denominator": sh.get("scale_denominator"),
                "model_to_px": sh.get("model_to_px"),
                "excluded": {"door_subframes": sum(1 for p in prims if p["kind"] == "door_frame"),
                             "window_subframes": len({p["globalid"] for p in prims
                                                      if p["kind"] == "window" and p.get("part") == "subframe"})}}
    contract["element_info"] = {plan.plan_id: _collect_extras(plan)}
    for w in plan.walls:                    # the cut part travels on the wall itself, normalised to cut / below_cut
        src = getattr(w, "part", None) or contract["element_info"][plan.plan_id].get(w.id, {}).get("part", "")
        w.part = "below_cut" if "below" in str(src) else "cut"
    st = State(sheet=sheet, plans=[plan], contract=contract)
    validate_state(st)
    return st


def _collect_extras(plan: Plan) -> dict[str, dict]:
    """Move the non-schema attributes set on element objects into one dict keyed by element id.

    The State dataclasses serialise their declared fields only, so per-element provenance
    (IFC class, cut part, thickness rule, host source, IFC room label) is kept in
    ``contract.element_info[plan_id][element_id]``.
    """
    info = {}
    for attr in ("walls", "columns", "doors", "windows", "rooms"):
        for el in getattr(plan, attr):
            fields = el.__dataclass_fields__.keys()
            extra = {k: el.__dict__.pop(k) for k in list(el.__dict__) if k not in fields}
            if extra:
                info[el.id] = extra
    return info


def _main(argv: list[str] | None = None) -> int:
    """python -m l5.build.state_from_map <map.json> <out_state.json> [--ifc source.ifc]"""
    import argparse
    from ..state import save_state
    ap = argparse.ArgumentParser(prog="python -m l5.build.state_from_map")
    ap.add_argument("map_json")
    ap.add_argument("out")
    ap.add_argument("--ifc")
    ap.add_argument("--sheet")
    a = ap.parse_args(argv)
    st = state_from_map(a.map_json, ifc_path=a.ifc, sheet_png=a.sheet)
    save_state(st, a.out)
    p = st.plans[0]
    print(json.dumps({"out": a.out, "walls": len(p.walls), "columns": len(p.columns), "doors": len(p.doors),
                      "windows": len(p.windows), "rooms": len(p.rooms)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
