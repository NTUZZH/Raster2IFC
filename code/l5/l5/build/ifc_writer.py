"""Geometry state (sheet pixels) -> IFC4 file, with the 2-D clean-up that a drawn plan needs first.

Frames and units
----------------
Input: a geometry-v1 ``State``; every coordinate in SHEET pixels (x right, y down, origin top-left),
thickness in sheet pixels.  The clean-up steps (snapping, joining, hosting, room clipping) work in
sheet pixels.  Output: an IFC4 file in metres.  Per plan, the sheet -> model map is

    x_m = (px - x0) / k,    y_m = (y1 - py) / k,    k = plan.scale.px_per_m,

with (x0, y1) the lower-left corner of the plan's building box, so the model's y axis points up and
the building box's lower-left corner is the model origin.  The 2 x 3 affines ``SheetToModel`` and
``ModelToSheet`` are stored in the property set ``Raster2IFC_Source`` of every storey (and of the project
for the first plan) and in ``build.json``.

Steps (``build_ifc``)
---------------------
1. Join: collinear walls of one kind (directions within ``parallel_deg``, both end points within
   ``join_offset_px`` of the other's line, thickness within ``join_thickness_px``) that touch or
   overlap (gap at most ``join_gap_px``) become one wall on the longer wall's line, spanning both
   extents, with the length-weighted mean thickness.  The absorbed ids map to the kept wall.
2. Host: each door or window goes to the wall whose axis passes within half the wall's thickness
   (plus ``host_abs_px``) of the opening's mid-point, whose direction is within ``host_angle_deg``
   of the opening's, and whose extent overlaps the opening or stops at most half a thickness short
   of it; the nearest axis wins, compared to the whole pixel (ties: the smaller gap, then the wall
   holding more of the opening, so a window above a parapet goes to the parapet and not to the
   collinear wall beside it; then a full-height wall before a low wall drawn on the same line,
   so a window in a curtain wall that stands on a parapet goes to the curtain wall).  The opening
   segment is projected onto
   the host axis, and a host wall whose end stops inside the opening (an opening at the end of a
   wall, where the drawing shows no wall beyond the jamb) is extended to the far jamb.  An opening
   without a host is written as a free-standing door or window and listed in build.json.  The
   host given in the state (if any) is not used; disagreements are listed.  The join of step 1
   runs again afterwards, so two collinear walls that now meet across an opening become one.
3. Snap: each wall end moves to the intersection X of its axis with another wall's axis when the
   two directions differ by more than ``parallel_deg``, the end lies within
   s = min(snap_cap_m * k, snap_factor * max(t_i, t_j) + snap_abs_px) of X, and X lies on the other
   wall's axis extended by s at both ends; the nearest such X wins.  All moves are computed from
   the hosted geometry and applied together.  Moves that would leave a wall shorter than half its
   length are not made (short stubs at bay corners keep their drawn extent).  X lies on the wall's own line, so hosted openings
   stay on their host's axis.
4. Corner closing: a wall end that lies on another, non-parallel wall's axis after snapping
   (within 0.5 px) is a junction; the wall's body is extended past that end by half the largest
   thickness among the walls it meets, so L corners close and T joints reach the far face.  The
   axis (the 'Axis' representation) is not extended.
5. Rooms (``clip_rooms``): each room polygon minus the union of the wall bodies; the largest piece is
   kept and the other pieces (slivers) are dropped.  When the clip splits a room into more than one
   piece of at least ``room_min_area_m2`` and 5 % of the room, the room is crossed by walls and
   keeps its unclipped outline.  A room under ``room_min_area_m2`` is dropped.
6. Write IFC4 with IfcOpenShell: IfcProject (SI units, metres), IfcSite, IfcBuilding, one
   IfcBuildingStorey per plan (elevation 0 for one plan, ``storey_step_m`` steps in plan order for
   several; Name = storey_name or "Storey i"), IfcWall ('Axis' IfcPolyline and 'Body' extruded
   profile of the wall's thickness and ``wall_height_m``, plus IfcMaterialLayerSetUsage with one
   layer of that thickness), IfcCurtainWall (or IfcWall with PredefinedType USERDEFINED/CURTAIN,
   ``curtain_class``), IfcRailing (thin, ``railing_height_m``), IfcColumn (extruded polygon),
   IfcOpeningElement voiding the host (IfcRelVoidsElement) and filled (IfcRelFillsElement) by an
   IfcDoor (sill 0, ``door_height_m``) or IfcWindow (``window_sill_m``, ``window_height_m``), IfcSpace
   (Name and LongName = the printed label, or "Unnamed", extruded footprint).  Every element
   carries ``Raster2IFC_Source`` with its element id, plan id, sheet-frame geometry (JSON), thickness
   source and source GlobalId.  The heights and storey elevations are fixed defaults, not read from the
   drawing, and are marked as such (``DEFAULT_FIELDS``: the values and a plain-text note on the project;
   ElevationIsDefault on each storey; HeightIsDefault on each wall, column, space, door and window;
   SillIsDefault on each window).

Low walls: a wall whose cut part is "below_cut" (its ``part`` key, or ``part`` in the state's
``contract.element_info``, as ``state_from_map`` writes for a wall the sheet draws below the plan cut)
is built ``low_wall_height_m`` high (0.9 m, below the renderer's 1.2 m cut), so it renders back as a
below-cut outline.  No opening is cut above its top: a window hosted in such a parapet keeps its sill
at the parapet top (max(window_sill_m, low_wall_height_m)) and its opening box lies above the wall,
and a door through it cuts it from the floor to the parapet top only.  A low wall is never joined
with a full-height wall.  Walls without the key are full height, so model-produced states are
unaffected.

GlobalIds are derived from ``guid_seed``, the sheet path and the element id (deterministic), and the
file header time stamp is fixed, so the same state and parameters give the same file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import __version__
from ..state import State, Plan
from . import geom as G

log = logging.getLogger(__name__)

# The provenance property set every built element carries (element id, plan id, sheet-frame
# geometry, thickness source).  Builds before 2026-10-28 wrote it under an earlier name; the
# readers accept both names (l5.build.ifc_reader.SOURCE_PSETS).
SOURCE_PSET = "Raster2IFC_Source"

# Values the drawing cannot show.  The builder writes them as fixed defaults (params.json) and marks them as such
# in SOURCE_PSET: the project carries the default values and DEFAULT_VALUES_NOTE, every storey
# ElevationIsDefault, every wall-type element, column, space, door and window HeightIsDefault, and every window
# SillIsDefault, so that an analysis can find and replace them.
DEFAULT_FIELDS = (("DefaultStoreyStep_m", "storey_step_m"), ("DefaultWallHeight_m", "wall_height_m"),
                  ("DefaultLowWallHeight_m", "low_wall_height_m"), ("DefaultDoorHeight_m", "door_height_m"),
                  ("DefaultWindowSill_m", "window_sill_m"), ("DefaultWindowHeight_m", "window_height_m"),
                  ("DefaultRailingHeight_m", "railing_height_m"))
DEFAULT_VALUES_NOTE = ("Storey elevations and all element heights (walls, low walls, railings, columns, spaces, "
                       "doors, window sills and windows) are fixed defaults of the builder and are not read from "
                       "the drawing. A storey's elevation is its index times DefaultStoreyStep_m (0 for a single "
                       "plan). Replace these values with measured ones before any analysis that depends on heights "
                       "or elevations.")

PARAMS_PATH = Path(__file__).with_name("params.json")
FIXED_TIMESTAMP = "2000-01-01T00:00:00"


def load_params(overrides: dict | None = None) -> dict:
    """Build parameters from ``l5/build/params.json`` with optional overrides."""
    p = json.loads(PARAMS_PATH.read_text())
    if overrides:
        p.update(overrides)
    return p


def params_sha1() -> str:
    return hashlib.sha1(PARAMS_PATH.read_bytes()).hexdigest()


@dataclass
class BuildResult:
    """Paths of the written IFC and build.json; ``id_map[plan_id][element_id]`` = IFC GlobalId.

    Several element ids map to one GlobalId when walls were joined.  ``report`` is the content of
    build.json.
    """
    ifc_path: str
    build_json: str
    id_map: dict[str, dict[str, str]]
    report: dict = field(default_factory=dict)


# ------------------------------------------------------------------ 2-D build model (sheet px)
@dataclass
class BWall:
    id: str
    a: np.ndarray
    b: np.ndarray
    t: float
    kind: str
    thickness_source: str
    globalid_src: str | None
    members: list[str]
    part: str = "cut"           # "below_cut" for a low wall drawn below the plan cut
    ext_a: float = 0.0
    ext_b: float = 0.0
    meets_a: list[str] = field(default_factory=list)
    meets_b: list[str] = field(default_factory=list)

    @property
    def frame(self):
        return G.seg_frame(self.a, self.b)


@dataclass
class BOpening:
    id: str
    cls: str                    # IfcDoor | IfcWindow
    a: np.ndarray
    b: np.ndarray
    state_host: str | None
    globalid_src: str | None
    host: str | None = None


def wall_part(w, info: dict | None = None) -> str:
    """Cut part of a state wall: its ``part`` key, else ``element_info[id]['part']`` of the state's
    contract (where a saved and reloaded ground-truth state keeps it), else "cut"."""
    p = getattr(w, "part", None) or ((info or {}).get(w.id) or {}).get("part")
    return "below_cut" if p and "below" in str(p) else "cut"


def _walls(plan: Plan, info: dict | None = None) -> tuple[list[BWall], list[str]]:
    out, dropped = [], []
    for w in plan.walls:
        a, b = np.asarray(w.a[:2], float), np.asarray(w.b[:2], float)
        if float(np.hypot(*(b - a))) < 1e-6 or not (w.thickness_px > 0):
            dropped.append(w.id)
            continue
        out.append(BWall(id=w.id, a=a, b=b, t=float(w.thickness_px), kind=w.kind,
                         thickness_source=w.thickness_source, globalid_src=w.globalid, members=[w.id],
                         part=wall_part(w, info)))
    return out, dropped


def join_collinear(walls: list[BWall], P: dict) -> tuple[list[BWall], list[dict]]:
    """Step 1 (module docstring).  Returns the surviving walls and the joins made."""
    walls = [copy.deepcopy(w) for w in walls]
    joins = []
    if not P.get("join_collinear", True):
        return walls, joins
    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            wi = walls[i]
            ui, ni, Li = wi.frame
            for j in range(i + 1, len(walls)):
                wj = walls[j]
                if wj.kind != wi.kind or wj.part != wi.part or abs(wj.t - wi.t) > P["join_thickness_px"]:
                    continue
                uj, nj, Lj = wj.frame
                if G.angle_between(ui, uj) > P["parallel_deg"]:
                    continue
                if max(G.perp_dist(wj.a, wi.a, wi.b), G.perp_dist(wj.b, wi.a, wi.b)) > P["join_offset_px"] or \
                        max(G.perp_dist(wi.a, wj.a, wj.b), G.perp_dist(wi.b, wj.a, wj.b)) > P["join_offset_px"]:
                    continue
                si = (0.0, Li)
                sj = tuple(sorted((G.project_t(wj.a, wi.a, wi.b), G.project_t(wj.b, wi.a, wi.b))))
                gap = max(si[0], sj[0]) - min(si[1], sj[1])
                if gap > P["join_gap_px"]:
                    continue
                keep, lose = (wi, wj) if Li >= Lj else (wj, wi)
                uk, _, _ = keep.frame
                s = [0.0, float((keep.b - keep.a) @ uk), float((lose.a - keep.a) @ uk), float((lose.b - keep.a) @ uk)]
                a0 = keep.a.copy()
                t = (keep.t * max(Li, Lj) + lose.t * min(Li, Lj)) / (Li + Lj)
                merged = BWall(id=wi.id, a=a0 + min(s) * uk, b=a0 + max(s) * uk, t=t, kind=wi.kind,
                               thickness_source=keep.thickness_source, globalid_src=keep.globalid_src,
                               members=wi.members + wj.members, part=wi.part)
                joins.append({"kept": wi.id, "absorbed": wj.id, "gap_px": round(max(gap, 0.0), 3),
                              "thickness_px": [round(wi.t, 3), round(wj.t, 3)]})
                walls[i] = merged
                del walls[j]
                changed = True
                break
            if changed:
                break
    return walls, joins


def _snap_dist(ti: float, tj: float, P: dict, ppm: float) -> float:
    return min(P["snap_cap_m"] * ppm, P["snap_factor"] * max(ti, tj) + P["snap_abs_px"])


def snap_corners(walls: list[BWall], P: dict, ppm: float) -> list[dict]:
    """Step 3 (module docstring).  Moves wall ends in place; returns the moves made."""
    moves = []
    new_pts = {}
    for i, wi in enumerate(walls):
        ui, _, Li = wi.frame
        for end in ("a", "b"):
            E = getattr(wi, end)
            best = None
            for j, wj in enumerate(walls):
                if j == i:
                    continue
                uj, _, Lj = wj.frame
                if G.angle_between(ui, uj) <= P["parallel_deg"]:
                    continue
                X = G.line_intersection(wi.a, wi.b, wj.a, wj.b)
                if X is None:
                    continue
                s = _snap_dist(wi.t, wj.t, P, ppm)
                d = float(np.hypot(*(X - E)))
                if d > s:
                    continue
                sx = G.project_t(X, wj.a, wj.b)
                if sx < -s or sx > Lj + s:
                    continue
                other = wi.b if end == "a" else wi.a
                if float(np.hypot(*(X - other))) < max(1.0, 0.5 * Li):
                    continue
                if best is None or d < best[0]:
                    best = (d, X, wj.id)
            if best is not None and best[0] > 1e-9:
                new_pts[(i, end)] = best[1]
                moves.append({"wall": wi.id, "end": end, "to_wall": best[2], "shift_px": round(best[0], 3)})
    for i, w in enumerate(walls):
        a = new_pts.get((i, "a"), w.a)
        b = new_pts.get((i, "b"), w.b)
        if float(np.hypot(*(np.asarray(b) - np.asarray(a)))) < 0.5 * w.frame[2]:
            new_pts.pop((i, "a"), None)
            new_pts.pop((i, "b"), None)
            moves = [m for m in moves if m["wall"] != w.id]
    for (i, end), X in new_pts.items():
        setattr(walls[i], end, np.asarray(X, float))
    return moves


def close_corners(walls: list[BWall], P: dict) -> int:
    """Step 4 (module docstring).  Sets ext_a/ext_b and meets_a/meets_b; returns the junction count."""
    n = 0
    for i, wi in enumerate(walls):
        ui, _, _ = wi.frame
        for end in ("a", "b"):
            E = getattr(wi, end)
            ext, meets = 0.0, []
            for j, wj in enumerate(walls):
                if j == i:
                    continue
                uj, _, Lj = wj.frame
                if G.angle_between(ui, uj) <= P["parallel_deg"]:
                    continue
                if G.perp_dist(E, wj.a, wj.b) > 0.5:
                    continue
                sx = G.project_t(E, wj.a, wj.b)
                if -0.5 <= sx <= Lj + 0.5:
                    meets.append(wj.id)
                    ext = max(ext, 0.5 * wj.t)
            setattr(wi, "ext_" + end, ext)
            setattr(wi, "meets_" + end, meets)
            n += bool(meets)
    return n


def host_openings(ops: list[BOpening], walls: list[BWall], P: dict) -> list[dict]:
    """Step 2 (module docstring).  Sets ``host``, projects a, b onto the host axis and extends a host
    wall whose end stops inside the opening; returns notes."""
    notes = []
    for o in ops:
        m = 0.5 * (o.a + o.b)
        uo, _, Lo = G.seg_frame(o.a, o.b)
        best = None
        for w in walls:
            uw, _, Lw = w.frame
            if Lo > 1e-6 and G.angle_between(uo, uw) > P["host_angle_deg"]:
                continue
            d = G.perp_dist(m, w.a, w.b)
            if d > 0.5 * w.t + P["host_abs_px"]:
                continue
            sa, sb = sorted((G.project_t(o.a, w.a, w.b), G.project_t(o.b, w.a, w.b)))
            gap = max(0.0, sa - Lw, -sb)
            if gap > max(0.5 * w.t, P["host_abs_px"]):
                continue
            inside = G.interval_overlap((sa, sb), (0.0, Lw))
            key = (round(d), round(gap), -round(inside, 3), w.part == "below_cut")
            if best is None or key < best[0]:
                best = (key, w)
        if best is None:
            o.host = None
            notes.append({"opening": o.id, "class": o.cls, "host": None, "state_host": o.state_host})
            continue
        w = best[1]
        o.host = w.id
        uw, _, Lw = w.frame
        sa, sb = sorted((G.project_t(o.a, w.a, w.b), G.project_t(o.b, w.a, w.b)))
        a0 = w.a.copy()
        o.a, o.b = a0 + sa * uw, a0 + sb * uw
        if o.state_host is not None and o.state_host not in w.members:
            notes.append({"opening": o.id, "class": o.cls, "host": w.id, "state_host": o.state_host})
        if sa < -1e-6 or sb > Lw + 1e-6:
            if sa < 0:
                w.a = a0 + sa * uw
            if sb > Lw:
                w.b = a0 + sb * uw
            notes.append({"opening": o.id, "class": o.cls, "host": w.id,
                          "extended_wall_px": round(max(-sa, sb - Lw, 0.0), 3)})
    return notes


def _remap_hosts(ops: list[BOpening], walls: list[BWall]) -> None:
    """After a second join, point each opening at the surviving wall that absorbed its host."""
    owner = {m: w.id for w in walls for m in w.members}
    for o in ops:
        if o.host is not None:
            o.host = owner.get(o.host, o.host)


def _reproject(ops: list[BOpening], walls: list[BWall]) -> None:
    """Keep hosted openings on their host's axis line after snapping (snapping moves ends along the line)."""
    by = {w.id: w for w in walls}
    for o in ops:
        if o.host in by:
            w = by[o.host]
            uw, _, _ = w.frame
            o.a = w.a + G.project_t(o.a, w.a, w.b) * uw
            o.b = w.a + G.project_t(o.b, w.a, w.b) * uw


def wall_body_px(w: BWall) -> Polygon:
    return G.band_polygon(w.a, w.b, w.t, w.ext_a, w.ext_b)


def clip_rooms(plan: Plan, walls: list[BWall], P: dict, ppm: float) -> tuple[list[dict], list[dict]]:
    """Step 5 (module docstring).  Returns kept rooms [{id, name, outdoor, polygon(px), globalid}] and notes."""
    body = unary_union([wall_body_px(w) for w in walls]) if walls else None
    min_px2 = P["room_min_area_m2"] * ppm * ppm
    out, notes = [], []
    for r in plan.rooms:
        pg = Polygon(r.polygon)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if P.get("clip_rooms", True) and body is not None:
            cl = pg.difference(body)
            parts = G.polys_of(cl)
            if len(parts) > 1 or (parts and abs(parts[0].area - pg.area) > 1e-6):
                notes.append({"room": r.id, "area_px2_before": round(pg.area, 1),
                              "area_px2_after": round(max([p.area for p in parts], default=0.0), 1),
                              "dropped_pieces": max(0, len(parts) - 1)})
            total = sum(q.area for q in parts)
            big = [q for q in parts if q.area >= max(min_px2, 0.05 * total)]
            if len(big) > 1:
                # the room is crossed by walls: clipping would split it, so it keeps its outline
                notes.append({"room": r.id, "not_clipped": "crossed by walls", "pieces": len(big)})
            else:
                pg = max(parts, key=lambda p: p.area) if parts else Polygon()
        pgs = G.polys_of(pg)
        pg = max(pgs, key=lambda p: p.area) if pgs else Polygon()
        if pg.is_empty or pg.area < min_px2:
            notes.append({"room": r.id, "dropped": True, "area_m2": round(pg.area / (ppm * ppm), 3)})
            continue
        out.append({"id": r.id, "name": r.name, "outdoor": r.outdoor, "globalid": r.globalid,
                    "polygon": np.asarray(pg.exterior.coords)[:-1]})
    return out, notes


# ------------------------------------------------------------------ IFC writing helpers
class _Writer:
    def __init__(self, P: dict, seed: str):
        import ifcopenshell
        import ifcopenshell.api
        import ifcopenshell.api.aggregate
        import ifcopenshell.api.context
        import ifcopenshell.api.feature
        import ifcopenshell.api.geometry
        import ifcopenshell.api.project
        import ifcopenshell.api.pset
        import ifcopenshell.api.root
        import ifcopenshell.api.spatial
        import ifcopenshell.api.unit
        self.api = ifcopenshell.api
        self.P = P
        self.seed = seed
        self.f = ifcopenshell.api.project.create_file(version="IFC4")
        self.f.header.file_name.time_stamp = FIXED_TIMESTAMP
        self._layer_sets: dict[int, Any] = {}

    # identifiers -------------------------------------------------------------------------------
    def guid(self, *parts: str) -> str:
        import ifcopenshell.guid
        h = hashlib.sha1("|".join((self.seed,) + parts).encode()).hexdigest()[:32]
        return ifcopenshell.guid.compress(uuid.UUID(h).hex)

    def entity(self, cls: str, key: tuple, name: str | None = None, predefined: str | None = None):
        e = self.api.root.create_entity(self.f, ifc_class=cls, name=name, predefined_type=predefined)
        e.GlobalId = self.guid(*key)
        return e

    # geometry ----------------------------------------------------------------------------------
    def pt3(self, x, y, z=0.0):
        return self.f.createIfcCartesianPoint((float(x), float(y), float(z)))

    def pt2(self, x, y):
        return self.f.createIfcCartesianPoint((float(x), float(y)))

    def dir3(self, x, y, z):
        return self.f.createIfcDirection((float(x), float(y), float(z)))

    def axis2(self, origin=(0.0, 0.0, 0.0)):
        return self.f.createIfcAxis2Placement3D(self.pt3(*origin), None, None)

    def polyline2(self, pts, closed=False):
        P = [self.pt2(*p) for p in pts]
        if closed:
            P.append(P[0])
        return self.f.createIfcPolyline(P)

    def extrusion(self, ctx, pts_local, z0: float, height: float):
        prof = self.f.createIfcArbitraryClosedProfileDef("AREA", None, self.polyline2(pts_local, closed=True))
        solid = self.f.createIfcExtrudedAreaSolid(prof, self.axis2((0.0, 0.0, z0)), self.dir3(0, 0, 1), float(height))
        return self.f.createIfcShapeRepresentation(ctx, "Body", "SweptSolid", [solid])

    def axis_rep(self, ctx, L: float):
        return self.f.createIfcShapeRepresentation(ctx, "Axis", "Curve2D", [self.polyline2([(0.0, 0.0), (L, 0.0)])])

    def place(self, product, origin_xyz, u_xy=(1.0, 0.0)):
        """World placement: origin (m) and local x axis along u_xy, z up."""
        M = np.eye(4)
        ux, uy = u_xy
        M[:3, 0] = (ux, uy, 0.0)
        M[:3, 1] = (-uy, ux, 0.0)
        M[:3, 2] = (0.0, 0.0, 1.0)
        M[:3, 3] = origin_xyz
        self.api.geometry.edit_object_placement(self.f, product=product, matrix=M, is_si=True)

    def assign_rep(self, product, reps):
        for r in reps:
            self.api.geometry.assign_representation(self.f, product=product, representation=r)

    def pset(self, product, props: dict):
        ps = self.api.pset.add_pset(self.f, product=product, name=SOURCE_PSET)
        clean = {k: v for k, v in props.items() if v is not None}
        self.api.pset.edit_pset(self.f, pset=ps, properties=clean)

    def layer_usage(self, wall, t_m: float):
        key = int(round(t_m * 1e4))
        ls = self._layer_sets.get(key)
        if ls is None:
            mat = self._layer_sets.get("mat")
            if mat is None:
                mat = self.f.createIfcMaterial("Wall (as drawn)", None, None)
                self._layer_sets["mat"] = mat
            layer = self.f.createIfcMaterialLayer(mat, key / 1e4, None, None, None, None, None)
            ls = self.f.createIfcMaterialLayerSet([layer], f"Wall {key / 10:.1f} mm", None)
            self._layer_sets[key] = ls
        usage = self.f.createIfcMaterialLayerSetUsage(ls, "AXIS2", "POSITIVE", -0.5 * key / 1e4, None)
        self.f.createIfcRelAssociatesMaterial(self.guid("mat", wall.GlobalId), None, None, None, [wall], usage)


# ------------------------------------------------------------------ main entry
def _plan_affines(plan: Plan, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    x0, _, _, y1 = (float(v) for v in plan.building_box_px)
    k = ppm
    s2m = np.array([[1.0 / k, 0.0, -x0 / k], [0.0, -1.0 / k, y1 / k]])
    m2s = np.array([[k, 0.0, x0], [0.0, -k, y1]])
    return s2m, m2s


def _apply(A: np.ndarray, pts) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
    return pts @ A[:, :2].T + A[:, 2]


def _rj(x) -> list:
    return np.round(np.asarray(x, float), 3).tolist()


def build_ifc(state: State, out_path: str | Path, params: dict | None = None) -> BuildResult:
    """Write the IFC4 model of ``state`` to ``out_path`` and ``build.json`` next to it (steps in the module docstring).

    ``params``: overrides of ``l5/build/params.json``.  Lengths in params: ``*_px`` in sheet pixels,
    ``*_m`` in metres, angles in degrees.
    """
    P = load_params(params)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_key = str(state.sheet.get("sha1") or state.sheet.get("path") or "")
    W = _Writer(P, seed=f"{P['guid_seed']}|{sheet_key}")
    api, f = W.api, W.f

    project = W.entity("IfcProject", ("project",), name=Path(str(state.sheet.get("path") or "sheet")).stem)
    api.unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"},
                         area={"is_metric": True, "raw": "METERS"}, volume={"is_metric": True, "raw": "METERS"})
    model_ctx = api.context.add_context(f, context_type="Model")
    body_ctx = api.context.add_context(f, context_type="Model", context_identifier="Body",
                                       target_view="MODEL_VIEW", parent=model_ctx)
    axis_ctx = api.context.add_context(f, context_type="Model", context_identifier="Axis",
                                       target_view="GRAPH_VIEW", parent=model_ctx)
    site = W.entity("IfcSite", ("site",), name="Site")
    building = W.entity("IfcBuilding", ("building",), name="Building")
    api.aggregate.assign_object(f, products=[site], relating_object=project)
    api.aggregate.assign_object(f, products=[building], relating_object=site)
    W.place(site, (0.0, 0.0, 0.0))
    W.place(building, (0.0, 0.0, 0.0))

    report: dict[str, Any] = {"ifc_path": str(out_path), "schema": "IFC4", "pipeline_version": f"l5-{__version__}",
                              "params": P, "params_sha1": params_sha1(), "sheet": state.sheet,
                              "contract_source": state.contract.get("source"), "plans": []}
    id_map: dict[str, dict[str, str]] = {}
    multi = len(state.plans) > 1
    H = P["wall_height_m"]

    for pi, plan in enumerate(state.plans):
        pr: dict[str, Any] = {"plan_id": plan.plan_id, "warnings": []}
        ppm = plan.scale.px_per_m
        if not ppm:
            ppm = P["fallback_px_per_m"]
            pr["warnings"].append(f"no scale; fallback px_per_m = {ppm}")
        ppm = float(ppm)
        s2m, m2s = _plan_affines(plan, ppm)
        elev = pi * P["storey_step_m"] if multi else 0.0
        name = plan.storey_name or f"Storey {pi}"
        storey = W.entity("IfcBuildingStorey", ("storey", plan.plan_id), name=name)
        storey.Elevation = float(elev)
        api.aggregate.assign_object(f, products=[storey], relating_object=building)
        W.place(storey, (0.0, 0.0, elev))
        aff = {"SheetToModel": json.dumps(np.round(s2m, 9).tolist()),
               "ModelToSheet": json.dumps(np.round(m2s, 9).tolist())}
        scale_props = {"PlanId": plan.plan_id, "PxPerM": ppm, "ScaleBasis": plan.scale.basis,
                       "ScaleConfidence": plan.scale.confidence, "ScaleNote": plan.scale.note,
                       "BuildingBoxPx": json.dumps(_rj(plan.building_box_px)),
                       "SheetPath": str(state.sheet.get("path") or ""), "SheetSha1": state.sheet.get("sha1"),
                       "Units": "model metres; sheet pixels x right, y down", **aff}
        W.pset(storey, {**scale_props, "ElevationIsDefault": True})
        if pi == 0:
            W.pset(project, {**scale_props, "PipelineVersion": f"l5-{__version__}", "ParamsSha1": params_sha1(),
                             "StateSource": state.contract.get("source"), "Model": state.contract.get("model"),
                             **{k: float(P[pk]) for k, pk in DEFAULT_FIELDS},
                             "DefaultValues": DEFAULT_VALUES_NOTE})
        ids: dict[str, str] = {}

        # --- 2-D clean-up in sheet px
        walls, dropped = _walls(plan, (state.contract.get("element_info") or {}).get(plan.plan_id))
        if dropped:
            pr["warnings"].append(f"degenerate walls dropped: {dropped}")
        walls, joins = join_collinear(walls, P)
        ops = [BOpening(id=o.id, cls="IfcDoor", a=np.asarray(o.a, float), b=np.asarray(o.b, float),
                        state_host=o.host_wall, globalid_src=o.globalid) for o in plan.doors] + \
              [BOpening(id=o.id, cls="IfcWindow", a=np.asarray(o.a, float), b=np.asarray(o.b, float),
                        state_host=o.host_wall, globalid_src=o.globalid) for o in plan.windows]
        host_notes = host_openings(ops, walls, P)
        walls, joins2 = join_collinear(walls, P)
        _remap_hosts(ops, walls)
        joins += joins2
        moves = snap_corners(walls, P, ppm)
        n_junctions = close_corners(walls, P)
        _reproject(ops, walls)
        rooms, room_notes = clip_rooms(plan, walls, P, ppm)

        # --- walls
        wall_ent: dict[str, Any] = {}
        for w in walls:
            u, n, L = w.frame
            am, bm = _apply(s2m, [w.a, w.b])
            um = G.unit(bm - am)
            Lm, tm = L / ppm, w.t / ppm
            if w.kind == "curtain":
                cls = P["curtain_class"]
                pdt = None if cls == "IfcCurtainWall" else "USERDEFINED"
            elif w.kind == "railing":
                cls, pdt = "IfcRailing", "GUARDRAIL"
                tm = max(tm, P["railing_min_thickness_m"])
            else:
                cls, pdt = "IfcWall", "NOTDEFINED"
            e = W.entity(cls, ("el", plan.plan_id, w.id), name=f"{w.kind} {w.id}", predefined=pdt)
            if cls == "IfcWall" and w.kind == "curtain":
                e.ObjectType = "CURTAIN"
            api.spatial.assign_container(f, products=[e], relating_structure=storey)
            W.place(e, (float(am[0]), float(am[1]), elev), (float(um[0]), float(um[1])))
            ea, eb = w.ext_a / ppm, w.ext_b / ppm
            prof = [(-ea, -0.5 * tm), (Lm + eb, -0.5 * tm), (Lm + eb, 0.5 * tm), (-ea, 0.5 * tm)]
            h = P["railing_height_m"] if w.kind == "railing" else (
                P["low_wall_height_m"] if w.part == "below_cut" else H)
            W.assign_rep(e, [W.axis_rep(axis_ctx, Lm), W.extrusion(body_ctx, prof, 0.0, h)])
            if cls == "IfcWall":
                W.layer_usage(e, tm)
            W.pset(e, {"ElementId": w.id, "PlanId": plan.plan_id, "MemberIds": json.dumps(w.members),
                       "Kind": w.kind, "Part": w.part, "ThicknessSource": w.thickness_source, "SourceGlobalId": w.globalid_src,
                       "SheetGeometry": json.dumps({"a": _rj(w.a), "b": _rj(w.b), "thickness_px": round(w.t, 3),
                                                    "ext_a_px": round(w.ext_a, 3), "ext_b_px": round(w.ext_b, 3)}),
                       "HeightIsDefault": True})
            wall_ent[w.id] = (e, w)
            for mid in w.members:
                ids[mid] = e.GlobalId

        # --- columns
        for c in plan.columns:
            if len(c.polygon) < 3:
                continue
            pm = _apply(s2m, c.polygon)
            e = W.entity("IfcColumn", ("el", plan.plan_id, c.id), name=f"column {c.id}", predefined="COLUMN")
            api.spatial.assign_container(f, products=[e], relating_structure=storey)
            W.place(e, (0.0, 0.0, elev))
            ring = pm if Polygon(pm).exterior.is_ccw else pm[::-1]
            W.assign_rep(e, [W.extrusion(body_ctx, [tuple(p) for p in ring], 0.0, H)])
            W.pset(e, {"ElementId": c.id, "PlanId": plan.plan_id, "SourceGlobalId": c.globalid,
                       "SheetGeometry": json.dumps({"polygon": _rj(c.polygon)}), "HeightIsDefault": True})
            ids[c.id] = e.GlobalId

        # --- openings, doors, windows
        unhosted = []
        for o in ops:
            am, bm = _apply(s2m, [o.a, o.b])
            d = bm - am
            wm = float(np.hypot(*d))
            if wm < 1e-6:
                pr["warnings"].append(f"zero-width opening {o.id} skipped")
                continue
            um = d / wm
            door = o.cls == "IfcDoor"
            z0 = 0.0 if door else P["window_sill_m"]
            hh = P["door_height_m"] if door else P["window_height_m"]
            fill = W.entity(o.cls, ("el", plan.plan_id, o.id), name=f"{'door' if door else 'window'} {o.id}",
                            predefined="DOOR" if door else "WINDOW")
            fill.OverallWidth = wm
            fill.OverallHeight = hh
            if door:
                fill.OperationType = "SINGLE_SWING_LEFT"
            dep = P["filling_depth_m"]
            oz0, oh = z0, hh                    # vertical extent of the opening box (m above the storey)
            if o.host is not None and wall_ent[o.host][1].part == "below_cut":
                low = P["low_wall_height_m"]
                if z0 >= low or not door:
                    # a window in a parapet sits on the parapet top and cuts nothing
                    z0 = max(z0, low)
                    oz0, oh = z0, hh
                else:
                    # a door through a parapet cuts it from the floor to the parapet top only
                    oz0, oh = z0, min(hh, low - z0)
            if o.host is not None:
                we, w = wall_ent[o.host]
                tm = w.t / ppm
                # the opening box is laid out on the host axis direction so its local x matches the wall's
                opening = W.entity("IfcOpeningElement", ("op", plan.plan_id, o.id), name=f"opening {o.id}",
                                   predefined="OPENING")
                api.feature.add_feature(f, feature=opening, element=we)
                W.place(opening, (float(am[0]), float(am[1]), elev + oz0), (float(um[0]), float(um[1])))
                mg = P["opening_margin_m"]
                prof = [(0.0, -0.5 * tm - mg), (wm, -0.5 * tm - mg), (wm, 0.5 * tm + mg), (0.0, 0.5 * tm + mg)]
                W.assign_rep(opening, [W.extrusion(body_ctx, prof, 0.0, oh)])
                api.feature.add_filling(f, opening=opening, element=fill)
                api.spatial.assign_container(f, products=[fill], relating_structure=storey)
            else:
                api.spatial.assign_container(f, products=[fill], relating_structure=storey)
                unhosted.append(o.id)
            W.place(fill, (float(am[0]), float(am[1]), elev + z0), (float(um[0]), float(um[1])))
            prof = [(0.0, -0.5 * dep), (wm, -0.5 * dep), (wm, 0.5 * dep), (0.0, 0.5 * dep)]
            W.assign_rep(fill, [W.extrusion(body_ctx, prof, 0.0, hh)])
            W.pset(fill, {"ElementId": o.id, "PlanId": plan.plan_id, "SourceGlobalId": o.globalid_src,
                          "HostElementId": o.host,
                          "SheetGeometry": json.dumps({"a": _rj(o.a), "b": _rj(o.b)}), "HeightIsDefault": True,
                          **({} if door else {"SillIsDefault": True})})
            ids[o.id] = fill.GlobalId

        # --- spaces
        for r in rooms:
            pm = _apply(s2m, r["polygon"])
            label = r["name"] if r["name"] else "Unnamed"
            e = W.entity("IfcSpace", ("el", plan.plan_id, r["id"]), name=label, predefined="SPACE")
            e.LongName = label
            api.aggregate.assign_object(f, products=[e], relating_object=storey)
            W.place(e, (0.0, 0.0, elev))
            ring = pm if Polygon(pm).exterior.is_ccw else pm[::-1]
            W.assign_rep(e, [W.extrusion(body_ctx, [tuple(p) for p in ring], 0.0, H)])
            W.pset(e, {"ElementId": r["id"], "PlanId": plan.plan_id, "SourceGlobalId": r["globalid"],
                       "Outdoor": bool(r["outdoor"]), "PrintedName": r["name"],
                       "SheetGeometry": json.dumps({"polygon": _rj(r["polygon"])}), "HeightIsDefault": True})
            ids[r["id"]] = e.GlobalId

        id_map[plan.plan_id] = ids
        pr.update({
            "storey": name, "elevation_m": elev, "px_per_m": ppm, "sheet_to_model": np.round(s2m, 9).tolist(),
            "model_to_sheet": np.round(m2s, 9).tolist(),
            "counts": {"walls_in": len(plan.walls), "walls_out": len(walls), "columns": len(plan.columns),
                       "doors": len(plan.doors), "windows": len(plan.windows), "rooms_in": len(plan.rooms),
                       "rooms_out": len(rooms), "joins": len(joins), "snap_moves": len(moves),
                       "junction_ends": n_junctions, "unhosted": len(unhosted)},
            "joins": joins, "snap_moves": moves, "unhosted_openings": unhosted,
            "host_notes": host_notes, "room_notes": room_notes})
        report["plans"].append(pr)

    _fix_guids(W)
    f.write(str(out_path))
    report["id_map"] = id_map
    bj = out_path.with_name(out_path.stem + ".build.json") if out_path.name != "model.ifc" else \
        out_path.with_name("build.json")
    bj.write_text(json.dumps(report, indent=1, default=_json_default))
    return BuildResult(ifc_path=str(out_path), build_json=str(bj), id_map=id_map, report=report)


def _fix_guids(W: _Writer) -> None:
    """Give every IfcRoot entity not named by the build (relationships, property sets, contexts'
    owners) a GlobalId derived from the seed and its position in the file, so output is repeatable."""
    seen = set()
    named = {e.GlobalId for e in W.f.by_type("IfcProduct")} | {e.GlobalId for e in W.f.by_type("IfcProject")}
    for k, e in enumerate(sorted(W.f.by_type("IfcRoot"), key=lambda x: x.id())):
        if e.GlobalId in named and e.GlobalId not in seen:
            seen.add(e.GlobalId)
            continue
        e.GlobalId = W.guid("root", str(e.id()), e.is_a())
        seen.add(e.GlobalId)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
