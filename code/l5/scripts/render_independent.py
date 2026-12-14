"""Second renderer of the independent rendered set: the IFC library's own SVG plan serializer on an A3 sheet.

For each storey of a building manifest (data/rendered_manifest_x1.json: id, ifc_path, licence, source, storeys by
GlobalId) this script writes one sheet folder per noise level in the layout of the rendered benchmark,
``<out>/<building>/storey_<i>/<tier>/<scale>/<noise>/{sheet.png|sheet.jpg, sheet.svg, map.json, noise.json,
render.json}``, plus ``index.jsonl`` and ``not_rendered.jsonl`` at the root; ``l5.render.gt_writer`` then writes
``gt/`` unchanged.

Steps per storey
  1. Elements: every IfcWall (all subtypes), IfcCurtainWall (with its decomposed parts), IfcColumn, IfcDoor, IfcWindow
     and IfcSpace assigned to the storey by spatial containment, aggregation, or, for a door or window, the host wall
     of the opening it fills. These are the element classes of the benchmark's first tier plus the spaces.
  2. Section plane: z_cut = the storey's placement elevation in world metres + 1.2 m (the benchmark's cut).
  3. Drawing: ``ifcopenshell.geom.serializers.svg`` with the settings in ``serializer_settings`` (one section at
     z_cut, no projection below the cut, door arcs on, space names on, the serializer's own style sheet, no
     hatching). The SVG is kept as ``sheet.svg``.
  4. Scale: 1:100 when the plan extent (bounding box of the cut walls and the space sections, from step 5) fits the
     drawing area minus 10 mm on each side, else 1:200, else the storey is recorded as not drawn.
  5. Ground truth: this script's own cut of the IFC (triangle meshes in world coordinates sliced at z_cut; the loops
     of each element filled by the even-odd rule) gives the wall outlines, column outlines, door and window extents
     in model metres. They are placed on the sheet with the serializer's affine (``model_to_px``), which is read from
     the SVG (``ifc:matrix3`` of the section group, applied to (x, -y) as the IFC library's own drawing module does)
     and composed with the page placement. The ground-truth file set is then written by ``l5.render.gt_writer``
     from map.json and the source IFC, as for the benchmark (rooms come from the IFC spaces there; this script passes
     an IfcSource that keeps the spaces its own cut finds at the section plane, see ``ifc_source``).
  6. Rasterization (no SVG library in the environment): this script reads the SVG paths (M, L, H, V, Z commands),
     resolves the serializer's CSS rules by class and type selectors, and fills and strokes with OpenCV (anti-aliased,
     1/16 px vertex precision) on a 4961 x 3508 grey page (A3 landscape, 300 dpi); text is set with PIL in DejaVu Sans
     at the CSS font size. SVG semantics apply (a path without a fill property is filled black). One addition: a
     path that the cascade leaves with neither fill nor stroke (the door leaves and arcs, whose rule sets
     ``fill: none`` and no stroke) is stroked in #222222, the stroke colour of the serializer's own rules, so that the
     door arcs it writes are visible. The page frame (ISO 5457 layout: 20 mm filing margin on the left, 10 mm
     elsewhere, 0.7 mm line) is the only thing drawn by this script.
  7. Noise: ``l5.render.benchmark.write_noised_sheet`` (the benchmark's noise models and seeding rule
     ``derive_seed(seed, building, storey_index, tier, scale, noise)``), which also moves map.json by the noise affine.

This program shares no drawing code with code/renderer/; both use IfcOpenShell (0.8.5) for reading the IFC, and the
serializer here is IfcOpenShell's own C++ SVG serializer. Source IFC files are read as data only.

Usage (from code/l5; cores 12-15):
  OMP_NUM_THREADS=4 taskset -c 12-15 <l5 python> -I scripts/render_independent.py \
      --manifest ../../data/rendered_manifest_x1.json --out ../../data/rendered_independent [--noises clean,printscan]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import MultiPolygon, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l5.render.benchmark import _merge_jsonl, _nr_key, sha1_file, sheet_key, sheet_record, write_noised_sheet  # noqa: E402
from l5.render.noise import derive_seed, load_params  # noqa: E402

log = logging.getLogger("render_independent")

# ------------------------------------------------------------------ page
DPI = 300
MM = DPI / 25.4                                   # sheet px per paper mm
PAGE_MM = (420.0, 297.0)                          # A3 landscape
W_PX, H_PX = 4961, 3508                           # round(PAGE_MM * MM), as the benchmark sheets
FRAME_MM = (20.0, 10.0, 410.0, 287.0)             # ISO 5457: 20 mm filing margin left, 10 mm elsewhere
FRAME_LINE_MM = 0.7
DRAW_RECT_MM = (FRAME_MM[2] - FRAME_MM[0], FRAME_MM[3] - FRAME_MM[1])     # the serializer's bounding rectangle
PAD_MM = 10.0                                     # free margin inside the frame for the fit test
SCALES = (100, 200)
CUT_HEIGHT_M = 1.2
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
INVISIBLE_STROKE = "#222222"
ELEMENT_CLASSES = ("IfcWall", "IfcCurtainWall", "IfcColumn", "IfcDoor", "IfcWindow", "IfcSpace")
MIN_SECTION_M2 = 1e-4                             # a section smaller than 1 cm2 counts as not cut
SVG_NS = "{http://www.w3.org/2000/svg}"
IFC_NS = "{http://www.ifcopenshell.org/ns}"


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


# ------------------------------------------------------------------ IFC: storeys and elements
def unit_scale(f) -> float:
    import ifcopenshell.util.unit as uu
    return float(uu.calculate_unit_scale(f))


def storey_z(st, unit: float) -> float:
    """World elevation (m) of a storey's placement (falls back to Elevation)."""
    import ifcopenshell.util.placement as up
    try:
        return float(up.get_local_placement(st.ObjectPlacement)[2, 3]) * unit
    except Exception:
        return float(st.Elevation or 0.0) * unit


def storeys_sorted(f) -> list:
    """IfcBuildingStorey sorted by placement elevation, then name (the index the benchmark uses)."""
    unit = unit_scale(f)
    return sorted(f.by_type("IfcBuildingStorey"), key=lambda s: (storey_z(s, unit), s.Name or ""))


def storey_of(el):
    """Containment, aggregation, then a filling's host wall, up to a storey (at most 10 steps)."""
    import ifcopenshell.util.element as uel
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


def storey_elements(f, storey) -> dict[str, list]:
    """Elements of one storey by class key (walls, curtain_walls, columns, doors, windows, spaces)."""
    keys = {"IfcWall": "walls", "IfcCurtainWall": "curtain_walls", "IfcColumn": "columns", "IfcDoor": "doors",
            "IfcWindow": "windows", "IfcSpace": "spaces"}
    out = {v: [] for v in keys.values()}
    for cls, k in keys.items():
        for el in f.by_type(cls):
            s = storey_of(el)
            if s is not None and s.id() == storey.id():
                out[k].append(el)
    return out


def curtain_parts(cw) -> list:
    import ifcopenshell.util.element as uel
    return [p for p in uel.get_decomposition(cw) if p.is_a("IfcElement")]


def opening_of(el):
    for r in getattr(el, "FillsVoids", ()) or ():
        return r.RelatingOpeningElement
    return None


def host_of(el):
    op = opening_of(el)
    if op is not None:
        for v in getattr(op, "VoidsElements", ()) or ():
            return v.RelatingBuildingElement
    return None


def door_operation(door) -> str | None:
    """OperationType of a door (IFC4 attribute, else its type or IFC2x3 door style)."""
    import ifcopenshell.util.element as uel
    op = getattr(door, "OperationType", None)
    if op:
        return str(op)
    t = uel.get_type(door)
    return str(getattr(t, "OperationType", None)) if t is not None and getattr(t, "OperationType", None) else None


def kernel_unit_factor(f, elements: list, threads: int = 4) -> float:
    """Metres per unit of the geometry kernel's output for this file: 1 when the kernel converts to metres (the normal
    case), the file's length unit when it does not (seen on a file that merges three IfcProject entities in feet).
    Decided from the placements of up to 20 elements: the kernel's translation against the same placement in file
    units (ifcopenshell.util.placement) and in metres."""
    import ifcopenshell.geom
    import ifcopenshell.util.placement as up
    unit = unit_scale(f)
    if abs(unit - 1.0) < 1e-12:
        return 1.0
    st = ifcopenshell.geom.settings()
    ratios = []
    for el in elements[:20]:
        try:
            sh = ifcopenshell.geom.create_shape(st, el)
            M = np.asarray(sh.transformation.matrix, float).reshape(4, 4).T if len(sh.transformation.matrix) == 16 \
                else np.vstack([np.asarray(sh.transformation.matrix, float).reshape(4, 3).T, [0, 0, 0, 1]])
            t_file = up.get_local_placement(el.ObjectPlacement)[:3, 3]
        except Exception:
            continue
        if np.linalg.norm(t_file) > 1.0:
            ratios.append(np.linalg.norm(M[:3, 3]) / np.linalg.norm(t_file))
    if not ratios:
        return 1.0
    r = float(np.median(ratios))
    if abs(r - 1.0) < 0.02:
        return unit                                         # kernel output in file units
    if abs(r - unit) < 0.02 * unit:
        return 1.0                                          # kernel output in metres
    raise RuntimeError(f"kernel translation / file placement = {r:.4f}, neither 1 nor the unit {unit}")


def view_rotation(cut: dict) -> tuple[float, tuple[float, float]]:
    """Rotation (degrees) of the drawing's x axis against the model's x axis, and the plan extent (width, height, m)
    in that view. The dominant wall direction is laid along the sheet; a further quarter turn is taken only when the
    plan then fits at a larger scale (smaller denominator of SCALES)."""
    a = dominant_angle_deg(cut) or 0.0
    gs = [w["geom"] for w in cut["walls"]] + [s["geom"] for s in cut["spaces"]]
    if not gs:
        return a, (0.0, 0.0)
    from shapely import affinity
    U = shapely.union_all(gs)

    def ext(deg):
        b = affinity.rotate(U, -deg, origin=(0, 0)).bounds
        return float(b[2] - b[0]), float(b[3] - b[1])
    a2 = a + 90.0 if a <= 0 else a - 90.0
    best = min(((choose_scale(ext(x)) or 10 ** 6, abs(x), x) for x in (a, a2)))
    return round(best[2], 3), ext(best[2])


# ------------------------------------------------------------------ own cut (ground truth)
def meshes(f, elements: list, threads: int = 4, factor: float = 1.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """GlobalId -> (vertices (n, 3) world metres, triangles (m, 3)) from the IFC library's triangulation.

    ``factor``: metres per unit of the geometry kernel's output (``kernel_unit_factor``), normally 1."""
    import ifcopenshell.geom
    if not elements:
        return {}
    st = ifcopenshell.geom.settings()
    st.set("use-world-coords", True)
    out = {}
    it = ifcopenshell.geom.iterator(st, f, threads, include=elements)
    if it.initialize():
        while True:
            sh = it.get()
            v = np.asarray(sh.geometry.verts, float).reshape(-1, 3) * factor
            fc = np.asarray(sh.geometry.faces, int).reshape(-1, 3)
            if len(v) and len(fc):
                out[sh.guid] = (v, fc)
            if not it.next():
                break
    return out


def slice_mesh(V: np.ndarray, F: np.ndarray, z: float, key_digits: int = 7):
    """Section of a triangle mesh with the plane z = const: the closed loops of the cut, filled by the even-odd
    rule, as a shapely (Multi)Polygon in model metres; None when the plane misses the mesh.

    Every mesh edge that crosses the plane gives one point, computed from the edge's lower vertex index to the
    higher one so that the two triangles sharing the edge give the same point; the segments of the crossed
    triangles are chained into loops by their end points rounded to ``key_digits`` decimals."""
    d = V[:, 2] - z
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)                # a vertex on the plane counts as above it
    s = d > 0
    sd = s[F]
    cnt = sd.sum(1)
    tri = F[(cnt == 1) | (cnt == 2)]
    if len(tri) == 0:
        return None
    pts_e = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = np.minimum(tri[:, a], tri[:, b]), np.maximum(tri[:, a], tri[:, b])
        ch = s[i] != s[j]
        t = d[i] / np.where(ch, d[i] - d[j], 1.0)
        p = V[i, :2] + (V[j, :2] - V[i, :2]) * t[:, None]
        pts_e.append((ch, p))
    segs = []
    for k in range(len(tri)):
        ps = [p[k] for ch, p in pts_e if ch[k]]
        if len(ps) == 2:
            segs.append((ps[0], ps[1]))
    if not segs:
        return None
    key = lambda p: (round(float(p[0]), key_digits), round(float(p[1]), key_digits))
    adj: dict = {}
    for n, (p, q) in enumerate(segs):
        adj.setdefault(key(p), []).append(n)
        adj.setdefault(key(q), []).append(n)
    used = np.zeros(len(segs), bool)
    loops = []
    for n0 in range(len(segs)):
        if used[n0]:
            continue
        used[n0] = True
        start, cur = key(segs[n0][0]), key(segs[n0][1])
        loop = [segs[n0][0], segs[n0][1]]
        while cur != start:
            nxt = None
            for m in adj.get(cur, ()):
                if not used[m]:
                    nxt = m
                    break
            if nxt is None:
                break                                       # open chain (non-manifold mesh): closed as it is
            used[nxt] = True
            p, q = segs[nxt]
            far = q if key(p) == cur else p
            loop.append(far)
            cur = key(far)
        if len(loop) >= 3:
            loops.append(loop)
    region = None
    for lp in loops:
        pg = Polygon(lp)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.area < 1e-10:
            continue
        region = pg if region is None else region.symmetric_difference(pg)
    if region is None or region.is_empty:
        return None
    region = region.buffer(0)
    return region if region.area >= MIN_SECTION_M2 else None


def polys(g) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and not p.is_empty]


def long_axis(g) -> np.ndarray:
    """Unit vector of the long side of the minimum rotated rectangle of a geometry."""
    r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = r[1] - r[0], r[2] - r[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return e / max(np.hypot(*e), 1e-12)


def own_cut(f, els: dict, z_cut: float, threads: int, factor: float = 1.0) -> dict:
    """The ground-truth cut of one storey in model metres: walls, columns, doors, windows, space sections."""
    parts = {cw.GlobalId: curtain_parts(cw) for cw in els["curtain_walls"]}
    openings = {e.GlobalId: opening_of(e) for e in els["doors"] + els["windows"]}
    elements = (els["walls"] + els["columns"] + els["doors"] + els["windows"] + els["spaces"]
            + [p for ps in parts.values() for p in ps] + [o for o in openings.values() if o is not None])
    M = meshes(f, elements, threads, factor)
    sec = {gid: slice_mesh(*vf, z_cut) for gid, vf in M.items()}
    out = {"walls": [], "columns": [], "doors": [], "windows": [], "spaces": [], "not_cut": {}}
    for w in els["walls"]:
        g = sec.get(w.GlobalId)
        if g is None:
            out["not_cut"].setdefault("walls", []).append(w.GlobalId)
            continue
        out["walls"].append({"globalid": w.GlobalId, "ifc_class": w.is_a(), "part": "cut", "geom": g})
    for cw in els["curtain_walls"]:
        gs = [sec.get(p.GlobalId) for p in parts[cw.GlobalId]] + [sec.get(cw.GlobalId)]
        gs = [g for g in gs if g is not None]
        if not gs:
            out["not_cut"].setdefault("curtain_walls", []).append(cw.GlobalId)
            continue
        out["walls"].append({"globalid": cw.GlobalId, "ifc_class": "IfcCurtainWall", "part": "curtain_cut",
                             "geom": shapely.union_all(gs)})
    for c in els["columns"]:
        g = sec.get(c.GlobalId)
        if g is None:
            out["not_cut"].setdefault("columns", []).append(c.GlobalId)
            continue
        out["columns"].append({"globalid": c.GlobalId, "ifc_class": c.is_a(), "geom": g})
    wall_geom = {w["globalid"]: w["geom"] for w in out["walls"]}
    for key in ("doors", "windows"):
        for e in els[key]:
            body = sec.get(e.GlobalId)
            if body is None:                                   # the element is not cut by the plane: not drawn
                out["not_cut"].setdefault(key, []).append(e.GlobalId)
                continue
            op = openings.get(e.GlobalId)
            og = sec.get(op.GlobalId) if op is not None else None
            ext = og if og is not None else body
            host = host_of(e)
            hg = wall_geom.get(host.GlobalId) if host is not None else None
            u = long_axis(hg) if hg is not None else long_axis(ext)
            n = np.array([-u[1], u[0]])
            P = np.asarray([q for pg in polys(ext) for q in pg.exterior.coords])
            Pb = np.asarray([q for pg in polys(body) for q in pg.exterior.coords])
            c = P.mean(axis=0)
            su, sn = (P - c) @ u, (Pb - c) @ n
            rec = {"globalid": e.GlobalId, "ifc_class": e.is_a(), "u": u.tolist(),
                   "a": (c + su.min() * u).tolist(), "b": (c + su.max() * u).tolist(),
                   "width_m": float(su.max() - su.min()), "extent_source": "opening" if og is not None else "body",
                   "host_globalid": host.GlobalId if host is not None else None,
                   "depth": [float(sn.min()), float(sn.max())], "centre": c.tolist()}
            if key == "doors":
                rec["operation"] = door_operation(e)
            out[key].append(rec)
    for s in els["spaces"]:
        g = sec.get(s.GlobalId)
        if g is not None:
            out["spaces"].append({"globalid": s.GlobalId, "geom": g})
    return out


def extent_m(cut: dict) -> tuple[float, float, float, float] | None:
    gs = [w["geom"] for w in cut["walls"]] + [s["geom"] for s in cut["spaces"]]
    if not gs:
        return None
    return tuple(float(v) for v in shapely.union_all(gs).bounds)


def choose_scale(wh: tuple | None) -> int | None:
    """The largest drawing (smallest denominator of SCALES) whose plan extent (width, height in m, in the view's
    axes) fits the drawing area minus PAD_MM on each side."""
    if wh is None or not wh[0]:
        return None
    w, h = wh
    aw, ah = DRAW_RECT_MM[0] - 2 * PAD_MM, DRAW_RECT_MM[1] - 2 * PAD_MM
    for den in SCALES:
        if w * 1000.0 / den <= aw and h * 1000.0 / den <= ah:
            return den
    return None


def dominant_angle_deg(cut: dict) -> float | None:
    """Length-weighted dominant wall direction (degrees in [-45, 45)) of the cut walls."""
    acc = np.zeros(2)
    for w in cut["walls"]:
        u = long_axis(w["geom"])
        ang = math.atan2(u[1], u[0]) * 4.0                  # 90-degree periodic
        L = w["geom"].minimum_rotated_rectangle.length / 2.0
        acc += L * np.array([math.cos(ang), math.sin(ang)])
    if not acc.any():
        return None
    return round(math.degrees(math.atan2(acc[1], acc[0])) / 4.0, 3)


# ------------------------------------------------------------------ the serializer
def serializer_settings(z_k: float, scale_den: int, angle_deg: float, factor: float) -> dict:
    """Every setting passed to the IFC library's SVG serializer and to its geometry iterator (lengths in the kernel's
    units, metres unless ``factor`` != 1)."""
    a = math.radians(angle_deg)
    return {"geometry": {"ELEMENT_HIERARCHY": True, "dimensionality": "SURFACES_AND_SOLIDS",
                         "iterator-output": "NATIVE", "apply-default-materials": True},
            "serializer": {"addDrawing": {"pos": [0.0, 0.0, round(z_k, 6)], "dir": [0.0, 0.0, 1.0],
                                          "ref": [round(math.cos(a), 9), round(math.sin(a), 9), 0.0], "name": "plan",
                                          "include_projection": False},
                           "setWithoutStoreys": True, "setPolygonal": True, "setUseNamespace": True,
                           "setAlwaysProject": False, "setBoundingRectangle": list(DRAW_RECT_MM),
                           "setScale": f"{factor}/{scale_den}", "setPrintSpaceNames": True,
                           "setPrintSpaceAreas": False, "setDrawDoorArcs": True, "setNoCSS": False,
                           "setUnifyInputs": True, "setMirrorY": False, "setDrawStoreyHeights": "none",
                           "setUsePrefiltering": True, "setUseHlrPoly": False, "setProfileThreshold": -1},
            "kernel_unit_factor_m": factor, "view_rotation_deg": angle_deg,
            "iterator_include": "the storey's walls, curtain walls and their parts, columns, doors, windows and spaces "
                                "(IfcOpeningElement excluded)", "iterator_threads": 1,
            "style_sheet": "the serializer's own (setNoCSS false)"}


def serialize_svg(f, include: list, z_k: float, scale_den: int, angle_deg: float = 0.0, factor: float = 1.0,
                  threads: int = 4) -> str:
    """The serializer's SVG of one horizontal section at kernel height z_k, x axis turned by angle_deg."""
    import ifcopenshell
    import ifcopenshell.geom
    W = ifcopenshell.ifcopenshell_wrapper
    gs = ifcopenshell.geom.settings(ELEMENT_HIERARCHY=True)
    gs.set("dimensionality", W.SURFACES_AND_SOLIDS)
    gs.set("iterator-output", W.NATIVE)
    gs.set("apply-default-materials", True)
    buf = ifcopenshell.geom.serializers.buffer()
    sr = ifcopenshell.geom.serializers.svg(buf, gs, ifcopenshell.geom.serializer_settings())
    sr.setFile(f)
    a = math.radians(angle_deg)
    sr.addDrawing((0.0, 0.0, float(z_k)), (0.0, 0.0, 1.0), (math.cos(a), math.sin(a), 0.0), "plan", False)
    sr.setWithoutStoreys(True)
    sr.setPolygonal(True)
    sr.setUseNamespace(True)
    sr.setAlwaysProject(False)
    sr.setBoundingRectangle(*DRAW_RECT_MM)
    sr.setScale(factor / scale_den)
    sr.setPrintSpaceNames(True)
    sr.setPrintSpaceAreas(False)
    sr.setDrawDoorArcs(True)
    sr.setNoCSS(False)
    sr.setUnifyInputs(True)
    sr.setMirrorY(False)
    sr.setDrawStoreyHeights(0)
    sr.setUsePrefiltering(True)
    sr.setUseHlrPoly(False)
    sr.setProfileThreshold(-1)
    # one iterator thread: the SVG lists elements in the order they are written, so a parallel iterator would change
    # the drawing order (and the overlap of fills) from run to run
    it = ifcopenshell.geom.iterator(gs, f, 1, include=include)
    for elem in it:
        sr.write(elem)
    sr.finalize()
    return buf.get_value()


# ------------------------------------------------------------------ SVG reading
_TOK = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z]")


def parse_path(d: str) -> list[tuple[np.ndarray, bool]]:
    """Subpaths of an SVG path with M, L, H, V, Z commands (absolute or relative): [(points (n, 2), closed)]."""
    toks = _TOK.findall(d)
    out, cur, closed = [], [], False
    pos = np.zeros(2)
    start = np.zeros(2)
    cmd = None
    i = 0

    def flush():
        nonlocal cur, closed
        if cur:
            out.append((np.asarray(cur, float), closed))
        cur, closed = [], False

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    closed = True
                    pos = start.copy()
                flush()
                continue
            if cmd not in "MLHVmlhv":
                raise ValueError(f"unsupported path command {cmd}")
            continue
        if cmd is None:
            raise ValueError("path data without a command")
        if cmd in "Mm":
            p = np.array([float(toks[i]), float(toks[i + 1])]) + (pos if cmd == "m" else 0)
            i += 2
            flush()
            cur, start, pos = [p], p.copy(), p
            cmd = "l" if cmd == "m" else "L"                   # following pairs are line-tos
            continue
        if cmd in "Ll":
            p = np.array([float(toks[i]), float(toks[i + 1])]) + (pos if cmd == "l" else 0)
            i += 2
        elif cmd in "Hh":
            p = np.array([float(toks[i]) + (pos[0] if cmd == "h" else 0), pos[1]])
            i += 1
        else:
            p = np.array([pos[0], float(toks[i]) + (pos[1] if cmd == "v" else 0)])
            i += 1
        if not cur:
            cur = [pos.copy()]
        cur.append(p)
        pos = p
    flush()
    out = [(p, c or (len(p) > 2 and np.allclose(p[0], p[-1]))) for p, c in out]
    return out


def parse_css(text: str) -> list[tuple[list[list[tuple[str | None, list[str]]]], dict, tuple]]:
    """Rules of a style sheet with type, class and descendant selectors: [(selector, declarations, specificity)].

    A selector is a list of compound selectors (outermost first), each (type or None, [classes])."""
    text = re.sub(r"/\*.*?\*/", "", text.replace("<![CDATA[", "").replace("]]>", ""), flags=re.S)
    rules, order = [], 0
    for sel_list, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text):
        decl = {}
        for item in body.split(";"):
            if ":" in item:
                k, v = item.split(":", 1)
                decl[k.strip()] = v.strip()
        for sel in sel_list.split(","):
            comps = []
            for c in sel.split():
                m = re.fullmatch(r"([A-Za-z][\w-]*)?((?:\.[\w-]+)*)", c)
                if not m:
                    comps = None
                    break
                comps.append((m.group(1), [x for x in m.group(2).split(".") if x]))
            if comps:
                spec = (sum(len(c[1]) for c in comps), sum(c[0] is not None for c in comps), order)
                rules.append((comps, decl, spec))
                order += 1
    return rules


def _compound_match(comp, tag: str, classes: set) -> bool:
    t, cl = comp
    return (t is None or t == tag) and all(c in classes for c in cl)


def _selector_match(comps, chain: list[tuple[str, set]]) -> bool:
    """chain = [(tag, classes)] from the root to the element; descendant combinators only."""
    if not _compound_match(comps[-1], *chain[-1]):
        return False
    k = len(chain) - 2
    for comp in reversed(comps[:-1]):
        while k >= 0 and not _compound_match(comp, *chain[k]):
            k -= 1
        if k < 0:
            return False
        k -= 1
    return True


def computed_style(rules, chain: list[tuple[str, set]]) -> dict:
    """Declarations applying to the last element of chain, cascade by specificity then order."""
    hits = sorted((r for r in rules if _selector_match(r[0], chain)), key=lambda r: r[2])
    out = {}
    for _, decl, _ in hits:
        out.update(decl)
    return out


def colour(v: str | None) -> float | None:
    """Grey level 0-255 of a CSS colour (luma of an RGB colour), None for 'none'."""
    if v is None:
        return 0.0
    v = v.strip().lower()
    if v in ("none", "transparent"):
        return None
    named = {"black": 0.0, "white": 255.0, "grey": 128.0, "gray": 128.0}
    if v in named:
        return named[v]
    if v.startswith("#"):
        h = v[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
        return 0.299 * r + 0.587 * g + 0.114 * b
    m = re.fullmatch(r"rgb\(([^)]*)\)", v)
    if m:
        r, g, b = (float(x) for x in m.group(1).split(",")[:3])
        return 0.299 * r + 0.587 * g + 0.114 * b
    raise ValueError(f"unsupported colour {v!r}")


def _num(v, default: float) -> float:
    if v is None:
        return default
    m = re.match(r"[-+]?(?:\d+\.?\d*|\.\d+)", str(v))
    return float(m.group(0)) if m else default


def read_svg(svg_text: str) -> dict:
    """The section drawing of a serializer SVG: its matrix3, plane, and the drawable items in document order.

    Items: {"kind": "path", "subpaths", "fill", "fill_opacity", "fill_rule", "stroke", "stroke_width",
    "stroke_opacity", "guid", "cls", "stroke_added"} or {"kind": "text", "lines": [(x, y, text)], "font_size", "fill",
    "anchor", "guid", "cls"}; coordinates in SVG user units (mm)."""
    root = ET.fromstring(svg_text)
    css = "".join(s.text or "" for s in root.iter(SVG_NS + "style"))
    rules = parse_css(css)
    sec = [g for g in root.iter(SVG_NS + "g") if g.get(IFC_NS + "plane")]
    if len(sec) != 1:
        raise ValueError(f"expected one section group, found {len(sec)}")
    sec = sec[0]
    items = []

    def visit(el, chain, guid, cls):
        tag = el.tag.replace(SVG_NS, "")
        classes = set((el.get("class") or "").split())
        ch = chain + [(tag, classes)]
        g2 = el.get(IFC_NS + "guid") or guid
        c2 = (el.get("class") or cls) if tag == "g" else cls
        if tag == "path":
            st = computed_style(rules, ch)
            fill = colour(st.get("fill"))
            stroke = colour(st["stroke"]) if "stroke" in st else None
            added = False
            if fill is None and stroke is None:
                stroke, added = colour(INVISIBLE_STROKE), True
            items.append({"kind": "path", "subpaths": parse_path(el.get("d") or ""), "fill": fill,
                          "fill_opacity": _num(st.get("fill-opacity"), 1.0), "fill_rule": st.get("fill-rule", "nonzero"),
                          "stroke": stroke, "stroke_width": _num(st.get("stroke-width"), 1.0),
                          "stroke_opacity": _num(st.get("stroke-opacity"), 1.0) * _num(st.get("opacity"), 1.0),
                          "guid": g2, "cls": c2, "stroke_added": added})
        elif tag == "text":
            st = computed_style(rules, ch)
            fs = _num(st.get("font-size"), 16.0)
            x0, y = float(el.get("x", 0)), float(el.get("y", 0))
            lines = []
            if (el.text or "").strip():
                lines.append((x0, y, el.text.strip()))
            for ts in el.findall(SVG_NS + "tspan"):
                x = float(ts.get("x", x0))
                dy = ts.get("dy")
                if dy:
                    y += _num(dy, 0.0) * (fs if dy.strip().endswith("em") else 1.0)
                if (ts.text or "").strip():
                    lines.append((x, y, ts.text.strip()))
            items.append({"kind": "text", "lines": lines, "font_size": fs, "fill": colour(st.get("fill")),
                          "anchor": el.get("text-anchor", "start"), "guid": g2, "cls": c2})
        for c in el:
            visit(c, ch, g2, c2)

    def chain_to(target):
        path = []

        def find(el, acc):
            acc = acc + [el]
            if el is target:
                path.extend(acc)
                return True
            return any(find(c, acc) for c in el)
        find(root, [])
        return [(e.tag.replace(SVG_NS, ""), set((e.get("class") or "").split())) for e in path[:-1]]

    for c in sec:
        visit(c, chain_to(sec) + [("g", set((sec.get("class") or "").split()))], None, None)
    m3 = np.asarray(json.loads(sec.get(IFC_NS + "matrix3")), float)
    plane = np.asarray(json.loads(sec.get(IFC_NS + "plane")), float)
    vb = [float(v) for v in root.get("viewBox", "0 0 0 0").split()]
    return {"matrix3": m3, "plane": plane, "items": items, "viewbox": vb, "rules_n": len(rules)}


def drawing_plane(angle_deg: float, z_k: float) -> np.ndarray:
    """4 x 4 placement of the drawing plane passed to addDrawing (x axis turned by angle_deg, origin (0, 0, z_k))."""
    a = math.radians(angle_deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0, 0.0], [math.sin(a), math.cos(a), 0.0, 0.0],
                     [0.0, 0.0, 1.0, z_k], [0.0, 0.0, 0.0, 1.0]])


def model_to_svg(m3: np.ndarray, plane: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """2 x 3 affine model (x, y) in metres -> SVG mm of the section drawing.

    As the IFC library's own drawing module inverts it: a world point in kernel units (metres / factor) goes into the
    drawing plane's frame (inverse of the plane), its local y is negated, and ``ifc:matrix3`` maps (x, -y, 1) to the
    SVG.  ``plane`` is the exact plane passed to the serializer (``drawing_plane``): the SVG's ``ifc:plane`` prints
    the rotation to 6 decimals, which on georeferenced coordinates (10^6 m) moves the drawing by metres.  The affine
    is written in closed form (no differences of large numbers)."""
    Pinv = np.linalg.inv(plane)
    F = np.diag([1.0, -1.0])
    L = m3[:2, :2] @ F @ Pinv[:2, :2] / factor
    t = m3[:2, :2] @ F @ (Pinv[:2, 2] * plane[2, 3] + Pinv[:2, 3]) + m3[:2, 2]
    return np.hstack([L, t[:, None]])


def svg_to_px() -> np.ndarray:
    """2 x 3 affine SVG mm -> sheet px (corner origin): the drawing rectangle placed inside the frame."""
    return np.array([[MM, 0.0, FRAME_MM[0] * MM], [0.0, MM, FRAME_MM[1] * MM]], float)


def compose(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A . B for 2 x 3 affines (B first)."""
    A3 = np.vstack([A, [0, 0, 1]])
    B3 = np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def apply(A: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 2)
    return p @ A[:, :2].T + A[:, 2]


# ------------------------------------------------------------------ rasterization
SUB = 16                                                  # OpenCV fractional bits 4 -> 1/16 px


def _composite(canvas: np.ndarray, mask: np.ndarray, x0: int, y0: int, grey: float, alpha: float) -> None:
    h, w = mask.shape
    a = (mask.astype(np.float32) / 255.0) * float(alpha)
    sub = canvas[y0:y0 + h, x0:x0 + w]
    sub *= 1.0 - a
    sub += a * float(grey)


def _crop(pts_list: list[np.ndarray], pad: float, W: int, H: int):
    allp = np.vstack(pts_list)
    x0 = max(0, int(math.floor(allp[:, 0].min() - pad)))
    y0 = max(0, int(math.floor(allp[:, 1].min() - pad)))
    x1 = min(W, int(math.ceil(allp[:, 0].max() + pad)) + 1)
    y1 = min(H, int(math.ceil(allp[:, 1].max() + pad)) + 1)
    return x0, y0, x1, y1


def draw_path(canvas: np.ndarray, it: dict, A: np.ndarray) -> None:
    H, W = canvas.shape
    sub = [(apply(A, p) - 0.5, c) for p, c in it["subpaths"] if len(p) >= 2]   # corner origin -> OpenCV centres
    if not sub:
        return
    lw = max(1, int(round(it["stroke_width"] * MM))) if it["stroke"] is not None else 0
    x0, y0, x1, y1 = _crop([p for p, _ in sub], lw + 2, W, H)
    if x1 <= x0 or y1 <= y0:
        return
    off = np.array([x0, y0], float)
    if it["fill"] is not None and it["fill_opacity"] > 0:
        rings = [np.round((p - off) * SUB).astype(np.int32) for p, _ in sub if len(p) >= 3]
        if rings:
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m, rings, 255, lineType=cv2.LINE_AA, shift=4)
            _composite(canvas, m, x0, y0, it["fill"], it["fill_opacity"])
    if it["stroke"] is not None and it["stroke_opacity"] > 0:
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for p, closed in sub:
            q = np.round((p - off) * SUB).astype(np.int32)
            cv2.polylines(m, [q], bool(closed), 255, thickness=lw, lineType=cv2.LINE_AA, shift=4)
        _composite(canvas, m, x0, y0, it["stroke"], it["stroke_opacity"])


_FONTS: dict = {}


def draw_text(canvas: np.ndarray, it: dict, A: np.ndarray) -> list[dict]:
    """Set the lines of one text item; returns the pixel boxes of the lines drawn."""
    if it["fill"] is None or not it["lines"]:
        return []
    H, W = canvas.shape
    size = max(1, int(round(it["font_size"] * MM)))
    font = _FONTS.get(size) or _FONTS.setdefault(size, ImageFont.truetype(FONT_PATH, size))
    anchor = {"middle": "ms", "end": "rs"}.get(it["anchor"], "ls")
    boxes = []
    for x, y, s in it["lines"]:
        px, py = apply(A, [x, y])[0]
        l, t, r, b = font.getbbox(s, anchor=anchor)
        x0, y0 = int(math.floor(px + l)) - 2, int(math.floor(py + t)) - 2
        x1, y1 = int(math.ceil(px + r)) + 2, int(math.ceil(py + b)) + 2
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(img).text((px - x0, py - y0), s, fill=255, font=font, anchor=anchor)
        m = np.asarray(img)[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        _composite(canvas, m, cx0, cy0, it["fill"], 1.0)
        boxes.append({"text": s, "box_px": [x0, y0, x1, y1], "anchor_px": [round(float(px), 2), round(float(py), 2)]})
    return boxes


def draw_frame(canvas: np.ndarray) -> None:
    x0, y0, x1, y1 = (v * MM for v in FRAME_MM)
    ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - 0.5
    m = np.zeros(canvas.shape, np.uint8)
    cv2.polylines(m, [np.round(ring * SUB).astype(np.int32)], True, 255,
                  thickness=max(1, int(round(FRAME_LINE_MM * MM))), lineType=cv2.LINE_AA, shift=4)
    _composite(canvas, m, 0, 0, 0.0, 1.0)


def rasterize(svg: dict) -> tuple[np.ndarray, dict]:
    """The grey sheet (uint8, H_PX x W_PX) of a read SVG, with the frame; returns the image and drawing facts."""
    canvas = np.full((H_PX, W_PX), 255.0, np.float32)
    draw_frame(canvas)
    A = svg_to_px()
    texts = []
    n_paths = n_added = 0
    for it in svg["items"]:
        if it["kind"] == "path":
            draw_path(canvas, it, A)
            n_paths += 1
            n_added += int(it["stroke_added"])
        else:
            for b in draw_text(canvas, it, A):
                texts.append(dict(b, guid=it["guid"], cls=it["cls"]))
    img = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    return img, {"paths": n_paths, "paths_stroke_added": n_added, "text_lines": len(texts), "texts": texts}


def ink_inside_frame(img: np.ndarray) -> dict:
    """Bounding box (px) of the ink strictly inside the frame line and whether it keeps clear of the frame."""
    x0, y0, x1, y1 = (int(round(v * MM)) for v in FRAME_MM)
    lw = int(round(FRAME_LINE_MM * MM)) + 3
    inner = img[y0 + lw:y1 - lw, x0 + lw:x1 - lw]
    ys, xs = np.nonzero(inner < 200)
    if len(xs) == 0:
        return {"ink_box_px": None, "clear_of_frame": True}
    box = [int(xs.min()) + x0 + lw, int(ys.min()) + y0 + lw, int(xs.max()) + x0 + lw, int(ys.max()) + y0 + lw]
    # ink outside the frame (beyond the frame line) must not exist
    outside = img.copy()
    outside[y0 - lw:y1 + lw, x0 - lw:x1 + lw] = 255
    return {"ink_box_px": box, "clear_of_frame": bool((outside < 200).sum() == 0)}


# ------------------------------------------------------------------ map.json
def _r2(p) -> list[float]:
    return [round(float(p[0]), 2), round(float(p[1]), 2)]


def ring_px(A: np.ndarray, ring) -> list[list[float]]:
    pts = np.asarray(ring.coords)[:-1]
    return [_r2(q) for q in apply(A, pts)]


def build_map(cut: dict, A: np.ndarray, texts: list[dict], sheet: dict) -> dict:
    """map.json in the benchmark's schema from the own cut (model metres) and the model -> sheet affine A."""
    prims = []

    def add(p):
        p["id"] = len(prims)
        prims.append(p)

    for w in cut["walls"]:
        for pg in polys(w["geom"]):
            add({"kind": "wall_outline", "globalid": w["globalid"], "points_px": ring_px(A, pg.exterior),
                 "holes_px": [ring_px(A, h) for h in pg.interiors], "ifc_class": w["ifc_class"],
                 "part": w["part"], "closed": True})
    for c in cut["columns"]:
        for pg in polys(c["geom"]):
            add({"kind": "column", "globalid": c["globalid"], "points_px": ring_px(A, pg.exterior),
                 "ifc_class": c["ifc_class"], "closed": True})
    for d in cut["doors"]:
        add({"kind": "door_leaf", "globalid": d["globalid"], "points_px": [_r2(q) for q in apply(A, [d["a"], d["b"]])],
             "ifc_class": d["ifc_class"], "operation": d.get("operation"), "width_m": round(d["width_m"], 4),
             "extent_source": d["extent_source"]})
    for wn in cut["windows"]:
        u, c = np.asarray(wn["u"]), np.asarray(wn["centre"])
        n = np.array([-u[1], u[0]])
        a, b = np.asarray(wn["a"]), np.asarray(wn["b"])
        lo, hi = wn["depth"]
        corners = [a + lo * n, b + lo * n, b + hi * n, a + hi * n]
        add({"kind": "window", "globalid": wn["globalid"], "points_px": [_r2(q) for q in apply(A, corners)],
             "ifc_class": wn["ifc_class"], "part": "frame", "closed": True, "width_m": round(wn["width_m"], 4),
             "extent_source": wn["extent_source"]})
    names: dict[str, list] = {}
    for t in texts:
        if t["cls"] and "IfcSpace" in t["cls"].split() and t.get("guid"):
            names.setdefault(t["guid"], []).append(t)
    for gid, ts in names.items():
        add({"kind": "room_name", "globalid": gid, "text": " | ".join(t["text"] for t in ts),
             "points_px": [t["anchor_px"] for t in ts], "box_px": [t["box_px"] for t in ts]})
    stats = {"walls_cut": sum(1 for w in cut["walls"] if w["part"] == "cut"), "walls_below_cut": 0,
             "curtain_walls": sum(1 for w in cut["walls"] if w["part"] != "cut"), "columns": len(cut["columns"]),
             "doors": len(cut["doors"]), "door_subframes": 0, "windows": len(cut["windows"]), "window_subframes": 0,
             "spaces_labelled": len(names), "spaces_label_outside_room": 0, "spaces_dropped_label": 0, "tags": 0,
             "tags_overlapping": 0, "grids_axes": 0}
    return {"sheet": sheet, "primitives": prims, "stats": stats,
            "skipped": {k: len(v) for k, v in cut["not_cut"].items()}, "timing_s": None}


# ------------------------------------------------------------------ one storey
def ifc_source(ifc_path: Path, factor: float, threads: int):
    """The opened IFC for ``l5.render.gt_writer.write_gt``: the package's IfcSource with two changes to its spaces.
    (1) Only the spaces that this script's own cut finds at the section plane are kept (``keep`` per storey, set by
    render_storey), as for walls, columns, doors and windows: a space assigned to the storey but lying at another
    height is neither drawn nor counted. (2) The footprints (from the geometry kernel) are scaled to metres when the
    kernel's output is not in metres."""
    from shapely import affinity
    from l5.build.state_from_map import SPACE_MIN_AREA_M2, IfcSource, ifc_spaces

    class CutSpacesSource(IfcSource):
        keep: dict = {}

        def spaces(self, storey_gid: str) -> list[dict]:
            if storey_gid not in self._spaces:
                sp = [x for x in ifc_spaces(self.file, storey_gid, self.threads)
                      if x["globalid"] in self.keep.get(storey_gid, set())]
                if factor != 1.0:
                    for x in sp:
                        x["geom"] = affinity.scale(x["geom"], factor, factor, origin=(0, 0))
                    sp = [x for x in sp if x["geom"].area >= SPACE_MIN_AREA_M2]
                self._spaces[storey_gid] = sp
            return self._spaces[storey_gid]
    src = CutSpacesSource(str(ifc_path), threads)
    src.keep = {}
    return src


def render_storey(f, ifc_path: Path, b: dict, storey, index: int, out_root: Path, noises: list[str], seed: int,
                  threads: int, params, params_sha1: str, script_sha1: str, factor: float, src) -> dict:
    from l5.render.gt_writer import write_gt
    t0 = time.time()
    unit = unit_scale(f)
    z0 = storey_z(storey, unit)
    z_cut = z0 + CUT_HEIGHT_M
    z_k = z_cut / factor
    els = storey_elements(f, storey)
    cut = own_cut(f, els, z_cut, threads, factor)
    src.keep[storey.GlobalId] = {x["globalid"] for x in cut["spaces"]}
    src._spaces.pop(storey.GlobalId, None)
    angle, wh = view_rotation(cut)
    den = choose_scale(wh)
    if den is None:
        return {"not_rendered": {"building": b["id"], "storey_index": index, "storey": storey.Name, "tier": "tier0",
                                 "scale": max(SCALES), "status": "does_not_fit",
                                 "extent_m": [round(wh[0], 3), round(wh[1], 3)],
                                 "reason": f"plan extent {[round(v, 2) for v in wh]} m exceeds the drawing area at "
                                           f"1:{max(SCALES)}"}}
    include = (els["walls"] + els["curtain_walls"] + [p for cw in els["curtain_walls"] for p in curtain_parts(cw)]
               + els["columns"] + els["doors"] + els["windows"] + els["spaces"])
    svg_text = serialize_svg(f, include, z_k, den, angle, factor, threads)
    svg = read_svg(svg_text)
    m3, plane = svg["matrix3"], svg["plane"]
    if abs(m3[0, 0] - 1000.0 * factor / den) > 1e-6 or abs(m3[1, 1] - 1000.0 * factor / den) > 1e-6:
        raise RuntimeError(f"serializer scale {m3[0, 0]} differs from {factor}/{den}")
    P = drawing_plane(angle, z_k)
    if np.abs(plane - P).max() > 2e-6:
        raise RuntimeError(f"serializer plane {plane.tolist()} differs from the plane passed {P.tolist()}")
    m2s = model_to_svg(m3, P, factor)
    s2p = svg_to_px()
    A = compose(s2p, m2s)
    img, facts = rasterize(svg)
    # tier1 when the serializer printed space names (it does not on a turned drawing plane), else tier0
    tier = "tier1" if any(t["cls"] and "IfcSpace" in t["cls"].split() for t in facts["texts"]) else "tier0"
    fit = ink_inside_frame(img)
    ppm = float(math.hypot(A[0, 0], A[1, 0]))
    A3 = np.vstack([A, [0, 0, 1]])
    sheet = {"storey": storey.Name, "storey_globalid": storey.GlobalId, "storey_index": index,
             "storey_elevation_m": round(z0, 4), "cut_height_m": CUT_HEIGHT_M, "cut_z_m": round(z_cut, 4),
             "scale": f"1:{den}", "scale_denominator": den, "origin_xy_m": None, "px_per_m": round(ppm, 6),
             "rotation_deg": angle, "model_to_px": A.tolist(),
             "px_to_model": np.linalg.inv(A3)[:2].tolist(),
             "transform": "px = model_to_px . (x, y, 1), model metres; model_to_px = svg_to_px . model_to_svg; "
                          "model_to_svg = ifc:matrix3 . flip(y) . inverse(ifc:plane) on kernel units",
             "model_to_svg": m2s.tolist(), "svg_to_px": s2p.tolist(),
             "kernel_unit_factor_m": factor, "image_size_px": [W_PX, H_PX], "dpi": DPI, "paper": "A3 landscape",
             "svg_units_per_px": round(1.0 / MM, 6), "style": tier, "ifc": ifc_path.name, "ifc_sha1": b["ifc_sha1"],
             "schema": f.schema, "frame_reused_from": None, "units": "m",
             "drawn_by": "render_independent.py (IfcOpenShell SVG serializer)"}
    m = build_map(cut, A, facts["texts"], sheet)        # no timing in map.json, so that it is reproducible
    seconds = round(time.time() - t0, 2)
    clean_map_sha1 = sha1_bytes(json.dumps(m, indent=1).encode())
    sdir = out_root / b["id"] / f"storey_{index}" / tier / str(den)
    gid_drawn = {it["guid"] for it in svg["items"] if it.get("guid")}
    render_rec = {"building": b["id"], "storey_index": index, "tier": tier, "scale": den, "storey_name": storey.Name,
                  "storey_globalid": storey.GlobalId, "licence": b.get("licence"), "source": b.get("source"),
                  "split": "independent", "ifc_name": ifc_path.name, "ifc_sha1": b["ifc_sha1"],
                  "renderer_sha1": script_sha1, "clean_map_sha1": clean_map_sha1,
                  "drawing_program": "IfcOpenShell SVG serializer (ifcopenshell.geom.serializers.svg)",
                  "serializer_settings": serializer_settings(z_k, den, angle, factor),
                  "svg_sha1": sha1_bytes(svg_text.encode()),
                  "rasterization": {"reader": "render_independent.read_svg (M, L, H, V, Z; class/type CSS selectors)",
                                    "fill_and_stroke": "OpenCV fillPoly/polylines, LINE_AA, 4 fractional bits",
                                    "text": f"PIL, {Path(FONT_PATH).name}, size = CSS font-size x {MM:.4f} px/mm",
                                    "invisible_path_stroke": INVISIBLE_STROKE, "paths": facts["paths"],
                                    "paths_stroke_added": facts["paths_stroke_added"],
                                    "text_lines": facts["text_lines"], "svg_rules": svg["rules_n"],
                                    "page_frame": {"frame_mm": list(FRAME_MM), "line_mm": FRAME_LINE_MM,
                                                   "layout": "ISO 5457"}},
                  "renderer": {"storey": storey.Name, "scale": f"1:{den}", "rotation": angle,
                               "primitives": len(m["primitives"]), "stats": m["stats"],
                               "skipped": sum(m["skipped"].values()), "seconds": seconds,
                               "wall_seconds": seconds, "scale_denominator": den,
                               "fit": {"fits": bool(fit["clear_of_frame"]),
                                       "extent_m": [round(wh[0], 3), round(wh[1], 3)],
                                       "extent_mm": [round(wh[0] * 1000 / den, 1), round(wh[1] * 1000 / den, 1)],
                                       "scale_denominator": den, **fit},
                               "elements": {k: len(v) for k, v in els.items()},
                               "not_cut": {k: len(v) for k, v in cut["not_cut"].items()},
                               "serializer_drawn_globalids": len(gid_drawn)}}
    sheets = []
    for n in noises:
        nd = sdir / n
        nd.mkdir(parents=True, exist_ok=True)
        s_seed = derive_seed(seed, b["id"], index, tier, den, n)
        write_noised_sheet(img, m, render_rec, n, s_seed, nd, params, params_sha1)
        (nd / "sheet.svg").write_text(svg_text)
        write_gt(nd, ifc_path, threads=threads, force=True, ifc_source=src)
        sheets.append(sheet_record(nd, out_root))
    return {"sheets": sheets, "seconds": round(time.time() - t0, 1), "scale": den, "tier": tier, "angle": angle}


# ------------------------------------------------------------------ driver
def run(manifest: Path, out_root: Path, noises: list[str], seed: int = 0, threads: int = 4,
        only: str | None = None) -> dict:
    import ifcopenshell
    out_root.mkdir(parents=True, exist_ok=True)
    params, params_sha1 = load_params()
    script_sha1 = sha1_file(Path(__file__))
    data = json.loads(manifest.read_text())
    sheets, nr, errors = [], [], []
    for b in data["buildings"]:
        if only and b["id"] != only:
            continue
        ifc_path = Path(b["ifc_path"])
        if sha1_file(ifc_path) != b["ifc_sha1"]:
            raise RuntimeError(f"{ifc_path}: SHA-1 differs from the manifest")
        f = ifcopenshell.open(str(ifc_path))
        order = storeys_sorted(f)
        walls = [w for s in b["storeys"] for w in storey_elements(f, f.by_guid(s["globalid"]))["walls"][:5]]
        factor = kernel_unit_factor(f, walls, threads)
        src = ifc_source(ifc_path, factor, threads)
        log.info("%s: kernel unit factor %s m", b["id"], factor)
        for s in b["storeys"]:
            st = f.by_guid(s["globalid"])
            idx = order.index(st)
            try:
                r = render_storey(f, ifc_path, b, st, idx, out_root, noises, seed, threads, params, params_sha1,
                                  script_sha1, factor, src)
            except Exception as e:  # one storey's failure must not stop the others
                log.exception("storey %s %s", b["id"], s["globalid"])
                errors.append({"building": b["id"], "storey_globalid": s["globalid"], "error": repr(e)[:400]})
                continue
            if "not_rendered" in r:
                rec = r["not_rendered"]
                d = out_root / b["id"] / f"storey_{idx}" / rec["tier"] / str(rec["scale"])
                d.mkdir(parents=True, exist_ok=True)
                (d / "not_rendered.json").write_text(json.dumps(rec, indent=1))
                nr.append(rec)
            else:
                sheets += r["sheets"]
                log.info("%s storey %d (%s): 1:%d %s, view rotation %.2f deg, %d sheets, %.1f s", b["id"], idx,
                         st.Name, r["scale"], r["tier"], r["angle"], len(r["sheets"]), r["seconds"])
    n_index = _merge_jsonl(out_root / "index.jsonl", sheets, sheet_key)
    if not (out_root / "not_rendered.jsonl").exists():
        (out_root / "not_rendered.jsonl").write_text("")
    n_nr = _merge_jsonl(out_root / "not_rendered.jsonl", nr, _nr_key)
    return {"sheets": len(sheets), "index_lines": n_index, "not_rendered": n_nr, "errors": errors}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noises", default="clean,printscan")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default=None, help="one building id")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = run(Path(a.manifest), Path(a.out), a.noises.split(","), a.seed, a.threads, a.only)
    print(json.dumps(s, indent=1))
    return 1 if s["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
