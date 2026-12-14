"""Rasterisation of a geometry-v1 plan onto the canvas-1024-v1 label map, and element geometries.

Input frame: the sheet frame (sheet pixels, x right, y down). Output frame: the canvas frame of
the CubiCasa5K evaluation convention (canvas-1024-v1):
- s = 1024 / max(W, H) of the sheet; a sheet point (x, y) maps to the canvas point (s x, s y); the sheet
  occupies the top-left round(W s) x round(H s) pixels, everything outside is 0.
- A canvas pixel (row r, column c) takes a label when its centre (c + 0.5, r + 0.5) lies inside the geometry.
- Labels: 0 background, 1 boundary (walls, curtain walls, railings, columns), 2 door, 3 window, 4 room.
- Draw order (later wins): indoor rooms (larger area first, area rounded to 0.1 canvas px^2 as in Stage 0),
  the union of walls and columns, then all doors, then all windows. Outdoor rooms are not drawn.
- A wall is its axis buffered by half its thickness with flat caps; a wall that carries a `polygon` (the
  'polygon' variant of the ablation) is drawn as that polygon instead. A door or window is its jamb-to-jamb
  segment buffered to the thickness of the wall whose axis is nearest to the opening's midpoint (flat caps);
  with no wall in the plan the thickness is 0.2 m from the plan scale, else 4 canvas pixels.

Ported from stage0_src/render_pred.py with identical pixel rules; the only change is the input frame
(Stage 0 converted sent-frame coordinates to the sheet frame inside the rasteriser, the state here is
already in the sheet frame, and the conversion is the same float expression in l5.state.from_stage0).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from .io import CANVAS, canvas_scale
from .state import Plan

LABELS = {"background": 0, "boundary": 1, "door": 2, "window": 3, "room": 4}
VIS = {1: (220, 0, 0), 2: (0, 150, 0), 3: (0, 90, 230), 4: (255, 200, 120)}   # label -> RGB of the overlay
OPENING_FALLBACK_M = 0.2          # opening thickness without any wall, metres
OPENING_FALLBACK_CANVAS = 4.0     # opening thickness without any wall or scale, canvas pixels


# ------------------------------------------------------------------ geometry helpers
def poly_ok(pts) -> Polygon | None:
    """A valid polygon of positive area from a point list, repaired with buffer(0); the largest part of a
    multipolygon; None when no such polygon exists. Units: those of `pts`."""
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area <= 0:
            return None
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area)
        return p
    except Exception:
        return None


def seg_geom(a, b, t) -> Polygon | None:
    """Segment a-b buffered by t/2 on each side with flat caps; None for t <= 0 or a == b."""
    if t is None or t <= 0 or list(a) == list(b):
        return None
    try:
        return LineString([a, b]).buffer(t / 2.0, cap_style="flat")
    except Exception:
        return None


def raster_centres(geom, size: tuple[int, int]) -> np.ndarray:
    """Bool mask H x W: pixel (r, c) is set when its centre (c + 0.5, r + 0.5) lies in `geom` (CANVAS.md rule)."""
    w, h = size
    m = np.zeros((h, w), bool)
    if geom is None or geom.is_empty:
        return m
    x0, y0, x1, y1 = geom.bounds
    c0, r0 = max(0, int(np.floor(x0 - 0.5))), max(0, int(np.floor(y0 - 0.5)))
    c1, r1 = min(w, int(np.ceil(x1 + 0.5))), min(h, int(np.ceil(y1 + 0.5)))
    if c1 <= c0 or r1 <= r0:
        return m
    cc, rr = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
    shapely.prepare(geom)
    m[r0:r1, c0:c1] = shapely.contains_xy(geom, cc, rr)
    return m


def raster_fill(geom, size: tuple[int, int], offset: tuple[float, float] = (0, 0)) -> np.ndarray:
    """Bool mask H x W of a (multi)polygon filled with PIL's polygon fill (the Stage 0 overlay and
    effect-gate rule, not the canvas rule); `offset` is subtracted from the coordinates."""
    w, h = size
    if geom is None or geom.is_empty:
        return np.zeros((h, w), bool)
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    ox, oy = offset
    polys = sorted([p for p in polys if p.geom_type == "Polygon" and not p.is_empty],
                   key=lambda p: -Polygon(p.exterior).area)
    for p in polys:   # larger first, so a polygon inside another's hole is drawn after that hole is cleared
        d.polygon([(x - ox, y - oy) for x, y in p.exterior.coords], fill=1)
        for hole in p.interiors:
            d.polygon([(x - ox, y - oy) for x, y in hole.coords], fill=0)
    return np.asarray(im, bool)


# ------------------------------------------------------------------ element geometries
def _scaled(p, s: float) -> list[float]:
    return [float(p[0]) * s, float(p[1]) * s]


def wall_band(w, f=None, k: float = 1.0):
    """A wall's drawn geometry: its polygon when the state carries one (the 'polygon' variant), else the
    axis buffered by half the thickness with flat caps. `f` maps a sheet point to the output frame and `k`
    is that frame's length factor."""
    f = f or (lambda p: [float(p[0]), float(p[1])])
    poly = getattr(w, "polygon", None)
    if poly:
        return poly_ok([f(p) for p in poly])
    return seg_geom(f(w.a), f(w.b), float(w.thickness_px or 0) * k)


def _opening_thickness(lines: list[tuple[LineString, float]], a, b, fallback: float) -> float:
    """Thickness of the wall whose axis is nearest to the midpoint of a-b (first in list order on ties)."""
    mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return min(lines, key=lambda lt: lt[0].distance(mid))[1] if lines else fallback


def _wall_lines(plan: Plan, s: float) -> list[tuple[LineString, float]]:
    out = []
    for w in plan.walls:
        a, b, t = _scaled(w.a, s), _scaled(w.b, s), float(w.thickness_px or 0) * s
        if a != b and t > 0:
            out.append((LineString([a, b]), t))
    return out


def _fallback_thickness(plan: Plan, s: float) -> float:
    ppm = plan.scale.px_per_m if plan.scale else None
    return (OPENING_FALLBACK_M * ppm * s) if ppm else OPENING_FALLBACK_CANVAS


def element_geoms(plan: Plan, sheet_size: list[int] | None = None, scale: float = 1.0) -> dict:
    """dict element id -> shapely geometry (None when degenerate), in the sheet frame scaled by `scale`
    (1.0 = sheet pixels; canvas_scale(size) = canvas pixels).

    Walls: flat-capped band; columns and rooms: repaired polygon; doors and windows: the segment buffered
    to the nearest wall's thickness (the rasteriser's rule). Without walls and scale the opening thickness
    is 4 canvas pixels, which needs `sheet_size`; without it 4 units of the output frame are used.
    """
    s = scale
    out: dict = {}
    for w in plan.walls:
        out[w.id] = wall_band(w, lambda p: _scaled(p, s), s)
    for c in plan.columns:
        out[c.id] = poly_ok([_scaled(p, s) for p in c.polygon])
    lines = _wall_lines(plan, s)
    cs = canvas_scale(sheet_size) if sheet_size else 1.0
    ppm = plan.scale.px_per_m if plan.scale else None
    fb = OPENING_FALLBACK_M * ppm * s if ppm else OPENING_FALLBACK_CANVAS * s / cs
    for o in list(plan.doors) + list(plan.windows):
        a, b = _scaled(o.a, s), _scaled(o.b, s)
        out[o.id] = None if a == b else seg_geom(a, b, _opening_thickness(lines, a, b, fb))
    for r in plan.rooms:
        out[r.id] = poly_ok([_scaled(p, s) for p in r.polygon])
    return out


def rasterise_elements(plan: Plan, sheet_size: list[int], frame: str = "sheet") -> dict:
    """Per-element shapely geometries in the sheet frame (`frame='sheet'`) or the canvas frame
    (`frame='canvas'`). Masks are not returned because a full-sheet mask per element would not fit in
    memory on A1 sheets; use `raster_centres(geom, size)` on a window when a mask is needed."""
    if frame == "sheet":
        return element_geoms(plan, sheet_size, 1.0)
    if frame == "canvas":
        return element_geoms(plan, sheet_size, canvas_scale(sheet_size))
    raise ValueError(f"unknown frame {frame!r}")


# ------------------------------------------------------------------ canvas label map
def _as_plans(plans) -> list[Plan]:
    if isinstance(plans, Plan):
        return [plans]
    if hasattr(plans, "plans"):
        return list(plans.plans)
    return list(plans)


def _canvas_rooms(plans: list[Plan], s: float) -> list[dict]:
    rooms = []
    for plan in plans:
        for r in plan.rooms:
            try:
                g = poly_ok([_scaled(p, s) for p in r.polygon])
            except Exception:
                g = None
            if g is None:
                continue
            rooms.append({"id": r.id, "plan_id": plan.plan_id, "name": r.name, "outdoor": bool(r.outdoor),
                          "polygon": [[round(x, 1), round(y, 1)] for x, y in g.exterior.coords[:-1]],
                          "area_px": round(g.area, 1), "_g": g})
    return rooms


def _canvas_openings(plan: Plan, s: float, kind: str) -> list[dict]:
    lines = _wall_lines(plan, s)
    fb = _fallback_thickness(plan, s)
    out = []
    for o in getattr(plan, kind):
        a, b = _scaled(o.a, s), _scaled(o.b, s)
        if a == b:
            continue
        try:
            t = _opening_thickness(lines, a, b, fb)
            g = seg_geom(a, b, t)
        except Exception:
            g = None
        if g is not None and not g.is_empty:
            out.append({"id": o.id, "plan_id": plan.plan_id, "type": kind[:-1], "a": a, "b": b,
                        "thickness_px": t, "_g": g})
    return out


def render_canvas(plans, sheet_size: list[int]) -> tuple[np.ndarray, list[dict], dict]:
    """Label map uint8 1024 x 1024 (canvas frame), the room list and the opening list in canvas pixels,
    and an info dict. `plans` is a Plan, a list of Plans or a State (all its plans on one canvas)."""
    plans = _as_plans(plans)
    w, h = int(sheet_size[0]), int(sheet_size[1])
    s = canvas_scale((w, h))
    size = (CANVAS, CANVAS)
    lab = np.zeros((CANVAS, CANVAS), np.uint8)

    rooms = _canvas_rooms(plans, s)
    # outdoor areas (balcony, terrace, carport) are kept in the JSON, not drawn; nested rooms after their container
    for r in sorted((r for r in rooms if not r["outdoor"]), key=lambda r: -r["area_px"]):
        lab[raster_centres(r["_g"], size)] = LABELS["room"]

    gs = []
    for plan in plans:
        gs += [wall_band(x, lambda p: _scaled(p, s), s) for x in plan.walls]
        gs += [poly_ok([_scaled(p, s) for p in c.polygon]) for c in plan.columns]
    gs = [g for g in gs if g is not None and not g.is_empty]
    if gs:
        lab[raster_centres(unary_union(gs), size)] = LABELS["boundary"]

    openings = []
    for kind, val in (("doors", LABELS["door"]), ("windows", LABELS["window"])):
        for plan in plans:
            for o in _canvas_openings(plan, s, kind):
                lab[raster_centres(o["_g"], size)] = val
                openings.append(o)
    lab[round(h * s):, :] = 0       # nothing outside the pasted image
    lab[:, round(w * s):] = 0

    for x in rooms + openings:
        x.pop("_g")
    info = {"canvas": CANVAS, "canvas_version": "canvas-1024-v1", "scale_s": s, "image_size": [w, h],
            "n_walls": sum(len(p.walls) for p in plans), "n_columns": sum(len(p.columns) for p in plans),
            "n_rooms": len(rooms), "doors": sum(o["type"] == "door" for o in openings),
            "windows": sum(o["type"] == "window" for o in openings),
            "px_per_m_sheet": plans[0].scale.px_per_m if len(plans) == 1 and plans[0].scale else None}
    return lab, rooms, info | {"openings": openings}


def rasterise_state(plans, sheet_size: list[int]) -> np.ndarray:
    """Label map uint8 1024 x 1024 in the canvas frame (see the module docstring)."""
    return render_canvas(plans, sheet_size)[0]


# ------------------------------------------------------------------ outputs
def vis(gray: np.ndarray, label: np.ndarray, palette: dict | None = None) -> Image.Image:
    """RGB 1024 x 1024 view: the sheet resized onto the white canvas with each label blended in its colour
    (room alpha 0.25, others 0.5). `gray` is the sheet as uint8 H x W."""
    palette = palette or VIS
    h, w = gray.shape
    s = canvas_scale((w, h))
    base = Image.new("L", (CANVAS, CANVAS), 255)
    base.paste(Image.fromarray(gray).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS), (0, 0))
    out = np.asarray(base.convert("RGB")).astype(np.float32)
    for v, c in palette.items():
        m = label == v
        a = 0.25 if v == 4 else 0.5
        out[m] = out[m] * (1 - a) + np.array(c, np.float32) * a
    return Image.fromarray(out.astype(np.uint8))


def write_pred(plans, gray: np.ndarray, out_dir: str | Path, thickness: str = "identity") -> dict:
    """Write pred_label.png, pred_rooms.json (rooms and openings in canvas pixels) and pred_vis.png to
    `out_dir`; return the info dict. `gray` is the sheet (uint8 H x W) and fixes the sheet size."""
    h, w = gray.shape
    lab, rooms, info = render_canvas(plans, [w, h])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lab, "L").save(out / "pred_label.png")
    openings = info.pop("openings")
    (out / "pred_rooms.json").write_text(json.dumps(
        {"labels": LABELS, "thickness": thickness, **info, "rooms": rooms, "openings": openings},
        ensure_ascii=False, indent=1))
    vis(gray, lab).save(out / "pred_vis.png")
    return info


def union_walls_columns(plans: Iterable[Plan], transform=None):
    """Union of wall bands and column polygons; `transform(point) -> point` maps sheet points to another
    frame (thickness is multiplied by `transform.scale` when the transform has that attribute)."""
    f = transform or (lambda p: [float(p[0]), float(p[1])])
    k = getattr(transform, "scale", 1.0)
    gs = []
    for plan in plans:
        gs += [wall_band(w, f, k) for w in plan.walls]
        gs += [poly_ok([f(p) for p in c.polygon]) for c in plan.columns]
    gs = [g for g in gs if g is not None and not g.is_empty]
    return unary_union(gs) if gs else Polygon()
