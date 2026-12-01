"""Reply parsing and cleaning, ported from stage0_src/run_raster.py.

Every function here works on the model's reply in the SENT frame (the pixels of the image the model saw);
l5.trace.frames converts the cleaned elements to the sheet frame.
"""
from __future__ import annotations

import json
import re

from shapely.geometry import Polygon

from ..build.geom import straight_run

WALL_KINDS = ("wall", "curtain", "railing")


def parse_json(text: str) -> dict:
    """First JSON object of the reply, code fences stripped.

    The one documented repair (contract): a polygon written as
    "polygon":[x,y],[x,y],...]] with its outer bracket missing gets the bracket back. Nothing else is repaired.
    """
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    i = t.find("{")
    if i < 0:
        raise ValueError("no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[i:])
    except json.JSONDecodeError:
        obj, _ = json.JSONDecoder().raw_decode(re.sub(r'("polygon"\s*:\s*\[)(\s*-?\d)', r"\1[\2", t[i:]))
    return obj


def _pt(p) -> list[float]:
    return [float(p[0]), float(p[1])]


def clean_walls(ws) -> list[dict]:
    """Walls with numeric end points and a positive thickness; kind outside wall/curtain/railing -> 'wall'.

    Departure from Stage 0, which kept walls of thickness 0 (they were never drawn): such walls are dropped
    here because the schema requires a positive thickness. No Stage 0 state contained one.
    """
    out = []
    for w in ws or []:
        try:
            a, b = _pt(w["a"]), _pt(w["b"])
            t = float(w.get("thickness_px") or 0)
        except Exception:
            continue
        if not t > 0:
            continue
        kind = w.get("kind", "wall")
        out.append({"a": a, "b": b, "thickness_px": t, "kind": kind if kind in WALL_KINDS else "wall"})
    return out


def clean_segs(ss) -> list[dict]:
    """Door or window segments with numeric, distinct end points."""
    out = []
    for s in ss or []:
        try:
            a, b = _pt(s["a"]), _pt(s["b"])
            if a != b:
                out.append({"a": a, "b": b})
        except Exception:
            continue
    return out


def clean_cols(cs) -> list[dict]:
    """Column polygons with at least three numeric points."""
    out = []
    for c in cs or []:
        try:
            pts = [[float(x), float(y)] for x, y in c["polygon"]]
            if len(pts) >= 3:
                out.append({"polygon": pts})
        except Exception:
            continue
    return out


def clean_rooms(rs) -> list[dict]:
    """Rooms with a polygon of at least three numeric points; name a string or None; outdoor a bool.
    (Stage 0 kept the raw room list and filtered at rasterisation; the drawn result is the same.)"""
    out = []
    for r in rs or []:
        try:
            pts = [[float(x), float(y)] for x, y in r["polygon"]]
        except Exception:
            continue
        if len(pts) < 3:
            continue
        name = r.get("name")
        out.append({"name": None if name is None else str(name), "outdoor": bool(r.get("outdoor", False)),
                    "polygon": pts})
    return out


def parse_boxes(fo_parsed: dict | None, max_boxes: int = 12, min_px: float = 40) -> list[dict]:
    """Signed focus boxes (sent frame), at most `max_boxes`; a box narrower or lower than `min_px` is grown
    about its centre to `min_px`."""
    boxes = []
    half = min_px / 2
    for b in ((fo_parsed or {}).get("focus") or [])[:max_boxes]:
        try:
            x0, y0, x1, y1 = [float(v) for v in b["box"]]
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if x1 - x0 < min_px:
                c = (x0 + x1) / 2
                x0, x1 = c - half, c + half
            if y1 - y0 < min_px:
                c = (y0 + y1) / 2
                y0, y1 = c - half, c + half
            boxes.append({"sign": b.get("sign"), "box": [x0, y0, x1, y1], "reason": b.get("reason")})
        except Exception:
            continue
    return boxes


def wall_from_polygon(pts: list[list[float]]) -> dict | None:
    """Axis and thickness of a wall outline (frame of the points): the principal axis segment and the median
    width across it (l5.build.geom.straight_run); None for an invalid or zero-area outline."""
    try:
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
    except Exception:
        return None
    if g.is_empty or g.area <= 0:
        return None
    r = straight_run(g)
    if r is None or not r["width_median"] > 0 or r["a"] == r["b"]:
        return None
    return {"a": [float(v) for v in r["a"]], "b": [float(v) for v in r["b"]], "thickness_px": float(r["width_median"])}


def clean_wall_polygons(ws, min_points: int = 4) -> list[dict]:
    """Walls returned as closed outlines ('polygon' variant): numeric points, a closing point equal to the
    first dropped, at least `min_points` distinct corners and a valid outline of positive area; each becomes
    {'a', 'b', 'thickness_px', 'kind', 'polygon'} with the axis and thickness of wall_from_polygon. A
    3-point outline cannot describe a band and is dropped."""
    out = []
    for w in ws or []:
        try:
            pts = [[float(x), float(y)] for x, y in w["polygon"]]
        except Exception:
            continue
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len({tuple(p) for p in pts}) < min_points:
            continue
        ax = wall_from_polygon(pts)
        if ax is None:
            continue
        kind = w.get("kind", "wall")
        out.append({**ax, "kind": kind if kind in WALL_KINDS else "wall", "polygon": pts})
    return out


def clean_walls_as(ws, wall_format: str = "axis", min_points: int = 4) -> list[dict]:
    """clean_walls for the axis format, clean_wall_polygons for the polygon format."""
    return clean_wall_polygons(ws, min_points) if wall_format == "polygon" else clean_walls(ws)
