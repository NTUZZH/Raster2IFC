"""Synthetic floor-plan sheets drawn with PIL for the guard and verification tests.

All coordinates are sheet pixels (x right, y down). The renderer-like band follows code/renderer's tier-1
convention: a section polygon with a black outline centred on its edges (OUTLINE px wide) and thin 45-degree
hatching inside.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from l5.state import Column, Crop, Opening, Plan, Room, Scale, State, Wall

W, H = 640, 480
PPM = 100.0                         # sheet px per metre: a 20 px band is a 0.2 m wall
OUTLINE = 6                         # renderer outline at 300 dpi (0.50 mm = 5.9 px)


def blank(w: int = W, h: int = H) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("L", (w, h), 255)
    return im, ImageDraw.Draw(im)


def solid_band(d: ImageDraw.ImageDraw, x0: float, x1: float, yc: float, t: float) -> None:
    """Horizontal solid band of thickness t centred on y = yc."""
    d.rectangle([x0, yc - t / 2, x1 - 1, yc + t / 2 - 1], fill=0)


def outlined_band(d: ImageDraw.ImageDraw, x0: float, x1: float, yc: float, t: float, outline: int = OUTLINE,
                  hatch: float = 12.0) -> None:
    """Horizontal section polygon of thickness t (edge to edge), outline strokes centred on the edges, thin
    45-degree hatching inside (renderer tier 1)."""
    y0, y1 = yc - t / 2, yc + t / 2
    k = x0 - (y1 - y0)
    while k < x1:
        xa, xb = max(x0, k), min(x1, k + (y1 - y0))
        if xb > xa:
            d.line([(xa, y1 - (xa - k)), (xb, y1 - (xb - k))], fill=60, width=1)
        k += hatch
    h = outline / 2
    for y in (y0, y1):
        d.rectangle([x0 - h, y - h, x1 + h - 1, y + h - 1], fill=0)
    for x in (x0, x1):
        d.rectangle([x - h, y0 - h, x + h - 1, y1 + h - 1], fill=0)


def plan_of(walls=(), doors=(), windows=(), rooms=(), columns=(), box=(0, 0, W, H)) -> Plan:
    ws = [Wall(id=f"w{i}", a=list(a), b=list(b), thickness_px=float(t)) for i, (a, b, t) in enumerate(walls)]
    ds = [Opening(id=f"d{i}", a=list(a), b=list(b)) for i, (a, b) in enumerate(doors)]
    ns = [Opening(id=f"n{i}", a=list(a), b=list(b)) for i, (a, b) in enumerate(windows)]
    rs = [Room(id=f"r{i}", name=nm, outdoor=False, polygon=[list(p) for p in poly]) for i, (nm, poly) in enumerate(rooms)]
    cs = [Column(id=f"c{i}", polygon=[list(p) for p in poly]) for i, poly in enumerate(columns)]
    return Plan(plan_id="p0", building_box_px=list(box), storey_name=None,
                scale=Scale(px_per_m=PPM, basis="scalebar", confidence="high"),
                crop=Crop(x0=0, y0=0, x1=W, y1=H, scale=1.0, sent_size=[W, H]),
                walls=ws, columns=cs, doors=ds, windows=ns, rooms=rs)


def state_of(plan: Plan, path: str = "synthetic.png", size=(W, H)) -> State:
    return State(sheet={"path": path, "size_px": list(size), "dpi": 300, "sha1": None}, plans=[plan],
                 contract={"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": "canvas-1024-v1"})


def door_arc(d: ImageDraw.ImageDraw, hinge: tuple[float, float], r: float, start_deg: float, end_deg: float,
             width: int = 2) -> None:
    """Quarter-circle swing arc of radius r around the hinge (PIL angles: degrees clockwise from +x)."""
    x, y = hinge
    d.arc([x - r, y - r, x + r, y + r], start=start_deg, end=end_deg, fill=0, width=width)
    a = math.radians(end_deg)
    d.line([hinge, (x + r * math.cos(a), y + r * math.sin(a))], fill=0, width=width)


def gray(im: Image.Image) -> np.ndarray:
    return np.asarray(im, dtype=np.uint8).copy()
