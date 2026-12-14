"""Reading a CubiCasa5K model.svg and rasterising its official label map on the canvas-1024-v1 grid.

Ported from stage0/k2_cubicasa/code/gt_raster.py (parse_svg, fill_polygon, the label map of build_plan), with
identical rules: SVG coordinates are pixels of F1_scaled.png; walls and railings from the first polygon of each
<g id="Wall"> / <g id="Railing">, dropped when under 4 px in either extent; doors and windows from <g id="Door"> /
<g id="Window">; spaces from <g class="Space <Type>"> folded to the 12 official classes. Added here: the printed
room label of each space (its NameLabel text) and the label's anchor point (sum of the translations of the
groups between the space and the text, plus the text's x, y; display:none labels included).

Label values: 0 background (and Outdoor), 1 boundary (wall, railing), 2 door, 3 window, 4 room. Precedence
(later wins): room, boundary, doors and windows in document order.
"""
from __future__ import annotations

import re

import numpy as np
from lxml import etree

CANVAS = 1024
ROOM_CLASSES = ["Background", "Outdoor", "Wall", "Kitchen", "Living Room", "Bed Room",
                "Bath", "Entry", "Railing", "Storage", "Garage", "Undefined"]
ROOMS_SELECTED = {
    "Alcove": 11, "Attic": 11, "Ballroom": 11, "Bar": 11, "Basement": 11, "Bath": 6,
    "Bedroom": 5, "CarPort": 10, "Church": 11, "Closet": 9, "ConferenceRoom": 11,
    "Conservatory": 11, "Counter": 11, "Den": 11, "Dining": 4, "DraughtLobby": 7,
    "DressingRoom": 9, "EatingArea": 4, "Elevated": 11, "Elevator": 11, "Entry": 7,
    "ExerciseRoom": 11, "Garage": 10, "Garbage": 11, "Hall": 11, "HallWay": 7, "HotTub": 11,
    "Kitchen": 3, "Library": 11, "LivingRoom": 4, "Loft": 11, "Lounge": 4, "MediaRoom": 11,
    "MeetingRoom": 11, "Museum": 11, "Nook": 11, "Office": 11, "OpenToBelow": 11,
    "Outdoor": 1, "Pantry": 11, "Reception": 11, "RecreationRoom": 11, "RetailSpace": 11,
    "Room": 11, "Sanctuary": 11, "Sauna": 6, "ServiceRoom": 11, "ServingArea": 11,
    "Skylights": 11, "Stable": 11, "Stage": 11, "StairWell": 11, "Storage": 9, "SunRoom": 11,
    "SwimmingPool": 11, "TechnicalRoom": 11, "Theatre": 11, "Undefined": 11,
    "UserDefined": 11, "Utility": 11, "Background": 0, "Wall": 2, "Railing": 8}
NON_ROOM_INDICES = {0, 1, 2, 8}
UNLABELLED = {"", "UNDEFINED"}

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_TRANSLATE = re.compile(r"matrix\(\s*([^)]*)\)")


def local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def first_polygon_points(g) -> np.ndarray:
    """Points of the first direct <polygon> child, (N, 2) float, a closing repeat of the first point dropped."""
    for ch in g:
        if local(ch.tag) == "polygon":
            nums = [float(v) for v in _NUM.findall(ch.get("points", ""))]
            if len(nums) % 2:
                nums = nums[:-1]
            pts = np.array(nums, dtype=np.float64).reshape(-1, 2)
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            return pts
    raise ValueError("group has no polygon child")


def _translation(t: str | None) -> tuple[float, float]:
    """Translation part (e, f) of a matrix(a,b,c,d,e,f) transform; (0, 0) otherwise."""
    if not t:
        return 0.0, 0.0
    m = _TRANSLATE.search(t)
    if not m:
        return 0.0, 0.0
    v = [float(x) for x in _NUM.findall(m.group(1))]
    return (v[4], v[5]) if len(v) == 6 else (0.0, 0.0)


def name_label(space) -> tuple[str | None, list[float] | None]:
    """(printed label text, anchor [x, y] in SVG px) of a Space group; (None, None) when it has no NameLabel."""
    for g in space.iter():
        if local(g.tag) == "g" and "NameLabel" in (g.get("class") or ""):
            texts = [t for t in g.iter() if local(t.tag) == "text"]
            txt = " ".join("".join(t.itertext()).strip() for t in texts).strip()
            x = y = 0.0
            node = g
            while node is not None and node is not space:
                dx, dy = _translation(node.get("transform"))
                x, y = x + dx, y + dy
                node = node.getparent()
            if texts:
                try:
                    x += float(texts[0].get("x") or 0)
                except ValueError:
                    pass
            return txt, [x, y]
    return None, None


def parse_svg(svg_path: str) -> dict:
    """walls [{type, points}], openings [{type, points, order}], spaces [{svg_type, class_index, points, label,
    label_anchor, order}], notes; SVG pixel coordinates, document order (gt_raster.parse_svg rules)."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.parse(svg_path, parser).getroot()
    walls, openings, spaces, notes = [], [], [], []
    order = 0
    for g in root.iter():
        if local(g.tag) != "g":
            continue
        gid, cls = g.get("id", ""), g.get("class", "")
        if gid in ("Wall", "Railing"):
            kind = "wall"
        elif gid in ("Door", "Window"):
            kind = "opening"
        elif "Space " in cls:
            kind = "space"
        else:
            continue
        try:
            pts = first_polygon_points(g)
        except ValueError as e:
            notes.append(f"{kind} {gid or cls}: {e}")
            continue
        order += 1
        if kind == "wall" and (np.ptp(np.round(pts[:, 0])) < 4 or np.ptp(np.round(pts[:, 1])) < 4):
            notes.append(f"{gid} dropped as small wall (extent < 4 px)")
            continue
        if kind == "wall":
            walls.append({"type": gid.lower(), "points": pts, "order": order})
        elif kind == "opening":
            openings.append({"type": gid.lower(), "points": pts, "order": order})
        else:
            parts = cls.replace("Space ", "", 1).split(" ")
            svg_type = parts[0] if parts and parts[0] else "Undefined"
            idx = ROOMS_SELECTED.get(svg_type, 11)
            label, anchor = name_label(g)
            spaces.append({"svg_type": svg_type, "class_index": idx, "class_name": ROOM_CLASSES[idx],
                           "points": pts, "label": label, "label_anchor": anchor, "order": order})
    return {"walls": walls, "openings": openings, "spaces": spaces, "notes": notes}


def fill_polygon(mask: np.ndarray, pts: np.ndarray, value: int = 1) -> int:
    """Set mask pixels whose centres lie inside polygon pts (canvas coords, even-odd rule)."""
    h, w = mask.shape
    if len(pts) < 3:
        return 0
    x0 = max(int(np.floor(pts[:, 0].min() - 0.5)), 0)
    x1 = min(int(np.ceil(pts[:, 0].max() - 0.5)), w - 1)
    y0 = max(int(np.floor(pts[:, 1].min() - 0.5)), 0)
    y1 = min(int(np.ceil(pts[:, 1].max() - 0.5)), h - 1)
    if x1 < x0 or y1 < y0:
        return 0
    X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    inside = np.zeros(X.shape, dtype=bool)
    xa, ya = pts[:, 0], pts[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    for i in range(len(pts)):
        if ya[i] == yb[i]:
            continue
        cond = (ya[i] > Y) != (yb[i] > Y)
        xint = xa[i] + (Y - ya[i]) * (xb[i] - xa[i]) / (yb[i] - ya[i])
        inside ^= cond & (X < xint)
    mask[y0:y1 + 1, x0:x1 + 1][inside] = value
    return int(inside.sum())


def official_label(parsed: dict, size_wh: list[int]) -> np.ndarray:
    """The canvas-1024-v1 label map of a parsed SVG on a sheet of size [W, H] (gt_raster.build_plan rules)."""
    W, H = size_wh
    s = CANVAS / max(W, H)
    nw, nh = int(round(W * s)), int(round(H * s))
    room_m = np.zeros((CANVAS, CANVAS), np.uint8)
    bound_m = np.zeros((CANVAS, CANVAS), np.uint8)
    open_m = np.zeros((CANVAS, CANVAS), np.uint8)
    for sp in parsed["spaces"]:
        if sp["class_index"] not in NON_ROOM_INDICES:
            tmp = np.zeros((CANVAS, CANVAS), np.uint8)
            fill_polygon(tmp, sp["points"] * s, 1)
            room_m |= tmp
    for wl in parsed["walls"]:
        fill_polygon(bound_m, wl["points"] * s, 1)
    for op in sorted(parsed["openings"], key=lambda d: d["order"]):
        fill_polygon(open_m, op["points"] * s, 2 if op["type"] == "door" else 3)
    label = np.zeros((CANVAS, CANVAS), np.uint8)
    label[room_m > 0] = 4
    label[bound_m > 0] = 1
    label[open_m > 0] = open_m[open_m > 0]
    outside = np.ones((CANVAS, CANVAS), bool)
    outside[:nh, :nw] = False
    label[outside] = 0
    return label
