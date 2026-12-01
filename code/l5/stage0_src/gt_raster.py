"""Ground-truth rasteriser for CubiCasa5K plans on the shared 1024 px canvas.

Canvas convention (shared with the prediction side, also in ../CANVAS.md):
  * Source image: F1_scaled.png of the plan folder. The SVG polygon coordinates are in the
    pixel frame of F1_scaled.png (the official loader builds its labels at that image size).
  * W, H = width and height of F1_scaled.png.  s = 1024 / max(W, H).
  * The image is resized to (round(W*s), round(H*s)) with cv2.INTER_AREA and pasted at the
    top-left corner (0, 0) of a 1024 x 1024 white (255, 255, 255) RGB canvas.
  * An SVG point (x, y) maps to canvas point (x*s, y*s).  Canvas pixel (row r, col c) covers
    [c, c+1) x [r, r+1); a pixel belongs to a polygon when its centre (c+0.5, r+0.5) lies
    inside the scaled polygon (even-odd rule).  Polygons are rasterised directly on the canvas,
    never resized from a label image.

Label map label.png (uint8, 1024 x 1024):
  0 background (also everything outside the pasted image, and Outdoor spaces)
  1 boundary = Wall + Railing polygons
  2 door
  3 window
  4 room = any Space whose official room class is not Background or Outdoor
Precedence (later wins): room -> boundary -> door/window.  Doors and windows are drawn in SVG
document order, so where a door and a window overlap the later element wins, as in the
official icon map.

The official loader (floortrans/loaders/house.py) writes Wall (2), Railing (8) and the Space
classes into ONE room map in SVG document order, so a later element overwrites an earlier one;
doors (2) and windows (1) go into a separate icon map.  We collapse to four classes and fix the
precedence explicitly instead of relying on document order (see README.md).

Usage:
  python -I gt_raster.py --data <cubicasa5k root containing the plan folders>
                         --plans <list file of plan ids such as /high_quality/1234/>
                         --out <gt root> [--no-check]
Outputs per plan, in <gt root>/<plan key>/ (plan key = plan id with '/' replaced by '_',
stripped of leading/trailing '_'):
  image_1024.png, label.png, rooms.json, walls.json, openings.json, meta.json, check.png
  rooms.json: {"plan", "rooms": [{"id", "name" (official 12-class room name), "svg_type",
    "class_index", "counts_as_room", "pixels", "polygon": [[x, y], ...] canvas px}]}.
    Every Space is listed, Outdoor included; counts_as_room is false for Outdoor and for a
    Space that covers no canvas pixel.  The scorer uses only counts_as_room instances.
  walls.json: {"walls": [{"id", "type": "wall" | "railing", "polygon"}]}
  openings.json: {"openings": [{"id", "type": "door" | "window", "polygon"}]}, document order.
Failures are appended to <gt root>/_failures.txt with the reason.
"""
import argparse
import json
import os
import re
import sys
import traceback

import cv2
import numpy as np
from lxml import etree

CANVAS = 1024

# Official 12-class room list (house.py, rooms_selected and the README class names).
ROOM_CLASSES = ["Background", "Outdoor", "Wall", "Kitchen", "Living Room", "Bed Room",
                "Bath", "Entry", "Railing", "Storage", "Garage", "Undefined"]
# Official 11-class icon list.
ICON_CLASSES = ["No Icon", "Window", "Door", "Closet", "Electrical Applience", "Toilet",
                "Sink", "Sauna Bench", "Fire Place", "Bathtub", "Chimney"]

# SVG space type -> official room index (house.py rooms_selected, copied verbatim).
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
NON_ROOM_INDICES = {0, 1, 2, 8}  # background, outdoor, wall, railing

LABEL_NAMES = {0: "background", 1: "boundary", 2: "door", 3: "window", 4: "room"}

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def first_polygon_points(g):
    """Points of the first direct <polygon> child, as an (N, 2) float array (x, y)."""
    for ch in g:
        if local(ch.tag) == "polygon":
            nums = [float(v) for v in _NUM.findall(ch.get("points", ""))]
            if len(nums) % 2:
                nums = nums[:-1]
            pts = np.array(nums, dtype=np.float64).reshape(-1, 2)
            # drop a closing point that repeats the first
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            return pts
    raise ValueError("group has no polygon child")


def ancestor_transforms(el):
    out = []
    p = el.getparent()
    while p is not None:
        t = p.get("transform")
        if t:
            out.append(t.strip())
        p = p.getparent()
    return out


def fill_polygon(mask, pts, value=1):
    """Set mask pixels whose centres are inside polygon pts (canvas coords, even-odd rule)."""
    h, w = mask.shape
    if len(pts) < 3:
        return 0
    x0 = max(int(np.floor(pts[:, 0].min() - 0.5)), 0)
    x1 = min(int(np.ceil(pts[:, 0].max() - 0.5)), w - 1)
    y0 = max(int(np.floor(pts[:, 1].min() - 0.5)), 0)
    y1 = min(int(np.ceil(pts[:, 1].max() - 0.5)), h - 1)
    if x1 < x0 or y1 < y0:
        return 0
    xs = np.arange(x0, x1 + 1) + 0.5
    ys = np.arange(y0, y1 + 1) + 0.5
    X, Y = np.meshgrid(xs, ys)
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


def polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def parse_svg(svg_path):
    """Return lists of walls, openings and spaces in SVG pixel coordinates, in document order."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.parse(svg_path, parser).getroot()
    walls, openings, spaces, notes = [], [], [], []
    order = 0
    for g in root.iter():
        if local(g.tag) != "g":
            continue
        gid = g.get("id", "")
        cls = g.get("class", "")
        kind = None
        if gid in ("Wall", "Railing"):
            kind = "wall"
        elif gid in ("Door", "Window"):
            kind = "opening"
        elif "Space " in cls:
            kind = "space"
        if kind is None:
            continue
        tr = ancestor_transforms(g)
        if g.get("transform"):
            tr = [g.get("transform")] + tr
        tr = [t for t in tr if t.replace(" ", "") != "matrix(1,0,0,1,0,0)"]
        if tr:
            notes.append(f"{kind} {gid or cls} has transform(s) {tr}; ignored as in the official loader")
        try:
            pts = first_polygon_points(g)
        except ValueError as e:
            notes.append(f"{kind} {gid or cls}: {e}")
            continue
        order += 1
        if kind == "wall" and (np.ptp(np.round(pts[:, 0])) < 4 or np.ptp(np.round(pts[:, 1])) < 4):
            # the official loader drops walls under 4 px in either extent ("small wall")
            notes.append(f"{gid} dropped as small wall (extent < 4 px)")
            continue
        if kind == "wall":
            walls.append({"type": gid.lower(), "points": pts, "order": order})
        elif kind == "opening":
            openings.append({"type": gid.lower(), "points": pts, "order": order})
        else:
            parts = cls.replace("Space ", "", 1).split(" ")
            svg_type = parts[0] if parts and parts[0] else "Undefined"
            idx = ROOMS_SELECTED.get(svg_type, 11)  # unknown types -> Undefined, as official
            spaces.append({"svg_type": svg_type, "class_index": idx,
                           "class_name": ROOM_CLASSES[idx], "points": pts, "order": order})
    return walls, openings, spaces, notes


def plan_key(plan_id):
    return plan_id.strip().strip("/").replace("/", "_")


def build_plan(data_root, plan_id, out_root, make_check=True):
    folder = os.path.join(data_root, plan_id.strip().strip("/"))
    img_path = os.path.join(folder, "F1_scaled.png")
    svg_path = os.path.join(folder, "model.svg")
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    s = CANVAS / max(W, H)
    nw, nh = int(round(W * s)), int(round(H * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((CANVAS, CANVAS, 3), 255, dtype=np.uint8)
    canvas[:nh, :nw] = small

    walls, openings, spaces, notes = parse_svg(svg_path)
    if not walls:
        raise ValueError("no Wall/Railing polygons in SVG")

    room_m = np.zeros((CANVAS, CANVAS), np.uint8)
    bound_m = np.zeros((CANVAS, CANVAS), np.uint8)
    open_m = np.zeros((CANVAS, CANVAS), np.uint8)  # 0 none, 2 door, 3 window

    rooms_out = []
    for sp in spaces:
        cpts = sp["points"] * s
        is_room = sp["class_index"] not in NON_ROOM_INDICES
        tmp = np.zeros((CANVAS, CANVAS), np.uint8)
        npx_room = fill_polygon(tmp, cpts, 1)
        if is_room:
            room_m |= tmp
        # a Space that covers no canvas pixel (a degenerate sliver) is kept in the file but is
        # not a room instance; the official loader also skips Spaces whose raster is empty
        rooms_out.append({"id": len(rooms_out), "name": sp["class_name"],
                          "svg_type": sp["svg_type"], "class_index": sp["class_index"],
                          "counts_as_room": bool(is_room and npx_room > 0),
                          "pixels": int(npx_room),
                          "polygon": np.round(cpts, 3).tolist()})
    walls_out = []
    for wl in walls:
        cpts = wl["points"] * s
        fill_polygon(bound_m, cpts, 1)
        walls_out.append({"id": len(walls_out), "type": wl["type"],
                          "polygon": np.round(cpts, 3).tolist()})
    openings_out = []
    for op in sorted(openings, key=lambda d: d["order"]):
        cpts = op["points"] * s
        fill_polygon(open_m, cpts, 2 if op["type"] == "door" else 3)
        openings_out.append({"id": len(openings_out), "type": op["type"],
                             "polygon": np.round(cpts, 3).tolist()})

    label = np.zeros((CANVAS, CANVAS), np.uint8)
    label[room_m > 0] = 4
    label[bound_m > 0] = 1
    label[open_m > 0] = open_m[open_m > 0]
    # nothing may fall outside the pasted image
    outside = np.ones((CANVAS, CANVAS), bool)
    outside[:nh, :nw] = False
    n_outside = int((label[outside] > 0).sum())
    label[outside] = 0

    od = os.path.join(out_root, plan_key(plan_id))
    os.makedirs(od, exist_ok=True)
    cv2.imwrite(os.path.join(od, "image_1024.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(od, "label.png"), label)
    with open(os.path.join(od, "rooms.json"), "w") as f:
        json.dump({"plan": plan_id, "rooms": rooms_out}, f)
    with open(os.path.join(od, "walls.json"), "w") as f:
        json.dump({"plan": plan_id, "walls": walls_out}, f)
    with open(os.path.join(od, "openings.json"), "w") as f:
        json.dump({"plan": plan_id, "openings": openings_out}, f)
    npx = CANVAS * CANVAS
    img_px = nw * nh
    meta = {
        "plan": plan_id, "key": plan_key(plan_id), "image": "F1_scaled.png",
        "original_size_wh": [W, H], "scale": s, "resized_wh": [nw, nh], "canvas": CANVAS,
        "counts": {"rooms": sum(r["counts_as_room"] for r in rooms_out),
                   "degenerate_spaces": sum(r["pixels"] == 0 for r in rooms_out),
                   "outdoor_spaces": sum(r["class_index"] == 1 for r in rooms_out),
                   "spaces_total": len(rooms_out),
                   "walls": sum(w["type"] == "wall" for w in walls_out),
                   "railings": sum(w["type"] == "railing" for w in walls_out),
                   "doors": sum(o["type"] == "door" for o in openings_out),
                   "windows": sum(o["type"] == "window" for o in openings_out)},
        "pixel_fraction_of_canvas": {LABEL_NAMES[k]: float((label == k).sum()) / npx for k in range(5)},
        "pixel_fraction_of_image": {LABEL_NAMES[k]: float((label[:nh, :nw] == k).sum()) / img_px
                                    for k in range(5)},
        "labelled_pixels_clipped_outside_image": n_outside,
        "notes": notes[:20], "n_notes": len(notes),
    }
    with open(os.path.join(od, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if make_check:
        write_check(canvas, label, rooms_out, os.path.join(od, "check.png"))
    return meta


COLOURS = {1: (0, 0, 0), 2: (255, 140, 0), 3: (30, 110, 255), 4: (60, 180, 75)}


def write_check(canvas, label, rooms, path):
    over = canvas.astype(np.float32).copy()
    for k, col in COLOURS.items():
        m = label == k
        a = 0.55 if k != 4 else 0.30
        over[m] = (1 - a) * over[m] + a * np.array(col, np.float32)
    over = over.clip(0, 255).astype(np.uint8)
    for r in rooms:
        pts = np.round(np.array(r["polygon"]) - 0.5).astype(np.int32)
        col = (0, 120, 0) if r["counts_as_room"] else (150, 0, 150)
        cv2.polylines(over, [pts], True, col, 1, cv2.LINE_AA)
    cv2.imwrite(path, cv2.cvtColor(over, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plans = [p.strip() for p in open(a.plans) if p.strip()]
    fail_path = os.path.join(a.out, "_failures.txt")
    nok = nfail = 0
    for pid in plans:
        try:
            build_plan(a.data, pid, a.out, make_check=not a.no_check)
            nok += 1
        except Exception as e:
            nfail += 1
            with open(fail_path, "a") as f:
                f.write(f"{pid}\t{type(e).__name__}: {e}\n")
            traceback.print_exc(file=sys.stderr)
    print(f"built {nok}, failed {nfail}, of {len(plans)}")


if __name__ == "__main__":
    main()
