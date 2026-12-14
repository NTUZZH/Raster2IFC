"""Ground-truth rasteriser for CVC-FP plans on the shared 1024 px canvas (canvas-1024-v1).

Counterpart of gt_raster.py (CubiCasa5K), with the same canvas, label values, precedence and file set, so that
the four-class scorer reads both sets the same way.

Source: CVC-FP (de las Heras et al., 2015, IJDAR 18(1):15-30), file ImagesGT/<stem>.png|.jpg with its ground
truth ImagesGT/<stem>_gt_<n>.svg. Each SVG holds <width>/<height> equal to the image size in pixels, one
<polygon class="..."> per object (Wall, Room, Door, Window, Parking, Separation, Text) with coordinates in the
image pixel frame and no transform, and <relation type="incident" objects="a,b"> records that link each door,
window and parking door to the wall pieces around it. No polygon carries a transcription, so the dataset gives
no room names.

Canvas convention (identical to gt_raster.py and ARCHITECTURE.md):
  * W, H = width and height of the input image; s = 1024 / max(W, H).
  * The image is resized to (round(W*s), round(H*s)) with cv2.INTER_AREA and pasted at the top-left corner of
    a 1024 x 1024 white RGB canvas.
  * An SVG point (x, y) maps to canvas point (x*s, y*s). A canvas pixel (row r, col c) belongs to a polygon when
    its centre (c+0.5, r+0.5) lies inside the scaled polygon (even-odd rule).

Label map label.png (uint8, 1024 x 1024):
  0 background
  1 boundary = Wall polygons (CVC-FP has no railing or column class)
  2 door = Door and Parking (garage door) openings
  3 window = Window openings
  4 room = Room polygons, plus Separation polygons (the annotators' divider between two rooms of one open
    space; it carries no ink, so its pixels are floor of the rooms it divides)
  Text polygons are ignored.
Precedence (later wins): room and separation -> boundary -> door and window in SVG document order.

Openings. CVC-FP draws most doors, and some French windows, as the area of the leaf and its swing arc, which
reaches into the room; other openings are drawn in the wall itself (a rectangle across the wall, or a rectilinear
strip such as a corner window). An opening drawn in the wall keeps its polygon, as CubiCasa5K openings do. The prediction side draws every opening by the canvas rule (its segment
buffered to the host wall's thickness, flat caps) and the instance scorer reads a ground-truth opening as the
long axis of its minimum rotated rectangle, which is undefined for a quarter-circle door. Each opening drawn
with its swing area is therefore redrawn by the same canvas rule from the dataset's own geometry:
  * host: among the walls the SVG relates to the opening by an "incident" relation and the walls within reach
    of its polygon (else the separations it is incident to), the line whose band over the opening's extent holds
    the least wall ink and whose ends meet walls (the gap the opening fills); a candidate line is a wall's axis
    (collinear walls merged) or the line through a wall end perpendicular to that wall (a doorway between the
    ends of two walls);
  * segment: the opening polygon projected on the host axis (the width the annotator drew), placed on the host
    axis line; thickness: the host wall's thickness (area / length of its minimum rotated rectangle);
  * an opening without a host within reach keeps its source polygon (recorded per opening and in meta.json).
The source polygon is kept in openings.json ("polygon_source"); label_source_openings.png (written outside
gt/) rasterises the source polygons instead, for a sensitivity check.

Usage:
  python -I gt_raster_cvcfp.py --data <CVC-FP ImagesGT folder> --out <root> [--plans <list of stems>]
                               [--manifest <tsv>] [--plan-list <txt>] [--no-check]
Outputs per plan, plan id = 'cvcfp_' + file stem:
  <root>/<plan id>/<original image file>   (a copy of the input image; the manifest points here)
  <root>/<plan id>/gt/{image_1024.png, label.png, rooms.json, walls.json, openings.json, meta.json, check.png}
  <root>/<plan id>/alt/label_source_openings.png
  rooms.json: {"plan", "rooms": [{"id", "name": null, "svg_type": "Room", "class_index": null, "counts_as_room",
    "pixels", "polygon" (canvas px), "source_id"}], "names_available": false}
  walls.json: {"plan", "walls": [{"id", "type": "wall", "polygon", "source_id", "axis" (canvas px, two points),
    "thickness" (canvas px)}]}
  openings.json: {"plan", "openings": [{"id", "type": "door" | "window", "subtype": "door" | "parking" |
    "window", "polygon" (canvas px, the redrawn opening), "polygon_source", "source_id", "host" (wall ids),
    "drawn_by": "as_drawn" | "host_wall" | "source_polygon", "iou_with_source"}]}, SVG document order.
With --manifest and --plan-list, also the run manifest (plan_id, image, tier, scale, gt_dir; tier and scale
empty) and the plan list. Failures go to <root>/_failures.txt.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import traceback

import cv2
import numpy as np
from lxml import etree
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

CANVAS = 1024
LABEL_NAMES = {0: "background", 1: "boundary", 2: "door", 3: "window", 4: "room"}
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SVG = re.compile(r"^(?P<stem>.+)_gt_(?P<n>\d+)\.svg$")

# Drafting-style families of CVC-FP, by file-name family (the dataset's four subsets).
def style_family(stem):
    if re.match(r"^I{1,2}[a-d]_", stem):
        return "black"
    if re.match(r"^\d+$", stem):
        return "textured"
    if re.match(r"^image\d+$", stem):
        return "textured2"
    if re.match(r"^p\d+$", stem):
        return "parallel"
    return "unknown"


def plan_id_of(stem):
    return "cvcfp_" + stem


# ----------------------------------------------------------------------------------------------- SVG reading
def parse_svg(svg_path):
    """Polygons in document order [{'id', 'cls', 'points' (N x 2, image px), 'order'}], the incident map
    {id: set of ids}, the declared (width, height) and notes."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.parse(svg_path, parser).getroot()
    wh = []
    for tag in ("width", "height"):
        el = root.find("{*}" + tag)
        wh.append(float(el.text) if el is not None and el.text else None)
    polys, notes = [], []
    incident = {}
    for el in root.iter():
        t = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        if t == "polygon":
            if el.get("transform"):
                notes.append(f"polygon {el.get('id')} has a transform; ignored")
            nums = [float(v) for v in _NUM.findall(el.get("points", ""))]
            if len(nums) % 2:
                nums = nums[:-1]
            pts = np.array(nums, dtype=np.float64).reshape(-1, 2)
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            polys.append({"id": el.get("id"), "cls": el.get("class"), "points": pts, "order": len(polys),
                          "transcription": el.get("transcription") or ""})
        elif t == "relation" and el.get("type") == "incident":
            ids = [x.strip() for x in (el.get("objects") or "").split(",") if x.strip()]
            for a in ids:
                incident.setdefault(a, set()).update(b for b in ids if b != a)
        elif t == "g" and el.get("transform"):
            notes.append(f"group with transform {el.get('transform')}; ignored")
    return polys, incident, wh, notes


# ------------------------------------------------------------------------------------------- canvas raster
def fill_polygon(mask, pts, value=1):
    """Set mask pixels whose centres are inside polygon pts (canvas coords, even-odd rule); same code as
    gt_raster.py."""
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


# --------------------------------------------------------------------------------------- wall geometry
def shp(pts):
    g = Polygon(pts)
    return g if g.is_valid else g.buffer(0)


def wall_frame(pts):
    """Axis direction u (unit), normal n, axis centre c0, length L and thickness t of a wall polygon, all in
    image px. t = area / L of the minimum rotated rectangle, bounded by its short side."""
    g = shp(pts)
    rect = MultiPoint([tuple(p) for p in pts]).minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = np.array(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if max(l1, l2) < 1e-6:
        return None
    u = e1 / l1 if l1 >= l2 else e2 / l2
    L, short = max(l1, l2), min(l1, l2)
    t = min(g.area / L, short) if g.area > 0 else short
    n = np.array([-u[1], u[0]])
    c0 = c.mean(axis=0)
    return {"u": u, "n": n, "c0": c0, "L": L, "t": max(t, 1.0), "geom": g}


def band_rect(u, n, origin, a, b, c, t):
    """Rectangle with along-axis extent [a, b] and normal extent [c - t/2, c + t/2] in the (u, n) frame
    whose origin is `origin`; returned as an (4, 2) array of image px."""
    pts = []
    for s, q in ((a, c - t / 2), (b, c - t / 2), (b, c + t / 2), (a, c + t / 2)):
        pts.append(origin + s * u + q * n)
    return np.array(pts)


def candidate_lines(frames, op_pts):
    """Candidate host lines for an opening polygon (image px), from wall frames.

    Each frame gives its own axis line (u, offset of its axis, its thickness) and, at each wall end within
    reach of the opening, the line through that end perpendicular to the wall (a doorway whose opening line
    runs through the ends of the walls around it, with no wall on the line itself)."""
    op = shp(op_pts)
    out = []
    for f in frames:
        out.append({"u": f["u"], "n": f["n"], "origin": f["c0"], "c": 0.0, "t": f["t"], "ids": [f["id"]],
                    "kind": "axis"})
        for sgn in (-1.0, 1.0):
            e = f["c0"] + sgn * 0.5 * f["L"] * f["u"]
            if op.distance(Polygon(band_rect(f["u"], f["n"], e, -f["t"], f["t"], 0.0, f["t"]))) <= f["t"] + 2.0:
                out.append({"u": f["n"], "n": f["u"], "origin": e, "c": 0.0, "t": f["t"], "ids": [f["id"]],
                            "kind": "end"})
    return out


def redraw_opening(op_pts, lines, walls_union):
    """The opening as its segment on the host line buffered to the host thickness.

    op_pts: opening polygon (image px). lines: candidate host lines (candidate_lines). walls_union: shapely union
    of all wall polygons. The host is the line whose band over the opening's extent holds the least wall ink
    and whose two ends meet walls (score = ink share - 0.25 x ends met, + 0.1 for a line through a wall end, so
    that a wall lying on the line wins a tie); the band must touch the opening polygon (within 0.5 t + 2 px for
    a wall axis, 0.25 t + 1 px for a line through a wall end); axis lines of collinear walls are merged first. Returns (points (4, 2), host wall ids, score, kind) or None.
    """
    op = shp(op_pts)
    merged, used = [], set()
    for i, w in enumerate(lines):
        if i in used:
            continue
        gidx = [i]
        if w["kind"] == "axis":
            for j, v in enumerate(lines):
                if j != i and j not in used and v["kind"] == "axis" and abs(float(np.dot(w["u"], v["u"]))) > 0.97:
                    off = abs(float(np.dot(v["origin"] - w["origin"], w["n"])))
                    if off <= 0.5 * max(w["t"], v["t"]) + 1.0:
                        gidx.append(j)
            used.update(gidx)
        g = [lines[j] for j in gidx]
        c = float(np.mean([np.dot(x["origin"] - w["origin"], w["n"]) for x in g]))
        merged.append(dict(w, c=c, t=float(np.mean([x["t"] for x in g])),
                           ids=sorted({k for x in g for k in x["ids"]})))
    best = None
    for w in merged:
        u, n, origin, c, t = w["u"], w["n"], w["origin"], w["c"], w["t"]
        s = (op_pts - origin) @ u
        a, b = float(s.min()), float(s.max())
        if b - a < 1.0:
            continue
        r = band_rect(u, n, origin, a, b, c, t)
        R = Polygon(r)
        reach = 0.25 * t + 1.0 if w["kind"] == "end" else 0.5 * t + 2.0
        if R.distance(op) > reach:
            continue                        # the band does not touch the opening: not its host line
        cover = R.intersection(walls_union).area / max(R.area, 1e-9)
        tol = 0.5 * t + 0.1 * (b - a) + 1.0
        ends = 0
        for lo, hi in ((a - tol, a), (b, b + tol)):
            if Polygon(band_rect(u, n, origin, lo, hi, c, t)).intersects(walls_union):
                ends += 1
        score = cover - 0.25 * ends + (0.1 if w["kind"] == "end" else 0.0)   # a wall on the line wins a tie
        if best is None or score < best[2] - 1e-9:
            best = (r, w["ids"], score, w["kind"])
    return best


def drawn_in_wall(pts, fill=0.85, max_dev_deg=10.0):
    """True when the opening is annotated in the wall itself, with no swing area: the polygon fills at least
    `fill` of its minimum rotated rectangle (a rectangle across the wall), or every edge runs within
    `max_dev_deg` of that rectangle's axes (a rectilinear strip, such as a corner window wrapping two walls).
    A swing area always has chord edges near 45 degrees, so it fails both tests."""
    g = shp(pts)
    rect = MultiPoint([tuple(p) for p in pts]).minimum_rotated_rectangle
    if rect.area <= 0:
        return False
    if g.area / rect.area >= fill:
        return True
    c = np.array(rect.exterior.coords)[:2]
    ax = np.arctan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0])
    e = np.roll(pts, -1, axis=0) - pts
    e = e[np.hypot(e[:, 0], e[:, 1]) > 1e-6]
    ang = np.degrees(np.arctan2(e[:, 1], e[:, 0]) - ax) % 90.0
    dev = np.minimum(ang, 90.0 - ang)
    return bool(len(dev) and dev.max() <= max_dev_deg)


def poly_iou(a_pts, b_pts):
    a, b = shp(a_pts), shp(b_pts)
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0


# ------------------------------------------------------------------------------------------------ one plan
def find_image(data_dir, stem):
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
        p = os.path.join(data_dir, stem + ext)
        if os.path.exists(p):
            return p
    raise ValueError(f"no image for {stem}")


def find_svg(data_dir, stem):
    hits = [p for p in glob.glob(os.path.join(data_dir, glob.escape(stem) + "_gt_*.svg"))
            if _SVG.match(os.path.basename(p)) and _SVG.match(os.path.basename(p)).group("stem") == stem]
    if len(hits) != 1:
        raise ValueError(f"{stem}: {len(hits)} ground-truth SVG files")
    return hits[0]


def image_dpi(path):
    from PIL import Image
    with Image.open(path) as im:
        d = im.info.get("dpi")
        mode = im.mode
    return ([round(float(d[0]), 3), round(float(d[1]), 3)] if d else None), mode


def build_plan(data_dir, stem, out_root, make_check=True):
    pid = plan_id_of(stem)
    img_path = find_image(data_dir, stem)
    svg_path = find_svg(data_dir, stem)
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    polys, incident, wh, notes = parse_svg(svg_path)
    if wh[0] is not None and (int(round(wh[0])), int(round(wh[1]))) != (W, H):
        notes.append(f"SVG size {wh} differs from the image size {[W, H]}; SVG coordinates used as image px")
    s = CANVAS / max(W, H)
    nw, nh = int(round(W * s)), int(round(H * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((CANVAS, CANVAS, 3), 255, dtype=np.uint8)
    canvas[:nh, :nw] = small

    by_id = {p["id"]: p for p in polys}
    walls = [p for p in polys if p["cls"] == "Wall" and len(p["points"]) >= 3]
    seps = [p for p in polys if p["cls"] == "Separation" and len(p["points"]) >= 3]
    rooms = [p for p in polys if p["cls"] == "Room" and len(p["points"]) >= 3]
    openings = [p for p in polys if p["cls"] in ("Door", "Window", "Parking") and len(p["points"]) >= 3]
    other = sorted({p["cls"] for p in polys} - {"Wall", "Separation", "Room", "Door", "Window", "Parking"})
    if not walls:
        raise ValueError("no Wall polygons in SVG")
    if other:
        notes.append(f"classes ignored: {other} ({sum(p['cls'] in other for p in polys)} polygons)")
    names = sorted({p["transcription"] for p in polys if p["transcription"]})

    frames = {}
    for p in walls + seps:
        f = wall_frame(p["points"])
        if f is not None:
            f["id"] = p["id"]
            f["cls"] = p["cls"]
            frames[p["id"]] = f
    walls_union = unary_union([frames[p["id"]]["geom"] for p in walls if p["id"] in frames])

    room_m = np.zeros((CANVAS, CANVAS), np.uint8)
    bound_m = np.zeros((CANVAS, CANVAS), np.uint8)
    open_m = np.zeros((CANVAS, CANVAS), np.uint8)
    open_src_m = np.zeros((CANVAS, CANVAS), np.uint8)

    rooms_out = []
    for r in rooms:
        cpts = r["points"] * s
        tmp = np.zeros((CANVAS, CANVAS), np.uint8)
        npx = fill_polygon(tmp, cpts, 1)
        room_m |= tmp
        rooms_out.append({"id": len(rooms_out), "name": None, "svg_type": "Room", "class_index": None,
                          "counts_as_room": bool(npx > 0), "pixels": int(npx),
                          "polygon": np.round(cpts, 3).tolist(), "source_id": r["id"]})
    sep_m = np.zeros((CANVAS, CANVAS), np.uint8)
    for p in seps:
        fill_polygon(sep_m, p["points"] * s, 1)
    room_m |= sep_m

    walls_out = []
    for wl in walls:
        cpts = wl["points"] * s
        fill_polygon(bound_m, cpts, 1)
        f = frames.get(wl["id"])
        rec = {"id": len(walls_out), "type": "wall", "polygon": np.round(cpts, 3).tolist(), "source_id": wl["id"]}
        if f is not None:
            half = 0.5 * f["L"] * f["u"]
            rec["axis"] = np.round(np.array([f["c0"] - half, f["c0"] + half]) * s, 3).tolist()
            rec["thickness"] = round(float(f["t"] * s), 3)
        walls_out.append(rec)
    wall_index = {w["source_id"]: w["id"] for w in walls_out}

    openings_out = []
    n_fallback = {"door": 0, "window": 0}
    n_host_source = {"kept_as_drawn": 0, "incident_or_nearby_wall": 0, "incident_separation": 0,
                     "none": 0, "host_line_axis": 0, "host_line_end": 0}
    for op in sorted(openings, key=lambda d: d["order"]):
        typ = "window" if op["cls"] == "Window" else "door"
        sub = {"Door": "door", "Parking": "parking", "Window": "window"}[op["cls"]]
        if drawn_in_wall(op["points"]):
            pts, host, drawn = op["points"], [], "as_drawn"
            n_host_source["kept_as_drawn"] += 1
        else:
            inc = incident.get(op["id"], set())
            g = shp(op["points"])
            reach = 0.25 * max(np.ptp(op["points"][:, 0]), np.ptp(op["points"][:, 1])) + 3.0
            near = {p["id"] for p in walls if p["id"] in frames and frames[p["id"]]["geom"].distance(g) <= reach}
            ids = sorted((set(i for i in inc if i in frames and frames[i]["cls"] == "Wall")) | near)
            src = "incident_or_nearby_wall"
            if not ids:
                ids = sorted(i for i in inc if i in frames and frames[i]["cls"] == "Separation")
                src = "incident_separation"
            res = redraw_opening(op["points"], candidate_lines([frames[i] for i in ids], op["points"]),
                                 walls_union) if ids else None
            if res is None:
                pts, host, drawn = op["points"], [], "source_polygon"
                n_fallback[typ] += 1
                n_host_source["none"] += 1
            else:
                pts, host, drawn = res[0], [wall_index.get(i, f"separation:{i}") for i in res[1]], "host_wall"
                n_host_source[src] += 1
                n_host_source["host_line_" + res[3]] += 1
        cpts = pts * s
        csrc = op["points"] * s
        fill_polygon(open_m, cpts, 2 if typ == "door" else 3)
        fill_polygon(open_src_m, csrc, 2 if typ == "door" else 3)
        openings_out.append({"id": len(openings_out), "type": typ, "subtype": sub,
                             "polygon": np.round(cpts, 3).tolist(), "polygon_source": np.round(csrc, 3).tolist(),
                             "source_id": op["id"], "host": host, "drawn_by": drawn,
                             "iou_with_source": round(poly_iou(pts, op["points"]), 4)})

    def compose(openm):
        lab = np.zeros((CANVAS, CANVAS), np.uint8)
        lab[room_m > 0] = 4
        lab[bound_m > 0] = 1
        lab[openm > 0] = openm[openm > 0]
        outside = np.ones((CANVAS, CANVAS), bool)
        outside[:nh, :nw] = False
        n_out = int((lab[outside] > 0).sum())
        lab[outside] = 0
        return lab, n_out

    label, n_outside = compose(open_m)
    label_src, _ = compose(open_src_m)

    plan_dir = os.path.join(out_root, pid)
    od = os.path.join(plan_dir, "gt")
    os.makedirs(od, exist_ok=True)
    os.makedirs(os.path.join(plan_dir, "alt"), exist_ok=True)
    img_copy = os.path.join(plan_dir, os.path.basename(img_path))
    shutil.copyfile(img_path, img_copy)
    cv2.imwrite(os.path.join(od, "image_1024.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(od, "label.png"), label)
    cv2.imwrite(os.path.join(plan_dir, "alt", "label_source_openings.png"), label_src)
    with open(os.path.join(od, "rooms.json"), "w") as f:
        json.dump({"plan": pid, "rooms": rooms_out, "names_available": False}, f)
    with open(os.path.join(od, "walls.json"), "w") as f:
        json.dump({"plan": pid, "walls": walls_out}, f)
    with open(os.path.join(od, "openings.json"), "w") as f:
        json.dump({"plan": pid, "openings": openings_out}, f)
    dpi, mode = image_dpi(img_path)
    npx = CANVAS * CANVAS
    img_px = nw * nh
    ious = {t: [o["iou_with_source"] for o in openings_out if o["subtype"] == t and o["drawn_by"] == "host_wall"]
            for t in ("door", "parking", "window")}
    meta = {
        "plan": pid, "key": pid, "dataset": "CVC-FP", "source_stem": stem, "style_family": style_family(stem),
        "image": os.path.basename(img_path), "svg": os.path.basename(svg_path),
        "image_mode": mode, "image_dpi_metadata": dpi,
        "original_size_wh": [W, H], "scale": s, "resized_wh": [nw, nh], "canvas": CANVAS,
        "printed_scale": None, "names_available": False, "room_names_in_svg": names,
        "counts": {"rooms": sum(r["counts_as_room"] for r in rooms_out),
                   "degenerate_rooms": sum(r["pixels"] == 0 for r in rooms_out),
                   "walls": len(walls_out), "separations": len(seps),
                   "doors": sum(o["subtype"] == "door" for o in openings_out),
                   "parking_doors": sum(o["subtype"] == "parking" for o in openings_out),
                   "windows": sum(o["type"] == "window" for o in openings_out),
                   "openings_redrawn_on_host": sum(o["drawn_by"] == "host_wall" for o in openings_out),
                   "openings_kept_as_drawn": sum(o["drawn_by"] == "as_drawn" for o in openings_out),
                   "openings_source_polygon_no_host": sum(o["drawn_by"] == "source_polygon" for o in openings_out),
                   "host_from": n_host_source,
                   "walls_under_4px_extent": int(sum(np.ptp(np.round(w["points"][:, 0])) < 4
                                                     or np.ptp(np.round(w["points"][:, 1])) < 4 for w in walls))},
        "opening_iou_with_source_median": {t: (float(np.median(v)) if v else None) for t, v in ious.items()},
        "separation_pixels_as_room": int(((sep_m > 0) & (label == 4)).sum()),
        "pixel_fraction_of_canvas": {LABEL_NAMES[k]: float((label == k).sum()) / npx for k in range(5)},
        "pixel_fraction_of_image": {LABEL_NAMES[k]: float((label[:nh, :nw] == k).sum()) / img_px
                                    for k in range(5)},
        "labelled_pixels_clipped_outside_image": n_outside,
        "notes": notes[:20], "n_notes": len(notes),
    }
    with open(os.path.join(od, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if make_check:
        write_check(canvas, label, rooms_out, openings_out, os.path.join(od, "check.png"))
    return meta, img_copy, od


COLOURS = {1: (0, 0, 0), 2: (255, 140, 0), 3: (30, 110, 255), 4: (60, 180, 75)}


def write_check(canvas, label, rooms, openings, path):
    """Overlay: boundary black, door orange, window blue, room green, room outlines dark green, source
    opening polygons outlined in purple."""
    over = canvas.astype(np.float32).copy()
    for k, col in COLOURS.items():
        m = label == k
        a = 0.55 if k != 4 else 0.30
        over[m] = (1 - a) * over[m] + a * np.array(col, np.float32)
    over = over.clip(0, 255).astype(np.uint8)
    for r in rooms:
        pts = np.round(np.array(r["polygon"]) - 0.5).astype(np.int32)
        cv2.polylines(over, [pts], True, (0, 120, 0), 1, cv2.LINE_AA)
    for o in openings:
        pts = np.round(np.array(o["polygon_source"]) - 0.5).astype(np.int32)
        cv2.polylines(over, [pts], True, (150, 0, 150), 1, cv2.LINE_AA)
    cv2.imwrite(path, cv2.cvtColor(over, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CVC-FP ImagesGT folder")
    ap.add_argument("--out", required=True, help="root of the converted set (one folder per plan)")
    ap.add_argument("--plans", help="file of dataset stems; default: every <stem>_gt_<n>.svg in --data")
    ap.add_argument("--manifest", help="write the run manifest TSV here")
    ap.add_argument("--plan-list", help="write the plan ids here, one per line")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    if a.plans:
        stems = [p.strip() for p in open(a.plans) if p.strip()]
    else:
        stems = sorted(_SVG.match(os.path.basename(p)).group("stem")
                       for p in glob.glob(os.path.join(a.data, "*_gt_*.svg")) if _SVG.match(os.path.basename(p)))
    os.makedirs(a.out, exist_ok=True)
    fail_path = os.path.join(a.out, "_failures.txt")
    if os.path.exists(fail_path):
        os.remove(fail_path)
    rows = []
    for stem in stems:
        try:
            meta, img_copy, od = build_plan(a.data, stem, a.out, make_check=not a.no_check)
            rows.append((meta["plan"], os.path.abspath(img_copy), os.path.abspath(od)))
        except Exception as e:
            with open(fail_path, "a") as f:
                f.write(f"{stem}\t{type(e).__name__}: {e}\n")
            traceback.print_exc(file=sys.stderr)
    rows.sort()
    if a.manifest:
        with open(a.manifest, "w") as f:
            f.write("plan_id\timage\ttier\tscale\tgt_dir\n")
            for pid, img, gt in rows:
                f.write(f"{pid}\t{img}\t\t\t{gt}\n")
    if a.plan_list:
        with open(a.plan_list, "w") as f:
            f.write("".join(pid + "\n" for pid, _, _ in rows))
    print(f"built {len(rows)}, failed {len(stems) - len(rows)}, of {len(stems)}")


if __name__ == "__main__":
    main()
