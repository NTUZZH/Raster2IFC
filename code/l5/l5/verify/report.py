"""Verification report of one plan (schema/report-v1.json): `verify(...)` and `write_report(...)`.

Frames and units: the input state, the sheet and every coordinate in the report are in the SHEET frame
(sheet pixels, x right, y down); thickness in sheet px. The checks are in l5/verify/checks.py.

verify(state, sheet_gray, mode, params=None, rendered_back=None, *, plan_id=None, labels=None,
       doubt_boxes=None, geometry_path=None) -> report dict
  state          geometry-v1 State (or a single Plan with `sheet_size`), in the sheet frame;
  sheet_gray     uint8 H x W (or an l5.io.Sheet);
  mode           'scan' (elements rasterised directly) or 'drafting' (drawn band = thickness + outline);
  params         loaded dict, path or None (l5/verify/params.json); its SHA-1 is `thresholds_sha1`;
  rendered_back  None (check the state's elements) or {'map': map.json path or dict of the BUILT IFC rendered
                 back by code/renderer, 'model_to_sheet': 2 x 3 affine model m -> sheet px, or 'build_json':
                 the build's build.json (its plan record gives model_to_sheet and its id_map the element ids),
                 optional 'id_map': {element id: GlobalId}}; the elements checked are then the map's
                 primitives (wall_outline polygons, door and window symbols, column polygons, room_name
                 anchors) mapped into the sheet frame;
  labels         the detect stage's room labels [{'name', 'anchor': [x, y] sheet px}] for the label test;
  doubt_boxes    the refinement stage's focus boxes [[x0, y0, x1, y1] sheet px]; default: read from
                 plan.refinement; recorded per element as evidence only (in_doubt_box);
  geometry_path  the state file, whose SHA-1 becomes `geometry_sha1` (else the SHA-1 of the canonical JSON
                 of the state).
Review list: every element whose verdict is not 'supported', ordered unsupported, suspect_position,
suspect_thickness (within a group by score, lowest first, then id), then the missed boxes (ids m0, m1, ...)
by ink area, largest first.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
from pathlib import Path

import cv2
import jsonschema
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ..build import state_from_map as sfm
from ..measure import drafting as mdraft
from ..measure import load_params as load_measure_params
from ..measure.params import load_params as _load
from ..paths import SCHEMA_DIR
from ..raster import poly_ok, seg_geom
from ..state import Plan, State, to_dict
from . import checks as C

log = logging.getLogger(__name__)
PARAMS_PATH = Path(__file__).with_name("params.json")
CLASSES = ("wall", "column", "door", "window", "room")
MAIN_KEY = {"wall": ("wall", "support_min"), "door": ("door", "arc_min"), "window": ("window", "support_min"),
            "room": ("room", "edge_min"), "column": ("column", "fill_min")}
_SCHEMA = None


def load_params(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    return _load(path or PARAMS_PATH, overrides)


def report_schema() -> dict:
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = json.loads((SCHEMA_DIR / "report-v1.json").read_text())
    return _SCHEMA


def validate_report(rep: dict) -> None:
    jsonschema.validate(rep, report_schema(), cls=jsonschema.Draft202012Validator)


def main_thresholds(P: dict, mode: str = "scan") -> dict:
    """{class: main threshold} of a loaded verify parameter dict in one mode (a '<key>_<mode>' entry, where
    present, replaces the key)."""
    return {c: float(P[b].get(f"{k}_{mode}", P[b][k])) for c, (b, k) in MAIN_KEY.items()}


# ------------------------------------------------------------------ rendered-back elements
def _affine(A) -> np.ndarray:
    return np.asarray(A, float).reshape(2, 3)


def _compose(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A o B for 2 x 3 affines (apply B first)."""
    A3 = np.vstack([A, [0, 0, 1]])
    B3 = np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def _apply(A: np.ndarray, pts) -> list:
    p = np.atleast_2d(np.asarray(pts, float))[:, :2]
    return (p @ A[:, :2].T + A[:, 2]).tolist()


def _map_prims_to_sheet(prims: list[dict], A: np.ndarray) -> list[dict]:
    out = []
    for p in prims:
        q = dict(p)
        for k in ("points_px", "drawn_lines_px"):
            if p.get(k):
                if k == "drawn_lines_px":
                    q[k] = [_apply(A, ln) for ln in p[k]]
                else:
                    q[k] = _apply(A, p[k])
        if p.get("holes_px"):
            q["holes_px"] = [_apply(A, h) for h in p["holes_px"]]
        for k in ("hinge_px", "anchor_px"):
            if p.get(k):
                q[k] = _apply(A, [p[k]])[0]
        out.append(q)
    return out


def _rb_inputs(rb: dict, plan_id: str) -> tuple[dict, np.ndarray, dict]:
    """(map dict, rendered px -> sheet px affine, id_map {element id: GlobalId})."""
    m = rb["map"]
    if not isinstance(m, dict):
        m = json.loads(Path(m).read_text())
    m2s, id_map = rb.get("model_to_sheet"), rb.get("id_map")
    if rb.get("build_json"):
        bj = json.loads(Path(rb["build_json"]).read_text())
        prec = next((p for p in bj.get("plans", []) if p.get("plan_id") == plan_id), None)
        if m2s is None and prec is not None:
            m2s = prec["model_to_sheet"]
        if id_map is None:
            id_map = (bj.get("id_map") or {}).get(plan_id, {})
    if m2s is None:
        raise ValueError("rendered_back needs 'model_to_sheet' or 'build_json'")
    A = _compose(_affine(m2s), _affine(m["sheet"]["px_to_model"]))
    return m, A, id_map or {}


def elements_from_rendered(plan: Plan, rb: dict, size: list[int]) -> tuple[dict, dict]:
    """Check records of the elements as built (sheet px) and info {absent: [...], room_anchors: {...}}.

    Ids: the state's element ids through the id map (GlobalId -> the first element id in state order;
    'members' lists every id the built element carries, e.g. walls joined by the build). A GlobalId that
    yields several straight runs gives ids '<id>~1', '<id>~2', ... for the extra runs. State elements whose
    GlobalId draws nothing on the rendered-back sheet are returned in info['absent'].
    Railings: the verification render-back (l5.pipeline._render_back, code/renderer/render_back.py) draws a
    built IfcRailing as a below-cut footprint outline, so it comes back here as a wall record with kind
    'railing' and part 'below_cut' and is screened by the wall tests with the thin outline weight
    (checks.wall_outline), like a low wall; a railing missing from the map (a render-back without railings, or
    a railing without geometry) is absent and unsupported.
    """
    m, A, id_map = _rb_inputs(rb, plan.plan_id)
    prims = _map_prims_to_sheet(m["primitives"], A)
    gid_ids: dict[str, list[str]] = {}
    order = [x.id for x in plan.walls + plan.columns + plan.doors + plan.windows + plan.rooms]
    for eid in order:
        g = id_map.get(eid) or next((x.globalid for x in plan.walls + plan.columns + plan.doors + plan.windows
                                     + plan.rooms if x.id == eid), None)
        if g:
            gid_ids.setdefault(g, []).append(eid)
    ppm = plan.scale.px_per_m if plan.scale and plan.scale.px_per_m else 100.0

    def ident(gid, k=0):
        ids = gid_ids.get(gid) or [f"g:{gid}"]
        return (ids[0] if k == 0 else f"{ids[0]}~{k}"), ids

    walls_b = (sfm.walls_from_map(prims, ppm) if "px_per_m" in inspect.signature(sfm.walls_from_map).parameters
               else sfm.walls_from_map(prims))
    walls, seen = [], {}
    for w in walls_b:
        k = seen.get(w.globalid, 0)
        seen[w.globalid] = k + 1
        eid, members = ident(w.globalid, k)
        walls.append({"id": eid, "cls": "wall", "a": list(w.a), "b": list(w.b), "t": float(w.thickness_px),
                      "kind": w.kind, "globalid": w.globalid, "members": members,
                      "part": str(w.__dict__.get("part") or "cut")})
    doors_b, wins_b = sfm.openings_from_map(prims, walls_b, {}, ppm)
    ops = {"doors": [], "windows": []}
    fb = 0.2 * ppm
    for key, cls, src in (("doors", "door", doors_b), ("windows", "window", wins_b)):
        for o in src:
            host = o.__dict__.get("_host_obj")
            t = float(host.thickness_px) if host is not None else C.opening_thickness(walls, o.a, o.b, fb)
            eid, members = ident(o.globalid)
            ops[key].append({"id": eid, "cls": cls, "a": list(o.a), "b": list(o.b), "t": t, "globalid": o.globalid,
                             "members": members})
    cols = []
    for p in prims:
        if p["kind"] == "column":
            eid, members = ident(p["globalid"])
            cols.append({"id": eid, "cls": "column", "geom": poly_ok(p["points_px"]), "globalid": p["globalid"],
                         "members": members})
    anchors = {p["globalid"]: p.get("anchor_px") for p in prims if p["kind"] == "room_name" and p.get("globalid")}
    rooms = []
    for r in plan.rooms:
        g = id_map.get(r.id) or r.globalid
        rec = {"id": r.id, "cls": "room", "name": r.name, "outdoor": bool(r.outdoor), "geom": poly_ok(r.polygon),
               "globalid": g}
        if id_map:                       # the build's id map names every room it wrote
            if r.id in id_map:
                rooms.append(rec | ({"printed_anchor": anchors[g]} if g in anchors else {}))
        elif anchors:                    # no id map: a printed name shows the room was built
            if g in anchors:
                rooms.append(rec | {"printed_anchor": anchors[g]})
        else:
            rooms.append(rec)
    drawn = {x["globalid"] for x in walls + ops["doors"] + ops["windows"] + cols} | set(anchors)
    absent = []
    for kind, items in (("wall", plan.walls), ("column", plan.columns), ("door", plan.doors),
                        ("window", plan.windows), ("room", plan.rooms if (anchors or id_map) else [])):
        for x in items:
            g = id_map.get(x.id) or x.globalid
            if kind == "room":
                if (id_map and x.id not in id_map) or (not id_map and g not in anchors):
                    absent.append((kind, x))
            elif not g or g not in drawn:
                absent.append((kind, x))
    return ({"walls": walls, "doors": ops["doors"], "windows": ops["windows"], "rooms": rooms, "columns": cols},
            {"absent": absent})


# ------------------------------------------------------------------ verify
def _consistent(rec: dict, res: dict, main: float) -> dict:
    """The check result with hard_fail set so that the stored score and hard_fail determine the verdict:
    not supported <=> hard_fail or score < main threshold (the scorer re-derives flags with this rule). A
    verdict other than supported whose score clears the threshold comes from a rule that is not the score, so
    it is a hard failure; a supported element whose score misses the threshold is a check error."""
    sc = float(min(1.0, max(0.0, res["score"])))
    if res["verdict"] != "supported":
        if not res["hard_fail"] and sc >= main:
            return dict(res, hard_fail=True)
        return res
    if res["hard_fail"] or sc < main:
        raise ValueError(f"{rec['cls']} {rec['id']}: supported with score {sc:.3f} below {main} or a hard failure")
    return res


def _hidden_factory(walls: list[dict], openings: list[dict], pad: float):
    """Function wall -> union of the other walls' and all openings' bands (sheet px, buffered by pad) near the
    wall, or None: the places where a face of the wall is shared and therefore not drawn."""
    bands = [(w["id"], seg_geom(w["a"], w["b"], max(w["t"], 1e-3))) for w in walls]
    bands += [(None, seg_geom(o["a"], o["b"], max(o["t"], 1e-3))) for o in openings]
    bands = [(i, g) for i, g in bands if g is not None]
    tree = STRtree([g for _, g in bands])

    def hidden_of(w):
        me = seg_geom(w["a"], w["b"], max(w["t"], 1e-3))
        if me is None:
            return None
        idx = tree.query(me.buffer(pad + 2.0))
        gs = [bands[k][1].buffer(pad) for k in idx if bands[k][0] != w["id"]]
        if not gs:
            return None
        u = unary_union(gs)
        shapely.prepare(u)
        return u
    return hidden_of


def _geom_ev(rec: dict) -> dict:
    if rec["cls"] in ("wall", "door", "window"):
        return {"a": [round(v, 2) for v in rec["a"]], "b": [round(v, 2) for v in rec["b"]], "t": round(rec["t"], 3)}
    g = rec.get("geom")
    if g is None:
        return {"polygon": None}
    return {"polygon": [[round(x, 2), round(y, 2)] for x, y in list(g.exterior.coords)[:-1]]}


def _state_sha1(state, geometry_path) -> str:
    if geometry_path:
        return hashlib.sha1(Path(geometry_path).read_bytes()).hexdigest()
    d = to_dict(state) if isinstance(state, State) else state
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _plan_of(state, plan_id):
    if isinstance(state, Plan):
        return state
    plans = state.plans
    if plan_id is None:
        return plans[0]
    return next(p for p in plans if p.plan_id == plan_id)


def _absent_record(kind: str, x, size) -> dict:
    if kind in ("wall", "door", "window"):
        rec = {"id": x.id, "cls": kind, "a": [float(v) for v in x.a], "b": [float(v) for v in x.b],
               "t": float(getattr(x, "thickness_px", 0) or 0), "globalid": x.globalid}
    else:
        rec = {"id": x.id, "cls": kind, "geom": poly_ok(x.polygon), "globalid": x.globalid}
    return rec


def verify(state, sheet_gray, mode: str = "scan", params=None, rendered_back: dict | None = None, *,
           plan_id: str | None = None, labels: list[dict] | None = None, doubt_boxes: list | None = None,
           geometry_path: str | Path | None = None, sheet_size: list[int] | None = None,
           delivered_scale: dict | None = None) -> dict:
    """Report dict of one plan, validated against schema/report-v1.json (module docstring).

    `delivered_scale` (a run with a scale stated by the user, l5.measure.stated_scale.delivered_scale): the delivered
    scale of the plan, its source and the scale-bar warning, written as summary.delivered_scale (absent otherwise)."""
    if mode not in ("scan", "drafting"):
        raise ValueError(f"unknown verification mode {mode!r}")
    P = params if isinstance(params, dict) else load_params(params)
    MP = load_measure_params()
    gray = sheet_gray.gray if hasattr(sheet_gray, "gray") else np.asarray(sheet_gray)
    dpi = getattr(sheet_gray, "dpi", None)
    H, W = gray.shape
    size = [W, H]
    plan = _plan_of(state, plan_id)
    sheet_path = (state.sheet.get("path") if isinstance(state, State) else None) or getattr(sheet_gray, "path", "") or ""
    ctx = {"scan_params": MP["scan"], "draft_params": MP["drafting"], "outline": 0.0, "dk": None, "mode": mode}
    close_px = None
    if mode == "drafting":
        ctx["dk"] = mdraft.darkness(gray)
        px_mm = float(dpi or P["drafting"]["default_dpi"]) / 25.4
        ctx["outline"] = float(P["drafting"]["outline_mm"]) * px_mm
        ctx["outline_thin"] = float(P["drafting"]["thin_mm"]) * px_mm
        close_px = P["ink"]["close_outline_drafting"] * ctx["outline"]
    ink = C.ink_maps(gray, P, MP["scan"], close_px)
    absent = []
    if rendered_back is not None:
        el, info = elements_from_rendered(plan, rendered_back, size)
        absent = info["absent"]
    else:
        el = C.elements_from_plan(plan, size)
    walls, doors, windows, rooms, cols = el["walls"], el["doors"], el["windows"], el["rooms"], el["columns"]
    ppm = plan.scale.px_per_m if plan.scale else None
    t_med = float(np.median([w["t"] + C.wall_outline(w, ctx) for w in walls])) if walls else 10.0
    openings = doors + windows

    ctx["openings"] = openings
    if mode == "drafting":
        ctx["hidden_of"] = _hidden_factory(walls, openings, float(P["offset"]["hidden_pad"]))
    results: list[tuple[dict, dict]] = []
    for w in walls:
        results.append((w, C.check_wall(w, ink, openings, mode, ctx, P)))
    for o in doors:
        results.append((o, C.check_door(o, ink, ctx, P)))
    for o in windows:
        results.append((o, C.check_window(o, ink, ctx, P)))

    wall_g = [seg_geom(w["a"], w["b"], w["t"] + C.wall_outline(w, ctx)) for w in walls]
    open_g = [seg_geom(o["a"], o["b"], o["t"] + ctx["outline"]) for o in openings]
    col_g = [c["geom"] for c in cols]
    room_g = [r["geom"] for r in rooms]
    k = max(3, int(round(0.5 * t_med)))
    wall_like = cv2.morphologyEx(ink.closed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0
    share, missed, open_mask, bbox = C.unexplained(ink, wall_g, open_g, room_g, col_g, wall_like,
                                                  plan.building_box_px, ppm, t_med, P)
    anchors = [(lb["name"], tuple(lb["anchor"])) for lb in (labels or []) if lb.get("name") and lb.get("anchor")]
    indoor = [r for r in rooms if not r["outdoor"]]
    labels_on_sheet = (bool(anchors) and bool(indoor)
                       and sum(bool(r["name"]) for r in indoor) >= P["room"]["named_share"] * len(indoor))
    wd = [np.subtract(w["b"], w["a"], dtype=float) for w in walls]
    wall_dirs = np.array([d / np.hypot(*d) for d in wd if np.hypot(*d) > 1e-6]).reshape(-1, 2)
    bg = [g.buffer(P["room"]["band_pad"]) for g in wall_g + col_g if g is not None and not g.is_empty]
    bands = unary_union(bg) if bg else None
    if bands is not None:
        shapely.prepare(bands)
    pad = float(P["room"][f"shared_edge_px_{mode}"])
    for r in rooms:
        shared = None
        if pad > 0:
            others = [o["geom"].exterior.buffer(pad) for o in rooms if o is not r and o["geom"] is not None]
            shared = unary_union(others) if others else None
            if shared is not None:
                shapely.prepare(shared)
        res = C.check_room(r, ink, wall_like, open_mask, anchors, t_med, labels_on_sheet, P, shared, bands, wall_dirs)
        if "printed_anchor" in r:
            res["evidence"]["printed_anchor"] = r["printed_anchor"]
        results.append((r, res))
    for c in cols:
        results.append((c, C.check_column(c, ink, open_mask, P)))
    for kind, x in absent:
        rec = _absent_record(kind, x, size)
        results.append((rec, {"verdict": "unsupported", "score": 0.0, "hard_fail": True,
                              "evidence": {"reason": "absent from the rendered-back sheet"}}))

    boxes = doubt_boxes if doubt_boxes is not None else C.doubt_boxes_of(plan)
    order = {c: i for i, c in enumerate(CLASSES)}
    elements = []
    mains = main_thresholds(P, mode)
    for rec, res in results:
        res = _consistent(rec, res, mains[rec["cls"]])
        ev = dict(res["evidence"])
        ev["geom"] = _geom_ev(rec)
        ev["hard_fail"] = bool(res["hard_fail"])
        ev["in_doubt_box"] = C.in_any_box(C.element_geom(rec), boxes)
        if rec.get("members"):
            ev["members"] = rec["members"]
        e = {"id": rec["id"], "class": rec["cls"], "verdict": res["verdict"],
             "score": float(min(1.0, max(0.0, res["score"]))), "evidence": ev, "globalid": rec.get("globalid"),
             "flag": res["verdict"] != "supported"}
        if rec["cls"] == "wall":
            e["kind"] = rec.get("kind", "wall")
        elements.append(e)
    elements.sort(key=lambda e: order[e["class"]])

    for i, m in enumerate(missed):
        m["id"] = f"m{i}"
        m["in_doubt_box"] = C.in_any_box(Polygon.from_bounds(*m["box"]), boxes)
        m["note"] = "wall-like ink no element explains"
    flagged = [e for e in elements if e["verdict"] != "supported"]
    flagged.sort(key=lambda e: (C.SEVERITY[e["verdict"]], e["score"], e["id"]))
    review = [e["id"] for e in flagged] + [m["id"] for m in missed]

    counts = {}
    for c in CLASSES:
        ec = [e for e in elements if e["class"] == c]
        counts[c] = {"n": len(ec), **{v: sum(e["verdict"] == v for e in ec) for v in C.SEVERITY}}
    doubt = {"boxes": len(boxes),
             "flagged_in_box": sum(e["flag"] and e["evidence"]["in_doubt_box"] for e in elements),
             "flagged_outside": sum(e["flag"] and not e["evidence"]["in_doubt_box"] for e in elements),
             "supported_in_box": sum((not e["flag"]) and e["evidence"]["in_doubt_box"] for e in elements),
             "missed_in_box": sum(m["in_doubt_box"] for m in missed)}
    sweep = {c: list(P["sweep"][c]) for c in CLASSES}
    rep = {
        "version": "report-v1", "sheet_path": str(sheet_path), "plan_id": plan.plan_id,
        "geometry_sha1": _state_sha1(state, geometry_path), "thresholds_sha1": P["_sha1"], "mode": mode,
        "elements": elements, "missed": missed, "review_list": review,
        "summary": {"counts": counts, "review_list_length": len(review), "flagged": len(flagged),
                    "missed_boxes": len(missed), "unexplained_ink_share": round(share, 4),
                    "sheet_size_px": size, "building_box_px": bbox, "ink_threshold": ink.thr,
                    "stroke_width_px": ink.lw, "median_wall_t_px": round(t_med, 2),
                    "outline_px": round(ctx["outline"], 3), "thresholds": main_thresholds(P, mode), "sweep": sweep,
                    "doubt": doubt, "rendered_back": rendered_back is not None,
                    "absent_from_rendered_back": [x.id for _, x in absent],
                    "px_per_m": ppm, "guard_params_sha1": MP["_sha1"]},
    }
    if delivered_scale is not None:
        rep["summary"]["delivered_scale"] = delivered_scale
    rep = json.loads(json.dumps(rep, default=_json_default))
    validate_report(rep)
    log.info("verify %s plan %s: %d elements, %d flagged, %d missed boxes", mode, plan.plan_id, len(elements),
             len(flagged), len(missed))
    return rep


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ------------------------------------------------------------------ annotated image
COLOURS = {"supported": (34, 150, 70), "suspect_thickness": (240, 140, 0), "suspect_position": (240, 140, 0),
           "unsupported": (215, 35, 35), "missed": (110, 110, 110)}


def _font(px: int):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _dashed_rect(d: ImageDraw.ImageDraw, b, col, width: int, dash: int) -> None:
    x0, y0, x1, y1 = b
    for (xa, ya, xb, yb) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = max(abs(xb - xa), abs(yb - ya))
        n = max(1, int(L // (2 * dash)))
        for i in range(n + 1):
            s0, s1 = (2 * i * dash) / max(L, 1), min(1.0, (2 * i + 1) * dash / max(L, 1))
            if s0 >= 1:
                break
            d.line([(xa + (xb - xa) * s0, ya + (yb - ya) * s0), (xa + (xb - xa) * s1, ya + (yb - ya) * s1)],
                   fill=col + (255,), width=width)


def draw_report(report: dict, sheet_gray: np.ndarray) -> Image.Image:
    """RGB image of the sheet with every element in its verdict colour (supported green, suspect orange,
    unsupported red; walls, doors and windows as translucent bands, rooms and columns as outlines), the
    missed boxes dashed grey, and a legend in the top-left corner."""
    gray = sheet_gray.gray if hasattr(sheet_gray, "gray") else np.asarray(sheet_gray)
    im = Image.fromarray(gray).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    W, H = im.size
    lw = max(2, int(round(max(W, H) / 1200)))
    for e in report["elements"]:
        col = COLOURS[e["verdict"]]
        g = e["evidence"].get("geom") or {}
        if "a" in g:
            band = seg_geom(g["a"], g["b"], max(g["t"], 2.0))
            if band is not None:
                a = 200 if e["class"] in ("door", "window") else 120
                d.polygon([tuple(c) for c in band.exterior.coords], fill=col + (a,))
        elif g.get("polygon"):
            xy = [tuple(p) for p in g["polygon"]]
            d.line(xy + [xy[0]], fill=col + (230,), width=lw + (1 if e["class"] == "column" else 0))
    for m in report["missed"]:
        _dashed_rect(d, m["box"], COLOURS["missed"], lw + 1, 6 * lw)
    out = Image.alpha_composite(im, ov)
    d2 = ImageDraw.Draw(out)
    fs = max(12, int(round(max(W, H) / 90)))
    font = _font(fs)
    items = [("supported", COLOURS["supported"]), ("suspect (thickness or position)", COLOURS["suspect_position"]),
             ("unsupported", COLOURS["unsupported"]), ("possible missed element", COLOURS["missed"])]
    pad, sw = fs // 2, fs
    tw = max(d2.textlength(t, font=font) for t, _ in items)
    bw, bh = int(pad * 3 + sw + tw), int(pad + len(items) * (fs + pad))
    d2.rectangle([pad, pad, pad + bw, pad + bh], fill=(255, 255, 255, 235), outline=(60, 60, 60, 255), width=1)
    for i, (t, c) in enumerate(items):
        y = pad + pad + i * (fs + pad)
        if t.startswith("possible"):
            _dashed_rect(d2, [2 * pad, y, 2 * pad + sw, y + fs], c, 2, max(2, fs // 5))
        else:
            d2.rectangle([2 * pad, y, 2 * pad + sw, y + fs], fill=c + (255,))
        d2.text((3 * pad + sw, y - fs * 0.1), t, fill=(0, 0, 0, 255), font=font)
    return out.convert("RGB")


def write_report(report: dict, out_dir: str | Path, sheet_gray) -> dict:
    """Write report.json and report.png to out_dir; return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    validate_report(report)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    draw_report(report, sheet_gray).save(out / "report.png")
    return {"json": str(out / "report.json"), "png": str(out / "report.png")}
