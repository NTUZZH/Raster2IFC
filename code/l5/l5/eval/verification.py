"""Scoring verification reports against ground truth.

The only module of the verification line that reads ground truth (rule G7). Everything is scored on the
1024 canvas (canvas-1024-v1: s = 1024 / max(W, H) of the sheet, pixel-centre rule), except the wall band IoU
against a ground-truth State, which is scored in the sheet frame (below).

Ground truth per report, either
  * a CubiCasa folder <gt>/<key>/ with label.png (canvas labels 0..4), rooms.json and openings.json (polygons
    already in canvas px; rooms with counts_as_room, outdoor spaces named 'Outdoor'), as Stage 0 built it; or
  * a ground-truth geometry-v1 State (rendered benchmark, gt/ of l5.render), rasterised with l5.raster
    (label map, element geometries in the canvas frame; indoor rooms count as rooms, outdoor rooms are the
    outdoor pool).
The prediction is taken from the report itself: each element's evidence.geom is the geometry that was
checked (the state's element in scan mode, the element as built in drafting mode), drawn on the canvas with
the rasteriser's rules (indoor rooms larger first, walls and columns, doors, windows; doors and windows at
the thickness recorded in the report).

"Wrong" per element:
  wall    band IoU < 0.5: the predicted band (axis a-b, thickness t) rasterised alone against the
          ground-truth walls and columns inside a corridor of max(3 px, 0.5 t) on each side of the band
          (flat caps; px of the frame the IoU is computed in); pixels that either side marks as door or window are left out on both sides.
          The frame depends on the ground truth:
            - rendered sheets (ground-truth State, sheet frame): both sides are rasterised in the SHEET
              frame at full resolution (pixel-centre rule, 1 px = 1 sheet px, 300 dpi), only inside the
              corridor's bounding box; ground-truth walls, columns, doors and windows are the State's own
              geometries (l5.raster.element_geoms at scale 1), the predicted doors and windows are the
              report's. Only ground-truth walls within 20 degrees of the predicted axis count as its
              ground truth; crossing ground-truth walls and columns are left out on both sides like doors
              and windows (at a junction the built band runs into the crossing wall, and a short wall's
              corridor would otherwise be filled by it). On the 1024 canvas a 0.1 m wall at 1:300 is about one pixel wide and its IoU is a
              rasterisation artefact (94 of 764 walls of a perfect-geometry run scored wrong there);
            - CubiCasa (canvas labels only): the canvas, as before, except that both bands are made at least
              3 canvas px wide before the IoU: a predicted band thinner than 3 px is drawn 3 px thick, and the
              ground-truth label-1 pixels inside the corridor that a 3 x 3 opening removes (parts under 3 px
              wide) are dilated by one pixel (3 x 3).
          On CubiCasa, a wrong wall with IoU < 0.1 (no labelled boundary within reach) is tagged "drawn but
          unlabelled" and reported as its own group.
  door, window  best IoU of the opening rectangle with a ground-truth polygon of its type < 0.3.
  room    best polygon IoU < 0.5 against indoor ground-truth rooms (outdoor rooms: the outdoor pool). On a
          rendered sheet whose storey documents spaces for part of the floor only (l5.eval.ignore), an
          indoor predicted room with more than half of its canvas pixels inside the ignore mask is tagged
          "drawn but unlabelled": wrong is left empty, so it is outside precision, recall, false-flag rate and
          the wrong counts, and it is reported as its own group (rooms_groups).
  column  not scored (no ground-truth definition in the analysis plan); listed in the CSV with wrong empty.
Flags: at the frozen threshold, flag = verdict != supported (the report's own verdict); at the two other
thresholds of a class, flag = evidence.hard_fail or score < threshold (the report guarantees that this rule
reproduces its verdicts at the frozen threshold; the scorer checks it and counts mismatches).
Rates per class: precision = wrong and flagged / flagged; recall = wrong and flagged / wrong; false-flag
rate = correct and flagged / correct.
Missed boxes: a box is a hit when it holds at least max(15, 0.1 x its ink area in canvas px) ground-truth
boundary pixels that the predicted label leaves uncovered (not 1, 2 or 3). True misses follow the detector's
own size rule in canvas px: the uncovered boundary inside the report's building box is opened with a square of
half the median wall thickness t (slivers along predicted bands vanish), and every 8-connected component at
least 2 t long and max(15, 2 t^2) in area is a true miss; it is found when a hit box overlaps it. Reported as
hits / boxes and found / true misses.
Review list: per sheet, its length (flags + boxes) against the number of wrong elements, and the share of
the wrong elements that are on the list.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from ..io import CANVAS
from ..raster import element_geoms, poly_ok, raster_centres, rasterise_state, seg_geom
from ..state import State, load_state
from .ignore import IGNORE_SHARE

WALL_IOU, OPEN_IOU, ROOM_IOU = 0.5, 0.3, 0.5
UNLABELLED_IOU = 0.1
CORRIDOR_MIN, CORRIDOR_FRAC = 3.0, 0.5     # px of the scoring frame, x t
WIDEN_MIN = 3.0                             # canvas px: least band width on CubiCasa
PARALLEL_COS = math.cos(math.radians(20.0))  # sheet frame: ground-truth walls within 20 degrees are the same run
MISS_MIN_PX, MISS_SHARE = 15, 0.1
SCORED = ("wall", "door", "window", "room")


@dataclass
class GroundTruth:
    """Canvas-frame ground truth of one plan: label map and polygons (canvas px)."""
    label: np.ndarray
    rooms_in: list = field(default_factory=list)
    rooms_out: list = field(default_factory=list)
    doors: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    source: str = "cubicasa"          # cubicasa | state
    key: str = ""
    sheet_walls: list = field(default_factory=list)   # state only: [(band, unit axis direction)], sheet px
    sheet_other: object = None        # state only: union of columns, doors and windows, sheet px
    room_ignore: np.ndarray | None = None   # canvas bool mask of the room ignore region, or None


def gt_from_cubicasa(folder: str | Path) -> GroundTruth:
    f = Path(folder)
    lab = np.asarray(Image.open(f / "label.png"))
    if lab.ndim == 3:
        lab = lab[..., 0]
    rooms = json.loads((f / "rooms.json").read_text())["rooms"]
    ops = json.loads((f / "openings.json").read_text())["openings"]

    def polys(items):
        return [g for g in (poly_ok(x["polygon"]) for x in items) if g is not None]
    return GroundTruth(label=lab, rooms_in=polys([r for r in rooms if r.get("counts_as_room")]),
                       rooms_out=polys([r for r in rooms if r.get("name") == "Outdoor"]),
                       doors=polys([o for o in ops if o["type"] == "door"]),
                       windows=polys([o for o in ops if o["type"] == "window"]), source="cubicasa", key=f.name)


def gt_from_state(state: State | str | Path, plan_id: str | None = None) -> GroundTruth:
    """Ground truth from a ground-truth geometry-v1 State (all its plans on one canvas when plan_id is None)."""
    st = load_state(state) if not isinstance(state, State) else state
    size = st.sheet["size_px"]
    plans = [p for p in st.plans if plan_id is None or p.plan_id == plan_id]
    lab = rasterise_state(plans, size)
    from ..io import canvas_scale
    s = canvas_scale(size)
    gt = GroundTruth(label=lab, source="state", key=str(plan_id or ""))
    sw, so = [], []
    for p in plans:
        g1 = element_geoms(p, size, 1.0)
        for w in p.walls:
            d = np.subtract(w.b, w.a, dtype=float)
            n = float(np.hypot(*d))
            if g1[w.id] is not None and not g1[w.id].is_empty and n > 0:
                sw.append((g1[w.id], d / n))
        so += [g1[x.id] for x in list(p.columns) + list(p.doors) + list(p.windows)
               if g1[x.id] is not None and not g1[x.id].is_empty]
        g = element_geoms(p, size, s)
        gt.rooms_in += [g[r.id] for r in p.rooms if not r.outdoor and g[r.id] is not None]
        gt.rooms_out += [g[r.id] for r in p.rooms if r.outdoor and g[r.id] is not None]
        gt.doors += [g[o.id] for o in p.doors if g[o.id] is not None]
        gt.windows += [g[o.id] for o in p.windows if g[o.id] is not None]
    gt.sheet_walls = sw
    gt.sheet_other = unary_union(so) if so else None
    return gt


def load_gt(src) -> GroundTruth:
    if isinstance(src, GroundTruth):
        return src
    if isinstance(src, State):
        return gt_from_state(src)
    p = Path(src)
    if p.is_dir() and (p / "state.json").exists():   # a rendered ground-truth folder: use its State
        return gt_from_state(p / "state.json")
    return gt_from_cubicasa(p) if p.is_dir() else gt_from_state(p)


# ------------------------------------------------------------------ prediction from the report
def _scaled_geom(ev_geom: dict, cls: str, s: float):
    if "a" in ev_geom:
        return seg_geom([v * s for v in ev_geom["a"]], [v * s for v in ev_geom["b"]], ev_geom["t"] * s)
    if ev_geom.get("polygon"):
        return poly_ok([[x * s, y * s] for x, y in ev_geom["polygon"]])
    return None


def pred_label(report: dict) -> np.ndarray:
    """Canvas label map of the checked elements (module docstring)."""
    W, H = report["summary"]["sheet_size_px"]
    s = CANVAS / max(W, H)
    size = (CANVAS, CANVAS)
    lab = np.zeros((CANVAS, CANVAS), np.uint8)
    els = report["elements"]
    rooms = []
    for e in els:
        if e["class"] == "room" and not e["evidence"].get("outdoor"):
            g = _scaled_geom(e["evidence"]["geom"], "room", s)
            if g is not None:
                rooms.append((round(g.area, 1), g))
    for _, g in sorted(rooms, key=lambda x: -x[0]):
        lab[raster_centres(g, size)] = 4
    gs = [_scaled_geom(e["evidence"]["geom"], e["class"], s) for e in els if e["class"] in ("wall", "column")]
    gs = [g for g in gs if g is not None and not g.is_empty]
    if gs:
        lab[raster_centres(unary_union(gs), size)] = 1
    for cls, v in (("door", 2), ("window", 3)):
        for e in els:
            if e["class"] == cls:
                g = _scaled_geom(e["evidence"]["geom"], cls, s)
                if g is not None and not g.is_empty:
                    lab[raster_centres(g, size)] = v
    lab[round(H * s):, :] = 0
    lab[:, round(W * s):] = 0
    return lab


def _iou(g, h) -> float:
    try:
        i, u = g.intersection(h).area, g.union(h).area
    except Exception:
        g, h = g.buffer(0), h.buffer(0)
        i, u = g.intersection(h).area, g.union(h).area
    return i / u if u > 0 else 0.0


# ------------------------------------------------------------------ wall band IoU
def _wall_iou_sheet(evg: dict, gt: GroundTruth, pred_open, W: int, H: int, s: float) -> float:
    """Band IoU of one predicted wall in the sheet frame (module docstring); evg = {a, b, t} in sheet px."""
    a, b, t = evg["a"], evg["b"], float(evg["t"])
    band = seg_geom(a, b, t)
    if band is None or band.is_empty:
        return 0.0
    cor = LineString([a, b]).buffer(t / 2 + max(CORRIDOR_MIN, CORRIDOR_FRAC * t), cap_style="flat")
    x0, y0, x1, y1 = cor.bounds
    x0, y0 = max(0, int(math.floor(x0)) - 1), max(0, int(math.floor(y0)) - 1)
    x1, y1 = min(W, int(math.ceil(x1)) + 1), min(H, int(math.ceil(y1)) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    size = (x1 - x0, y1 - y0)
    win = box(x0, y0, x1, y1)

    def r(g):
        if g is None or g.is_empty:
            return np.zeros((size[1], size[0]), bool)
        g = g.intersection(win)
        return raster_centres(translate(g, -x0, -y0), size) if not g.is_empty else np.zeros((size[1], size[0]), bool)
    u = np.subtract(b, a, dtype=float)
    u /= max(1e-9, float(np.hypot(*u)))
    par, cross = [], []
    for g, d in gt.sheet_walls:
        if g.intersects(win):
            (par if abs(float(d @ u)) >= PARALLEL_COS else cross).append(g)
    neutral = r(gt.sheet_other) | r(pred_open) | r(unary_union(cross) if cross else None)
    P = r(band) & ~neutral
    G = r(unary_union(par) if par else None) & r(cor) & ~neutral
    u = (P | G).sum()
    return float((P & G).sum() / u) if u else 0.0


def _wall_iou_canvas(evg: dict, gtb: np.ndarray, neutral: np.ndarray, W: int, H: int, s: float) -> float:
    """Band IoU of one predicted wall on the 1024 canvas, both bands at least WIDEN_MIN px (module docstring)."""
    size = (CANVAS, CANVAS)
    a = [v * s for v in evg["a"]]
    b = [v * s for v in evg["b"]]
    t = evg["t"] * s
    geom = seg_geom(a, b, max(t, WIDEN_MIN))
    if geom is None:
        return 0.0
    P = raster_centres(geom, size) & ~neutral
    P[round(H * s):, :] = False
    P[:, round(W * s):] = False
    cor = raster_centres(LineString([a, b]).buffer(max(t, WIDEN_MIN) / 2 + max(CORRIDOR_MIN, CORRIDOR_FRAC * t),
                                                   cap_style="flat"), size)
    G = gtb & cor
    k = np.ones((3, 3), np.uint8)
    g8 = G.astype(np.uint8)
    thick = cv2.dilate(cv2.morphologyEx(g8, cv2.MORPH_OPEN, k), k).astype(bool)   # parts at least 3 px wide
    thin_g = G & ~thick
    if thin_g.any():                     # widen only the ground-truth parts under 3 px
        G = (G | cv2.dilate(thin_g.astype(np.uint8), k).astype(bool)) & cor & ~neutral
    u = (P | G).sum()
    return float((P & G).sum() / u) if u else 0.0


# ------------------------------------------------------------------ one report
def score_report(report: dict, gt: GroundTruth, plan: str | None = None) -> tuple[list[dict], list[dict], dict]:
    """(element rows, missed-box rows, per-plan info) of one report against its ground truth."""
    W, H = report["summary"]["sheet_size_px"]
    s = CANVAS / max(W, H)
    size = (CANVAS, CANVAS)
    pred = pred_label(report)
    g = gt.label
    neutral = np.isin(g, (2, 3)) | np.isin(pred, (2, 3))
    gtb = (g == 1) & ~neutral
    name = plan or gt.key or report["plan_id"]
    th = report["summary"]["thresholds"]
    sweep = report["summary"]["sweep"]
    po = [seg_geom(e["evidence"]["geom"]["a"], e["evidence"]["geom"]["b"], e["evidence"]["geom"]["t"])
          for e in report["elements"] if e["class"] in ("door", "window") and "a" in e["evidence"]["geom"]]
    po = [x for x in po if x is not None and not x.is_empty]
    pred_open = unary_union(po) if po else None
    rows = []
    for e in report["elements"]:
        cls, ev = e["class"], e["evidence"]
        geom = _scaled_geom(ev["geom"], cls, s)
        iou, wrong, group = None, None, ""
        if cls == "wall":
            if geom is None:
                iou = 0.0
            elif gt.source == "state" and gt.sheet_walls:
                iou = _wall_iou_sheet(ev["geom"], gt, pred_open, W, H, s)
            else:
                iou = _wall_iou_canvas(ev["geom"], gtb, neutral, W, H, s)
            wrong = iou < WALL_IOU
            if wrong and gt.source == "cubicasa" and iou < UNLABELLED_IOU:
                group = "drawn_unlabelled"
        elif cls in ("door", "window"):
            pool = gt.doors if cls == "door" else gt.windows
            iou = max([_iou(geom, h) for h in pool], default=0.0) if geom is not None else 0.0
            wrong = iou < OPEN_IOU
        elif cls == "room":
            pool = gt.rooms_out if ev.get("outdoor") else gt.rooms_in
            iou = max([_iou(geom, h) for h in pool], default=0.0) if geom is not None else 0.0
            wrong = iou < ROOM_IOU
            if gt.room_ignore is not None and geom is not None and not ev.get("outdoor"):
                px = raster_centres(geom, size)
                n = int(px.sum())
                if n and (px & gt.room_ignore).sum() / n > IGNORE_SHARE:
                    wrong, group = None, "drawn_unlabelled"
        hard = bool(ev.get("hard_fail"))
        main = th[cls]
        row = {"plan": name, "id": e["id"], "class": cls, "kind": e.get("kind", ev.get("outdoor") and "outdoor" or ""),
               "iou": None if iou is None else round(iou, 4), "wrong": wrong, "group": group,
               "verdict": e["verdict"], "score": round(e["score"], 4), "hard_fail": hard,
               "flag": e["verdict"] != "supported",
               "flag_rederived": hard or e["score"] < main,
               "in_doubt_box": bool(ev.get("in_doubt_box"))}
        for tv in sweep[cls]:
            row[f"flag@{tv}"] = hard or e["score"] < tv
        rows.append(row)

    # missed boxes
    uncovered = (g == 1) & ~np.isin(pred, (1, 2, 3))
    bx = report["summary"].get("building_box_px") or [0, 0, W, H]
    inbox = np.zeros_like(uncovered)
    inbox[int(bx[1] * s):int(math.ceil(bx[3] * s)) + 1, int(bx[0] * s):int(math.ceil(bx[2] * s)) + 1] = True
    tm = float(report["summary"].get("median_wall_t_px") or 10.0) * s
    k = max(2, int(round(0.5 * tm)))
    wall_sized = cv2.morphologyEx((uncovered & inbox).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(wall_sized, connectivity=8)
    true_ids = [i for i in range(1, n_cc) if max(st[i, 2], st[i, 3]) >= 2 * tm and st[i, 4] >= max(MISS_MIN_PX, 2 * tm * tm)]
    found = set()
    miss = []
    for m in report["missed"]:
        x0, y0, x1, y1 = [int(round(v * s)) for v in m["box"]]
        n = int(uncovered[y0:y1 + 1, x0:x1 + 1].sum())
        hit = n >= max(MISS_MIN_PX, MISS_SHARE * m["ink_px"] * s * s)
        if hit:
            ids = set(np.unique(cc[y0:y1 + 1, x0:x1 + 1]).tolist()) & set(true_ids)
            found |= ids
        miss.append({"plan": name, "id": m.get("id"), "box": m["box"], "gt_uncovered_px": n, "hit": bool(hit),
                     "in_doubt_box": bool(m.get("in_doubt_box"))})
    scored = [r for r in rows if r["wrong"] is not None]
    info = {"plan": name, "review_list_length": len(report["review_list"]),
            "flags": sum(r["flag"] for r in rows), "boxes": len(report["missed"]),
            "wrong": sum(r["wrong"] for r in scored), "wrong_on_list": sum(r["wrong"] and r["flag"] for r in scored),
            "elements": len(rows), "true_misses": len(true_ids), "true_misses_found": len(found),
            "box_hits": sum(m["hit"] for m in miss),
            "rooms_ignored": sum(r["class"] == "room" and r["group"] == "drawn_unlabelled" for r in rows)}
    info["share_wrong_found"] = info["wrong_on_list"] / info["wrong"] if info["wrong"] else float("nan")
    return rows, miss, info


# ------------------------------------------------------------------ aggregation
def rates(rows: list[dict], flag_key: str = "flag") -> dict:
    n = len(rows)
    wrong = sum(bool(r["wrong"]) for r in rows)
    fl = [r for r in rows if r[flag_key]]
    tp = sum(bool(r["wrong"]) for r in fl)
    fp = len(fl) - tp
    ok = n - wrong
    nan = float("nan")
    return {"n": n, "wrong": wrong, "flagged": len(fl), "tp": tp, "fp": fp,
            "precision": tp / len(fl) if fl else nan, "recall": tp / wrong if wrong else nan,
            "false_flag_rate": fp / ok if ok else nan, "flagged_share": len(fl) / n if n else nan}


def score_verification(reports, gt_states_or_labels, thresholds=None, plans: list[str] | None = None) -> dict:
    """Score a list of reports (dicts or report.json paths) against their ground truths (GroundTruth,
    CubiCasa folders, ground-truth State objects or state files), one per report.

    thresholds: None (each report's own main threshold and its two sweep values), or {class: (frozen, lo,
    hi)}; the frozen value must equal the report's main threshold, since the frozen flags are the report's
    verdicts. Returns {'classes': {cls: {'thresholds': [frozen, lo, hi], 'frozen': rates, 'lo': rates,
    'hi': rates}}, 'openings', 'walls_groups', 'missed', 'review', 'per_plan', 'rows', 'missed_rows',
    'rederive_mismatches'}.
    """
    reps = [r if isinstance(r, dict) else json.loads(Path(r).read_text()) for r in reports]
    gts = [load_gt(g) for g in gt_states_or_labels]
    if len(reps) != len(gts):
        raise ValueError("one ground truth per report")
    rows, misses, per_plan = [], [], []
    for i, (rep, gt) in enumerate(zip(reps, gts)):
        if thresholds:
            for c, tv in thresholds.items():
                if abs(float(tv[0]) - float(rep["summary"]["thresholds"][c])) > 1e-9:
                    raise ValueError(f"frozen threshold for {c} differs from the report's ({rep['summary']['thresholds'][c]})")
                rep = json.loads(json.dumps(rep))
                rep["summary"]["sweep"][c] = [float(tv[1]), float(tv[2])]
        r, m, info = score_report(rep, gt, plans[i] if plans else None)
        rows += r
        misses += m
        per_plan.append(info)
    out = {"classes": {}, "rows": rows, "missed_rows": misses, "per_plan": per_plan}
    for c in SCORED:
        rr = [r for r in rows if r["class"] == c and r["wrong"] is not None]
        if not rr:
            continue
        rep0 = reps[0]
        frozen = rep0["summary"]["thresholds"][c]
        lo, hi = rep0["summary"]["sweep"][c] if not thresholds else thresholds[c][1:]
        out["classes"][c] = {"thresholds": [frozen, lo, hi], "frozen": rates(rr),
                             "lo": rates(rr, f"flag@{lo}") if f"flag@{lo}" in rr[0] else None,
                             "hi": rates(rr, f"flag@{hi}") if f"flag@{hi}" in rr[0] else None}
    op = [r for r in rows if r["class"] in ("door", "window")]
    out["openings"] = rates(op) if op else None
    ww = [r for r in rows if r["class"] == "wall"]
    wrong_w = [r for r in ww if r["wrong"]]
    out["walls_groups"] = {
        "drawn_unlabelled": {"wrong": sum(r["group"] == "drawn_unlabelled" for r in wrong_w),
                             "flagged": sum(r["group"] == "drawn_unlabelled" and r["flag"] for r in wrong_w)},
        "misplaced_or_width": {"wrong": sum(r["group"] != "drawn_unlabelled" for r in wrong_w),
                               "flagged": sum(r["group"] != "drawn_unlabelled" and r["flag"] for r in wrong_w)},
        "without_unlabelled": rates([r for r in ww if r["group"] != "drawn_unlabelled"]),
    }
    ru = [r for r in rows if r["class"] == "room" and r["group"] == "drawn_unlabelled"]
    out["rooms_groups"] = {"drawn_unlabelled": {"n": len(ru), "flagged": sum(r["flag"] for r in ru),
                                                "sheets": len({r["plan"] for r in ru})}}
    for g in ("drawn_unlabelled", "misplaced_or_width"):
        d = out["walls_groups"][g]
        d["recall"] = d["flagged"] / d["wrong"] if d["wrong"] else float("nan")
    tm = sum(p["true_misses"] for p in per_plan)
    tf = sum(p["true_misses_found"] for p in per_plan)
    hits = sum(m["hit"] for m in misses)
    out["missed"] = {"boxes": len(misses), "hits": hits, "hit_share": hits / len(misses) if misses else float("nan"),
                     "true_misses": tm, "found": tf, "found_share": tf / tm if tm else float("nan")}
    rl = [p["review_list_length"] for p in per_plan]
    wr = [p["wrong"] for p in per_plan]
    out["review"] = {"sheets": len(per_plan), "review_list_total": sum(rl), "wrong_total": sum(wr),
                     "wrong_on_list": sum(p["wrong_on_list"] for p in per_plan),
                     "elements_total": sum(p["elements"] for p in per_plan),
                     "review_per_sheet_median": float(np.median(rl)) if rl else float("nan"),
                     "wrong_per_sheet_median": float(np.median(wr)) if wr else float("nan")}
    out["review"]["share_wrong_found"] = (out["review"]["wrong_on_list"] / out["review"]["wrong_total"]
                                          if out["review"]["wrong_total"] else float("nan"))
    out["rederive_mismatches"] = sum(r["flag"] != r["flag_rederived"] for r in rows)
    return out


def _f(v, d=2) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def summary_markdown(res: dict, title: str = "Verification against ground truth") -> str:
    L = [f"# {title}", "",
         "| class | threshold | elements | wrong | flagged | precision | recall | false-flag rate |",
         "|---|---|---|---|---|---|---|---|"]
    for c, d in res["classes"].items():
        for k, tv in zip(("frozen", "lo", "hi"), d["thresholds"]):
            q = d[k]
            if q is None:
                continue
            L.append(f"| {c} | {tv}{' (frozen)' if k == 'frozen' else ''} | {q['n']} | {q['wrong']} | {q['flagged']} | "
                     f"{_f(q['precision'])} | {_f(q['recall'])} | {_f(q['false_flag_rate'])} |")
    if res.get("openings"):
        q = res["openings"]
        L.append(f"| doors + windows | frozen | {q['n']} | {q['wrong']} | {q['flagged']} | {_f(q['precision'])} | "
                 f"{_f(q['recall'])} | {_f(q['false_flag_rate'])} |")
    g = res["walls_groups"]
    L += ["", "| wrong walls | count | flagged | recall |", "|---|---|---|---|"]
    for k, lab in (("drawn_unlabelled", "drawn but unlabelled (IoU < 0.1)"), ("misplaced_or_width", "misplaced or wrong width")):
        L.append(f"| {lab} | {g[k]['wrong']} | {g[k]['flagged']} | {_f(g[k]['recall'])} |")
    q = g["without_unlabelled"]
    L.append(f"\nWalls without the drawn-but-unlabelled group: {q['n']} elements, {q['wrong']} wrong, precision "
             f"{_f(q['precision'])}, recall {_f(q['recall'])}, false-flag rate {_f(q['false_flag_rate'])}.")
    ru = (res.get("rooms_groups") or {}).get("drawn_unlabelled") or {}
    if ru.get("n"):
        L.append(f"\nRooms drawn but unlabelled (more than half inside the room ignore region; outside the "
                 f"room rates): {ru['n']} on {ru['sheets']} sheets, {ru['flagged']} flagged.")
    m = res["missed"]
    L.append(f"\nMissed boxes: {m['boxes']}, hits {m['hits']} ({_f(m['hit_share'])}); true misses {m['true_misses']}, "
             f"found {m['found']} ({_f(m['found_share'])}).")
    r = res["review"]
    L.append(f"\nReview list: {r['review_list_total']} entries over {r['sheets']} sheets (median {_f(r['review_per_sheet_median'], 1)} "
             f"per sheet) for {r['wrong_total']} wrong elements among {r['elements_total']} (median "
             f"{_f(r['wrong_per_sheet_median'], 1)} per sheet); {r['wrong_on_list']} wrong elements are on the list "
             f"({_f(r['share_wrong_found'])}). Flags re-derived from scores that differ from the verdicts: "
             f"{res['rederive_mismatches']}.")
    return "\n".join(L) + "\n"


def write_outputs(res: dict, out_prefix: str | Path, title: str = "Verification against ground truth") -> None:
    """<prefix>.json (all but the rows), <prefix>_elements.csv, <prefix>_missed.csv, <prefix>.md."""
    out = Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in res.items() if k not in ("rows", "missed_rows")}
    Path(f"{out}.json").write_text(json.dumps(slim, indent=1, default=float))
    for name, rows in (("elements", res["rows"]), ("missed", res["missed_rows"])):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(f"{out}_{name}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    Path(f"{out}.md").write_text(summary_markdown(res, title))
