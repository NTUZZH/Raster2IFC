"""Instance scores on the canvas: rooms (precision, recall, F1 at mask IoU >= 0.5, Hungarian matching),
room-name accuracy on matched rooms, and door and window segment F1 at overlap >= 0.5.

Frame: canvas pixels (canvas-1024-v1). Room matching is ported from stage0_src/score_cubicasa.py with
identical numbers; the name and opening scores are new and defined below.

Inputs
- ground-truth rooms: {"rooms": [{"polygon": [[x, y], ...], "name": str, "counts_as_room": bool}]};
  only rooms with counts_as_room (default true) are instances;
- predicted rooms: {"rooms": [{"polygon", "name", "outdoor"}]} or a bare list; outdoor rooms are not
  instances (CubiCasa5K's Outdoor class is background);
- ground-truth openings: {"openings": [{"type": "door" | "window", "polygon": [[x, y], ...]}]};
- predicted openings: the "openings" list of pred_rooms.json, [{"type", "a": [x, y], "b": [x, y]}].

Room-name normalisation (`normalise_name`): Unicode NFKC, case-folded; an area or number with an optional
unit (12, 12.5, 12,5 m2, 12 m²) removed; the characters . , : ; ( ) / - + replaced by spaces; whitespace
collapsed. A matched room's name counts as correct when the normalised predicted name equals the
normalised ground-truth name, after the optional `name_map` (a dict from normalised predicted names to
normalised ground-truth names, for data whose ground truth stores a class instead of the printed text,
such as CubiCasa5K). Name accuracy = correct / matched rooms whose ground truth has a name.

Opening segments: a ground-truth opening polygon becomes the long axis of its minimum rotated rectangle
(between the midpoints of the two short sides), with width = the short side. A predicted segment a-b is
compared with that axis when its direction lies within 30 degrees of the axis and both end points lie
within max(width, 4 canvas px) of the axis line; the overlap is the 1-D IoU of the two intervals projected
on the axis. Doors are matched to doors and windows to windows, one to one by the Hungarian method on the
overlap, and a pair counts when the overlap is at least 0.5.

Room ignore regions (l5.eval.ignore): with a mask, a predicted room with more than half of its canvas
pixels inside it is set aside before the Hungarian match; it counts neither as a match nor as a false positive
(row key rooms_ignored).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import MultiPoint

from .ignore import IGNORE_SHARE

CANVAS = 1024
IOU_MATCH = 0.5
SEG_OVERLAP = 0.5
SEG_ANGLE_DEG = 30.0
SEG_LATERAL_MIN_PX = 4.0


# ------------------------------------------------------------------ rooms
def fill_polygon(mask: np.ndarray, pts: np.ndarray, value: int = 1) -> int:
    """Set mask pixels whose centres lie inside polygon pts (canvas px, even-odd rule); return the count."""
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


def _load(src) -> dict | list:
    if src is None:
        return {}
    if isinstance(src, (dict, list)):
        return src
    p = Path(src)
    return json.loads(p.read_text()) if p.exists() else {}


def read_rooms(src, gt: bool = False) -> list[dict]:
    """Room instances [{'polygon': array N x 2, 'name'}] from a rooms file, dict or list (see module doc)."""
    d = _load(src)
    rooms = d.get("rooms", []) if isinstance(d, dict) else d
    out = []
    for r in rooms:
        if gt and not r.get("counts_as_room", True):
            continue
        if not gt and r.get("outdoor", False):
            continue
        pts = np.asarray(r.get("polygon", []), dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            out.append({"polygon": pts, "name": r.get("name")})
    return out


def inside_share(pts: np.ndarray, mask: np.ndarray) -> float:
    """Share of a polygon's canvas pixels (pixel-centre rule) that lie inside a boolean canvas mask."""
    m = np.zeros((CANVAS, CANVAS), np.uint8)
    n = fill_polygon(m, np.asarray(pts, float), 1)
    return float((m.astype(bool) & mask).sum()) / n if n else 0.0


def _masks(polys: list[np.ndarray]) -> np.ndarray:
    out = []
    for p in polys:
        m = np.zeros((CANVAS, CANVAS), np.uint8)
        fill_polygon(m, p, 1)
        out.append(m.astype(bool).ravel())
    return np.stack(out).astype(np.float32)


def match_rooms(gt_polys: list[np.ndarray], pr_polys: list[np.ndarray]) -> tuple[int, int, int, list[float], list]:
    """(true positives, n_gt, n_pred, matched IoUs, matched index pairs) with Hungarian matching on the
    canvas mask IoU and a match at IoU >= 0.5."""
    ng, npr = len(gt_polys), len(pr_polys)
    if ng == 0 or npr == 0:
        return 0, ng, npr, [], []
    G, P = _masks(gt_polys), _masks(pr_polys)
    ga, pa = G.sum(1).astype(float), P.sum(1).astype(float)
    inter = G @ P.T
    union = ga[:, None] + pa[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    r, c = linear_sum_assignment(-iou)
    pairs = [(int(i), int(j)) for i, j in zip(r, c) if iou[i, j] >= IOU_MATCH]
    return len(pairs), ng, npr, [float(iou[i, j]) for i, j in pairs], pairs


_NUM = re.compile(r"\d+(?:[.,]\d+)?\s*(?:m2|m²|sq\.?\s*ft|ft2)?")
_PUNCT = re.compile(r"[.,:;()/+\-]")


def normalise_name(s: str | None) -> str | None:
    """Room-name normalisation rule of the module docstring; None or an empty result gives None."""
    if s is None:
        return None
    t = unicodedata.normalize("NFKC", str(s)).casefold()
    t = _NUM.sub(" ", t)
    t = _PUNCT.sub(" ", t)
    t = " ".join(t.split())
    return t or None


def names_correct(gt_rooms: list[dict], pr_rooms: list[dict], pairs: list, name_map: dict | None = None
                  ) -> tuple[int, int]:
    """(correct, compared) over matched pairs whose ground-truth room has a name."""
    ok = n = 0
    for i, j in pairs:
        g = normalise_name(gt_rooms[i]["name"])
        if g is None:
            continue
        p = normalise_name(pr_rooms[j]["name"])
        if name_map is not None and p is not None:
            p = normalise_name(name_map.get(p, p))
        n += 1
        ok += int(p == g)
    return ok, n


# ------------------------------------------------------------------ openings
def gt_axis(polygon) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(p0, p1, width): the long axis of the polygon's minimum rotated rectangle and its short side."""
    rect = MultiPoint([tuple(map(float, p)) for p in polygon]).minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = np.asarray(rect.exterior.coords[:4], float)
    e0, e1 = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    if e0 >= e1:      # sides 0-1 and 2-3 are long; short sides are 1-2 and 3-0
        p0, p1, w = (c[1] + c[2]) / 2, (c[3] + c[0]) / 2, e1
    else:
        p0, p1, w = (c[0] + c[1]) / 2, (c[2] + c[3]) / 2, e0
    return (p0, p1, float(w)) if np.linalg.norm(p1 - p0) > 0 else None


def segment_overlap(g0: np.ndarray, g1: np.ndarray, width: float, a, b) -> float:
    """1-D IoU of segment a-b with the axis g0-g1 (0 when outside the angle or lateral tolerance)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(g1 - g0)
    d = b - a
    if L <= 0 or np.linalg.norm(d) <= 0:
        return 0.0
    u = (g1 - g0) / L
    n = np.array([-u[1], u[0]])
    cosang = abs(float(d @ u)) / np.linalg.norm(d)
    if cosang < np.cos(np.radians(SEG_ANGLE_DEG)):
        return 0.0
    tol = max(width, SEG_LATERAL_MIN_PX)
    if abs(float((a - g0) @ n)) > tol or abs(float((b - g0) @ n)) > tol:
        return 0.0
    ta, tb = sorted((float((a - g0) @ u), float((b - g0) @ u)))
    inter = max(0.0, min(tb, L) - max(ta, 0.0))
    union = max(tb, L) - min(ta, 0.0)
    return inter / union if union > 0 else 0.0


def read_gt_openings(src) -> list[dict]:
    d = _load(src)
    out = []
    for o in (d.get("openings", []) if isinstance(d, dict) else d):
        ax = gt_axis(o.get("polygon") or [])
        if ax is not None:
            out.append({"type": o.get("type"), "p0": ax[0], "p1": ax[1], "width": ax[2]})
    return out


def read_pred_openings(src) -> list[dict]:
    d = _load(src)
    ops = d.get("openings", []) if isinstance(d, dict) else []
    return [{"type": o.get("type"), "a": o["a"], "b": o["b"]} for o in ops if "a" in o and "b" in o]


def match_segments(gt: list[dict], pr: list[dict]) -> tuple[int, int, int]:
    """(true positives, n_gt, n_pred) for one opening type."""
    ng, npr = len(gt), len(pr)
    if ng == 0 or npr == 0:
        return 0, ng, npr
    ov = np.array([[segment_overlap(g["p0"], g["p1"], g["width"], p["a"], p["b"]) for p in pr] for g in gt])
    r, c = linear_sum_assignment(-ov)
    return int(sum(ov[i, j] >= SEG_OVERLAP for i, j in zip(r, c))), ng, npr


# ------------------------------------------------------------------ accumulation
def prf(tp: int, ng: int, npr: int) -> dict:
    p = tp / npr if npr else 0.0
    r = tp / ng if ng else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "gt": ng, "pred": npr, "tp": tp}


class Instances:
    """Accumulator over plans: add(plan_id, gt_rooms, pred_rooms, gt_openings=None), then result()."""

    def __init__(self, name_map: dict | None = None):
        self.name_map = name_map
        self.rows: list[dict] = []
        self.tot = {k: [0, 0, 0] for k in ("room", "door", "window")}
        self.names = [0, 0]

    def add(self, plan_id: str, gt_rooms, pred_rooms, gt_openings=None, room_ignore: np.ndarray | None = None,
            rooms_unscorable: bool = False) -> dict:
        """rooms_unscorable: the label lists no space, so the plan is left out of the pooled room F1 and
        name accuracy (its counts are still returned); doors and windows count as usual."""
        g, p = read_rooms(gt_rooms, gt=True), read_rooms(pred_rooms)
        n_ign = 0
        if room_ignore is not None and p:
            keep = [inside_share(x["polygon"], room_ignore) <= IGNORE_SHARE for x in p]
            n_ign = len(p) - sum(keep)
            p = [x for x, k in zip(p, keep) if k]
        tp, ng, npr, _, pairs = match_rooms([x["polygon"] for x in g], [x["polygon"] for x in p])
        ok, nn = names_correct(g, p, pairs, self.name_map)
        row = {"plan": plan_id, "rooms_gt": ng, "rooms_pred": npr, "rooms_tp": tp, "names_correct": ok,
               "names_compared": nn, "rooms_ignored": n_ign}
        if not rooms_unscorable:
            self._acc("room", tp, ng, npr)
            self.names[0] += ok
            self.names[1] += nn
        if gt_openings is not None:
            go, po = read_gt_openings(gt_openings), read_pred_openings(pred_rooms)
            for t in ("door", "window"):
                c = match_segments([x for x in go if x["type"] == t], [x for x in po if x["type"] == t])
                self._acc(t, *c)
                row.update({f"{t}s_gt": c[1], f"{t}s_pred": c[2], f"{t}s_tp": c[0]})
        self.rows.append(row)
        return row

    def _acc(self, k: str, tp: int, ng: int, npr: int) -> None:
        self.tot[k][0] += tp
        self.tot[k][1] += ng
        self.tot[k][2] += npr

    def result(self) -> dict:
        out = {k: prf(*v) for k, v in self.tot.items()}
        out["room_name_accuracy"] = self.names[0] / self.names[1] if self.names[1] else float("nan")
        out["room_names_compared"] = self.names[1]
        return out
