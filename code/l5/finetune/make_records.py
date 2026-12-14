"""Structured-geometry records of CubiCasa5K training plans, in the exact reply format of the trace and detect
calls as the local arm sends them (1,000 px long side, pasted on a 1,000 x 1,000 white canvas).

Per plan (model.svg + F1_scaled.png, the sheet frame = pixels of F1_scaled.png = SVG coordinates):
- walls: each Wall / Railing polygon (all are quadrilaterals) becomes one centreline from the midpoint of one end
  edge to the midpoint of the other, the end edges being the two shorter opposite edges; thickness = mean distance
  between the two long faces; kind "wall" or "railing". A wall is then cut at every door and window that lies on
  it (parallel within 15 degrees, midpoint within half the wall thickness plus 2 px of the centreline), as the
  trace prompt asks ("a wall band interrupted by a door or window opening is two segments"); pieces shorter than
  max(2 px, a quarter of the thickness) are dropped.
- doors and windows: the jamb-to-jamb segment along the centreline of the opening rectangle.
- rooms: every Space polygon with its printed label (NameLabel text; "UNDEFINED" or empty -> null) and
  "outdoor": true for the Outdoor class; collinear and repeated points removed after rounding.
- columns: none (CubiCasa5K has no column class).
The detect reply: building_box = the bounds of every element in the detect image (sheet resized to 1,000 px,
enlargement allowed), the labelled spaces with their label anchors, and px_per_m from the median door length
divided by 0.85 (the detect prompt's door rule; basis "doors"; "none" without doors). No printed scale exists in
CubiCasa5K, so this is the only scale the record can carry.
The trace input is built by the pipeline's own functions (seeds_from_reply, trace_inputs) from that detect reply,
so the crop window, the scale sentence and the room-label sentence are the ones the pipeline would send; the box
is widened by a deterministic per-plan factor in [0, box_jitter] per side (seeded by the plan id) so the training
crops are not all tight.

Round trip (--roundtrip N): the record text is parsed by the pipeline parser, converted to a sheet-frame Plan
(plan_from_reply) and rasterised by l5.raster.render_canvas; per-class IoU against the official label map
(cubicasa_svg.official_label), accumulated over the first N plans.

  python -I make_records.py --data <data/cubicasa5k_train_1000> --ids <sample_ids.txt>
      --out <data/finetune/records.jsonl> [--roundtrip 50 --roundtrip-out <data/finetune/roundtrip.json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from cubicasa_svg import UNLABELLED, official_label, parse_svg  # noqa: E402
from l5.io import load_sheet  # noqa: E402
from l5.raster import render_canvas  # noqa: E402
from l5.trace.detect import detect_image, seeds_from_reply  # noqa: E402
from l5.trace.parse import parse_json  # noqa: E402
from l5.trace.prompts import fmt, load_params  # noqa: E402
from l5.trace.tracing import plan_from_reply, trace_inputs  # noqa: E402

LONG_SIDE = 1000                 # the local arm's max_long_side and square canvas
DOOR_M = 0.85                    # detect prompt: interior door clear opening about 0.85 m
PARALLEL_COS = math.cos(math.radians(15))
CLASSES = {1: "boundary", 2: "door", 3: "window", 4: "room"}


class LocalArmLimits:
    """Stands in for the adapter where the pipeline only reads its image limit (max_long_side)."""
    max_long_side = LONG_SIDE

    def __init__(self, long_side: int = LONG_SIDE):
        self.max_long_side = int(long_side)


# ------------------------------------------------------------------ geometry (sheet frame)
def _quad_axis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(a, b, thickness) of a quadrilateral band: ends = the pair of opposite edges with the smaller summed
    length; axis from the midpoint of one end edge to the other; thickness = mean distance of the long-face
    end points to the opposite face line."""
    p = [pts[i] for i in range(4)]
    e = [(p[i], p[(i + 1) % 4]) for i in range(4)]
    L = [float(np.hypot(*(q - r))) for r, q in e]
    ends = (0, 2) if L[0] + L[2] <= L[1] + L[3] else (1, 3)
    faces = (1, 3) if ends == (0, 2) else (0, 2)
    a = (e[ends[0]][0] + e[ends[0]][1]) / 2
    b = (e[ends[1]][0] + e[ends[1]][1]) / 2

    def dist(pt, f):
        r, q = e[f]
        d = q - r
        n = float(np.hypot(*d))
        return abs(float(d[0] * (pt - r)[1] - d[1] * (pt - r)[0])) / n if n > 0 else 0.0
    f0, f1 = faces
    t = (dist(e[f0][0], f1) + dist(e[f0][1], f1) + dist(e[f1][0], f0) + dist(e[f1][1], f0)) / 4
    return a, b, t


def band_axis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Axis and thickness of a wall or opening polygon (sheet px); minimum rotated rectangle when not 4 points."""
    pts = np.asarray(pts, float)
    if len(pts) == 4:
        a, b, t = _quad_axis(pts)
    else:
        from shapely.geometry import MultiPoint
        r = MultiPoint([tuple(q) for q in pts]).minimum_rotated_rectangle
        if r.geom_type != "Polygon":
            return None
        a, b, t = _quad_axis(np.asarray(r.exterior.coords)[:4])
    if not t > 0 or float(np.hypot(*(b - a))) <= 0:
        return None
    return a, b, t


def cut_at_openings(a: np.ndarray, b: np.ndarray, t: float, openings: list[tuple]) -> list[tuple]:
    """Pieces [(a, b)] of the axis a-b left after removing the intervals of the openings lying on it."""
    d = b - a
    L = float(np.hypot(*d))
    u = d / L
    n = np.array([-u[1], u[0]])
    cuts = []
    for oa, ob in openings:
        od = ob - oa
        ol = float(np.hypot(*od))
        if ol <= 0 or abs(float(np.dot(od / ol, u))) < PARALLEL_COS:
            continue
        mid = (oa + ob) / 2
        if abs(float(np.dot(mid - a, n))) > t / 2 + 2.0:
            continue
        s0, s1 = sorted((float(np.dot(oa - a, u)), float(np.dot(ob - a, u))))
        if s1 <= 0 or s0 >= L:
            continue
        cuts.append((max(0.0, s0), min(L, s1)))
    if not cuts:
        return [(a, b)]
    keep, pos = [], 0.0
    for s0, s1 in sorted(cuts):
        if s0 > pos:
            keep.append((pos, s0))
        pos = max(pos, s1)
    if pos < L:
        keep.append((pos, L))
    lmin = max(2.0, t / 4)
    return [(a + s0 * u, a + s1 * u) for s0, s1 in keep if s1 - s0 >= lmin]


def _ordered(a, b) -> tuple[list[int], list[int]]:
    """End points in reading order: left end first for a mostly horizontal segment, top end otherwise."""
    if abs(b[0] - a[0]) >= abs(b[1] - a[1]):
        return (a, b) if a[0] <= b[0] else (b, a)
    return (a, b) if a[1] <= b[1] else (b, a)


def _clean_ring(pts: list[list[int]]) -> list[list[int]]:
    """Integer ring with repeated and collinear points removed (closing repeat dropped)."""
    out = []
    for p in pts:
        if not out or p != out[-1]:
            out.append(p)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            p0, p1, p2 = out[i - 1], out[i], out[(i + 1) % len(out)]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) == 0:
                out.pop(i)
                changed = True
                break
    return out


def label_text(raw: str | None) -> str | None:
    """Printed room label: the NameLabel text, None when absent or the default UNDEFINED."""
    if raw is None:
        return None
    t = " ".join(raw.split())
    return None if t.upper() in UNLABELLED else t


# ------------------------------------------------------------------ the two replies
def element_bounds(parsed: dict) -> list[float]:
    pts = np.vstack([x["points"] for k in ("walls", "openings", "spaces") for x in parsed[k]])
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def jitter_box(box: list[float], size: list[int], key: str, frac: float) -> list[float]:
    """The box widened on each side by a deterministic fraction in [0, frac] of its size, clipped to the sheet."""
    h = hashlib.sha1(key.encode()).digest()
    f = [frac * h[i] / 255 for i in range(4)]
    w, ht = box[2] - box[0], box[3] - box[1]
    return [max(0.0, box[0] - f[0] * w), max(0.0, box[1] - f[1] * ht),
            min(float(size[0]), box[2] + f[2] * w), min(float(size[1]), box[3] + f[3] * ht)]


def detect_reply(parsed: dict, box_sheet: list[float], ds: float) -> dict:
    """The detect reply in the detect-image frame (integers; px_per_m to one decimal)."""
    rooms = []
    for sp in parsed["spaces"]:
        name = label_text(sp["label"])
        if name is None or sp["label_anchor"] is None:
            continue
        rooms.append({"name": name, "anchor": [round(sp["label_anchor"][0] * ds), round(sp["label_anchor"][1] * ds)]})
    rooms.sort(key=lambda r: (r["anchor"][1], r["anchor"][0]))
    doors = [band_axis(o["points"]) for o in parsed["openings"] if o["type"] == "door"]
    lens = [float(np.hypot(*(d[1] - d[0]))) for d in doors if d is not None]
    if lens:
        ppm = round(float(np.median(lens)) * ds / DOOR_M, 1)
        scale = {"px_per_m": ppm, "scale_basis": "doors",
                 "scale_note": f"Median clear width of {len(lens)} door openings measured between the jambs, "
                               f"divided by 0.85 m."}
    else:
        scale = {"px_per_m": None, "scale_basis": "none", "scale_note": "No door, scale bar or dimension string."}
    return {"building_box": [round(v * ds) for v in box_sheet], "rooms": rooms, **scale}


def trace_reply(parsed: dict, frame, split: bool = True) -> tuple[dict, dict]:
    """The trace reply in the sent frame of `frame` (integers), and counts."""
    ops = []
    for o in parsed["openings"]:
        ax = band_axis(o["points"])
        if ax is not None:
            ops.append((o["type"], ax[0], ax[1]))
    walls, n_cut = [], 0
    for w in parsed["walls"]:
        ax = band_axis(w["points"])
        if ax is None:
            continue
        a, b, t = ax
        pieces = cut_at_openings(a, b, t, [(oa, ob) for _, oa, ob in ops]) if split else [(a, b)]
        n_cut += len(pieces) != 1 or not np.allclose(pieces[0][0], a) or not np.allclose(pieces[0][1], b)
        ts = max(1, round(t * frame.scale))
        for pa, pb in pieces:
            sa = [round(v) for v in frame.to_sent(pa)]
            sb = [round(v) for v in frame.to_sent(pb)]
            if sa == sb:
                continue
            sa, sb = _ordered(sa, sb)
            walls.append({"a": sa, "b": sb, "thickness_px": ts, "kind": "railing" if w["type"] == "railing" else "wall"})
    seg = {"door": [], "window": []}
    for kind, oa, ob in ops:
        sa = [round(v) for v in frame.to_sent(oa)]
        sb = [round(v) for v in frame.to_sent(ob)]
        if sa != sb:
            sa, sb = _ordered(sa, sb)
            seg[kind].append({"a": sa, "b": sb})
    rooms = []
    for sp in parsed["spaces"]:
        ring = _clean_ring([[round(v) for v in frame.to_sent(p)] for p in sp["points"]])
        if len(ring) < 3:
            continue
        rooms.append({"name": label_text(sp["label"]), "outdoor": sp["class_index"] == 1, "polygon": ring})

    def key_seg(x):
        return (x["a"][1], x["a"][0], x["b"][1], x["b"][0])
    walls.sort(key=key_seg)
    rooms.sort(key=lambda r: (min(p[1] for p in r["polygon"]), min(p[0] for p in r["polygon"])))
    out = {"walls": [{"id": i + 1, **w} for i, w in enumerate(walls)], "columns": [],
           "rooms": [{"id": i + 1, **r} for i, r in enumerate(rooms)],
           "doors": [{"id": i + 1, **d} for i, d in enumerate(sorted(seg["door"], key=key_seg))],
           "windows": [{"id": i + 1, **d} for i, d in enumerate(sorted(seg["window"], key=key_seg))]}
    return out, {"walls": len(walls), "walls_cut": int(n_cut), "rooms": len(rooms), "doors": len(seg["door"]),
                 "windows": len(seg["window"])}


def dumps(obj: dict) -> str:
    """Compact JSON, the form the trace prompt asks for ("one compact JSON object")."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def make_record(data_root: Path, pid: str, params: dict, box_jitter: float = 0.03, split: bool = True,
                long_side: int = LONG_SIDE) -> dict:
    """One plan -> {plan_id, sheet, size, detect: {image, prompt, reply}, trace: {image, prompt, reply}, counts}.
    long_side: the local arm's max_long_side and square canvas (1,000 in the paper; 2,048 for the larger input)."""
    rel = pid.strip().strip("/")
    folder = data_root / rel
    parsed = parse_svg(str(folder / "model.svg"))
    if not parsed["walls"]:
        raise ValueError("no Wall/Railing polygons")
    sheet = load_sheet(folder / "F1_scaled.png")
    small, ds = detect_image(sheet, params["detect"], long_side)
    box = element_bounds(parsed)
    det = detect_reply(parsed, box, ds)
    det_prompt = fmt("detect", W=small.size[0], H=small.size[1])
    seed = seeds_from_reply(det, ds)[0]
    seed.box_sheet = jitter_box(seed.box_sheet, sheet.size, rel, box_jitter)
    crop, frame, tr_prompt = trace_inputs(sheet, seed, params["trace"], LocalArmLimits(long_side))
    tr, counts = trace_reply(parsed, frame, split)
    return {"plan_id": pid, "key": rel.replace("/", "_"), "sheet": str(folder / "F1_scaled.png"), "size": sheet.size,
            "detect": {"image": {"crop": None, "resize": list(small.size), "pad": long_side},
                       "prompt": det_prompt, "reply": dumps(det)},
            "trace": {"image": {"crop": [frame.x0, frame.y0, frame.x1, frame.y1], "resize": list(crop.size),
                                "pad": long_side},
                      "prompt": tr_prompt, "reply": dumps(tr),
                      "seed_box": seed.box_sheet, "frame_scale": frame.scale},
            "counts": counts, "notes": parsed["notes"][:5]}


# ------------------------------------------------------------------ round trip
def roundtrip_label(rec: dict, params: dict) -> np.ndarray:
    """The canvas label map of a record's trace reply, through the pipeline parser, Plan and rasteriser."""
    from l5.trace.detect import PlanSeed
    from l5.trace.frames import SentFrame
    x0, y0, x1, y1 = rec["trace"]["image"]["crop"]
    fr = SentFrame(x0, y0, x1, y1, rec["trace"]["frame_scale"], rec["trace"]["image"]["resize"])
    seed = PlanSeed("p0", rec["trace"]["seed_box"])
    plan = plan_from_reply(parse_json(rec["trace"]["reply"]), seed, fr, "axis", 4)
    return render_canvas([plan], rec["size"])[0]


def iou_accumulate(pred: np.ndarray, gt: np.ndarray, acc: dict) -> dict:
    per = {}
    for k, name in CLASSES.items():
        i, u = int(((pred == k) & (gt == k)).sum()), int(((pred == k) | (gt == k)).sum())
        acc.setdefault(name, [0, 0])
        acc[name][0] += i
        acc[name][1] += u
        per[name] = i / u if u else None
    return per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box-jitter", type=float, default=0.03)
    ap.add_argument("--no-split", action="store_true", help="keep walls continuous through openings")
    ap.add_argument("--roundtrip", type=int, default=0, help="round-trip IoU on the first N plans of --ids")
    ap.add_argument("--roundtrip-out", default=None)
    ap.add_argument("--roundtrip-only", action="store_true")
    ap.add_argument("--long-side", type=int, default=LONG_SIDE,
                    help="the local arm's image long side and square canvas (default 1000, as in the paper)")
    a = ap.parse_args()
    params = load_params()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    data = Path(a.data)
    t0 = time.time()
    if a.roundtrip:
        acc, rows = {}, []
        for pid in ids[:a.roundtrip]:
            rec = make_record(data, pid, params, a.box_jitter, not a.no_split, a.long_side)
            gt = official_label(parse_svg(str(data / pid.strip("/") / "model.svg")), rec["size"])
            per = iou_accumulate(roundtrip_label(rec, params), gt, acc)
            rows.append({"plan_id": pid, **{k: (round(v, 4) if v is not None else None) for k, v in per.items()}})
        ds_iou = {k: round(i / u, 4) for k, (i, u) in acc.items()}
        ds_iou["mIoU"] = round(float(np.mean(list(ds_iou.values()))), 4)
        per_plan = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4) for k in CLASSES.values()}
        res = {"n_plans": len(rows), "split_walls_at_openings": not a.no_split, "box_jitter": a.box_jitter,
               **({"long_side": a.long_side} if a.long_side != LONG_SIDE else {}),
               "dataset_iou": ds_iou, "per_plan_mean_iou": per_plan, "plans": rows,
               "seconds": round(time.time() - t0, 1)}
        print(json.dumps({k: v for k, v in res.items() if k != "plans"}), flush=True)
        if a.roundtrip_out:
            Path(a.roundtrip_out).write_text(json.dumps(res, indent=1))
        if a.roundtrip_only:
            return 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok, fails = 0, []
    with open(out, "w") as f:
        for pid in ids:
            try:
                rec = make_record(data, pid, params, a.box_jitter, not a.no_split, a.long_side)
            except Exception as e:
                fails.append({"plan_id": pid, "error": f"{type(e).__name__}: {e}"[:200]})
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
    print(json.dumps({"records": n_ok, "failed": fails, "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
