"""Detect and trace records of rendered drafting sheets (training records from drawings rendered from IFC models),
in the reply format of the local arm
(1,000 px long side, pasted on a 1,000 x 1,000 white canvas), with the conventions of make_records.py.

Per sheet (a benchmark sheet directory whose gt/ was written by l5.render.gt_writer):
- ground truth: gt/state.json, the geometry-v1 state that l5.build.state_from_map builds from the sheet's map.json
  and the source IFC (the record the benchmark scores as a prediction, scripts/ceiling_dev.py); from map.json only
  the anchors of the printed room labels (room_name primitives, already in the noised sheet frame) and whether the
  sheet draws a scale bar (scale_bar primitive; the tier1 sheets).
- detect reply (detect-image frame): building_box = the ground-truth plan's building box; rooms = the rooms whose
  name the sheet prints, at their label anchor, sorted by y then x; scale: a sheet with a scale bar gives the true
  px_per_m with basis "scalebar" (the detect prompt's first evidence); a sheet without one gives the prompt's door
  rule, median jamb-to-jamb door length / 0.85 m with basis "doors" (as make_records.detect_reply), or none.
- trace input: built by the pipeline from that reply (seeds_from_reply, the box widened by make_records.jitter_box
  with the plan id as key, trace_inputs with the local arm's limit), so the crop window, the scale sentence and the
  room-label sentence are the ones the pipeline would send.
- trace reply (sent frame, integers, compact JSON, ids from 1, the ordering of make_records.trace_reply): every wall
  cut at the doors and windows that lie on it (make_records.cut_at_openings), kind as in the state; columns as
  outline polygons; rooms with the printed name or null and the outdoor flag; doors and windows as jamb-to-jamb
  segments.
- images: the detect image and the trace crop exactly as the pipeline makes them (detect_image, crop_from_box),
  saved as PNG at their sent size, so the training image spec only pads them to the 1,000 px square.
Round trip (--roundtrip N): the trace reply through the pipeline parser, plan_from_reply and the canvas rasteriser,
against gt/label.png (canvas-1024-v1), per-class IoU pooled over the N sheets of --roundtrip-ids.

  python -I make_records_rendered.py --sheets <sheets.tsv> --images <dir> --out <records.jsonl>
      [--workers 4] [--roundtrip 30 --roundtrip-split train --roundtrip-out <json>]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import make_records as MR  # noqa: E402
from l5.io import load_sheet  # noqa: E402
from l5.raster import render_canvas  # noqa: E402
from l5.state import load_state  # noqa: E402
from l5.trace.detect import PlanSeed, detect_image, seeds_from_reply  # noqa: E402
from l5.trace.frames import SentFrame  # noqa: E402
from l5.trace.parse import parse_json  # noqa: E402
from l5.trace.prompts import fmt, load_params  # noqa: E402
from l5.trace.tracing import plan_from_reply, trace_inputs  # noqa: E402

KINDS = ("wall", "curtain", "railing")


def read_tsv(path) -> list[dict]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    hdr = lines[0].split("\t")
    return [dict(zip(hdr, ln.split("\t"))) for ln in lines[1:]]


def label_anchors(map_json: dict) -> dict:
    """Room GlobalId -> label anchor (sheet px) of the room_name primitives."""
    return {p["globalid"]: p["anchor_px"] for p in map_json.get("primitives", [])
            if p.get("kind") == "room_name" and p.get("globalid") and p.get("anchor_px")}


def has_scale_bar(map_json: dict) -> bool:
    return any(p.get("kind") == "scale_bar" for p in map_json.get("primitives", []))


def detect_reply_state(plan, anchors: dict, scale_bar: bool, ds: float) -> dict:
    """The detect reply of a ground-truth plan in the detect-image frame (integers; px_per_m to one decimal)."""
    rooms = []
    for r in plan.rooms:
        a = anchors.get(getattr(r, "globalid", None))
        if r.name is None or a is None:
            continue
        rooms.append({"name": r.name, "anchor": [round(a[0] * ds), round(a[1] * ds)]})
    rooms.sort(key=lambda r: (r["anchor"][1], r["anchor"][0]))
    if scale_bar and plan.scale.px_per_m:
        scale = {"px_per_m": round(float(plan.scale.px_per_m) * ds, 1), "scale_basis": "scalebar",
                 "scale_note": "Length of the scale bar in the title strip measured in pixels."}
    else:
        lens = [float(np.hypot(o.b[0] - o.a[0], o.b[1] - o.a[1])) for o in plan.doors]
        lens = [v for v in lens if v > 0]
        if lens:
            scale = {"px_per_m": round(float(np.median(lens)) * ds / MR.DOOR_M, 1), "scale_basis": "doors",
                     "scale_note": f"Median clear width of {len(lens)} door openings measured between the jambs, "
                                   f"divided by 0.85 m."}
        else:
            scale = {"px_per_m": None, "scale_basis": "none", "scale_note": "No door, scale bar or dimension string."}
    return {"building_box": [round(v * ds) for v in plan.building_box_px], "rooms": rooms, **scale}


def trace_reply_state(plan, frame: SentFrame, split: bool = True, integer: bool = True) -> tuple[dict, dict]:
    """The trace reply of a ground-truth plan in the sent frame of `frame` (integers), and counts. split=False keeps
    the walls whole and integer=False keeps float coordinates; both serve only the round-trip diagnosis."""
    q = round if integer else float
    ops = [(o.a, o.b) for o in plan.doors + plan.windows]
    ops = [(np.asarray(a, float), np.asarray(b, float)) for a, b in ops]
    walls, n_cut = [], 0
    for w in plan.walls:
        a, b, t = np.asarray(w.a, float), np.asarray(w.b, float), float(w.thickness_px)
        if not t > 0 or float(np.hypot(*(b - a))) <= 0:
            continue
        pieces = MR.cut_at_openings(a, b, t, ops) if split else [(a, b)]
        n_cut += len(pieces) != 1 or not np.allclose(pieces[0][0], a) or not np.allclose(pieces[0][1], b)
        ts = max(1, round(t * frame.scale)) if integer else t * frame.scale
        kind = w.kind if w.kind in KINDS else "wall"
        for pa, pb in pieces:
            sa = [q(v) for v in frame.to_sent(pa)]
            sb = [q(v) for v in frame.to_sent(pb)]
            if sa == sb:
                continue
            sa, sb = MR._ordered(sa, sb)
            walls.append({"a": sa, "b": sb, "thickness_px": ts, "kind": kind})
    seg = {"door": [], "window": []}
    for kind, items in (("door", plan.doors), ("window", plan.windows)):
        for o in items:
            sa = [q(v) for v in frame.to_sent(o.a)]
            sb = [q(v) for v in frame.to_sent(o.b)]
            if sa != sb:
                sa, sb = MR._ordered(sa, sb)
                seg[kind].append({"a": sa, "b": sb})
    cols = []
    for c in plan.columns:
        ring = MR._clean_ring([[q(v) for v in frame.to_sent(p)] for p in c.polygon])
        if len(ring) >= 3:
            cols.append({"polygon": ring})
    rooms = []
    for r in plan.rooms:
        ring = MR._clean_ring([[q(v) for v in frame.to_sent(p)] for p in r.polygon])
        if len(ring) < 3:
            continue
        rooms.append({"name": r.name, "outdoor": bool(r.outdoor), "polygon": ring})

    def key_seg(x):
        return (x["a"][1], x["a"][0], x["b"][1], x["b"][0])
    walls.sort(key=key_seg)
    cols.sort(key=lambda c: (min(p[1] for p in c["polygon"]), min(p[0] for p in c["polygon"])))
    rooms.sort(key=lambda r: (min(p[1] for p in r["polygon"]), min(p[0] for p in r["polygon"])))
    out = {"walls": [{"id": i + 1, **w} for i, w in enumerate(walls)],
           "columns": [{"id": i + 1, **c} for i, c in enumerate(cols)],
           "rooms": [{"id": i + 1, **r} for i, r in enumerate(rooms)],
           "doors": [{"id": i + 1, **d} for i, d in enumerate(sorted(seg["door"], key=key_seg))],
           "windows": [{"id": i + 1, **d} for i, d in enumerate(sorted(seg["window"], key=key_seg))]}
    return out, {"walls": len(walls), "walls_cut": int(n_cut), "columns": len(cols), "rooms": len(rooms),
                 "doors": len(seg["door"]), "windows": len(seg["window"])}


def make_record(row: dict, params: dict, image_dir: Path | None, box_jitter: float = 0.03) -> dict:
    """One rendered sheet -> {plan_id, split, building, tier, scale, noise, size, detect, trace, counts}."""
    gt = Path(row["gt_dir"])
    st = load_state(gt / "state.json")
    if len(st.plans) != 1:
        raise ValueError(f"{len(st.plans)} plans in the ground truth")
    plan = st.plans[0]
    m = json.loads((gt.parent / "map.json").read_text())
    sheet = load_sheet(row["image"])
    small, ds = detect_image(sheet, params["detect"], MR.LONG_SIDE)
    det = detect_reply_state(plan, label_anchors(m), has_scale_bar(m), ds)
    det_prompt = fmt("detect", W=small.size[0], H=small.size[1])
    seed = seeds_from_reply(det, ds)[0]
    seed.box_sheet = MR.jitter_box(seed.box_sheet, sheet.size, row["plan_id"], box_jitter)
    crop, frame, tr_prompt = trace_inputs(sheet, seed, params["trace"], MR.LocalArmLimits())
    tr, counts = trace_reply_state(plan, frame)
    det_img = tr_img = None
    if image_dir is not None:
        image_dir = Path(image_dir).resolve()          # absolute paths, as the scan records hold
        image_dir.mkdir(parents=True, exist_ok=True)
        det_img, tr_img = image_dir / f"{row['plan_id']}_detect.png", image_dir / f"{row['plan_id']}_trace.png"
        for im, p in ((small, det_img), (crop, tr_img)):
            tmp = p.with_name(p.name + ".tmp.png")
            im.save(tmp, optimize=True)
            tmp.replace(p)
    return {"plan_id": row["plan_id"], "key": row["plan_id"], "source": "rendered", "split": row.get("split"),
            "building": row["building"], "storey": int(row["storey"]), "tier": row["tier"], "scale": row["scale"],
            "noise": row["noise"], "sheet": str(det_img) if det_img else row["image"], "size": sheet.size,
            "sheet_sha1": sheet.sha1, "image_mode": small.mode,
            "detect": {"image": {**({"path": str(det_img)} if det_img else {}), "crop": None,
                                 "resize": list(small.size), "pad": MR.LONG_SIDE},
                       "prompt": det_prompt, "reply": MR.dumps(det)},
            "trace": {"image": {**({"path": str(tr_img)} if tr_img else {}), "crop": None, "resize": list(crop.size),
                                "pad": MR.LONG_SIDE},
                      "prompt": tr_prompt, "reply": MR.dumps(tr), "frame": [frame.x0, frame.y0, frame.x1, frame.y1],
                      "seed_box": seed.box_sheet, "frame_scale": frame.scale},
            "counts": counts, "scale_basis": det["scale_basis"], "labels_sent": len(det["rooms"])}


def roundtrip_label(rec: dict, gt_plan=None, split: bool = True, integer: bool = True) -> np.ndarray:
    """Canvas label map of a record's trace reply, through the pipeline parser, Plan and rasteriser. With gt_plan,
    the reply is rebuilt from it with the given switches (the diagnosis variants) instead of the stored text."""
    x0, y0, x1, y1 = rec["trace"]["frame"]
    fr = SentFrame(x0, y0, x1, y1, rec["trace"]["frame_scale"], rec["trace"]["image"]["resize"])
    reply = parse_json(rec["trace"]["reply"]) if gt_plan is None else \
        json.loads(json.dumps(trace_reply_state(gt_plan, fr, split, integer)[0]))
    plan = plan_from_reply(reply, PlanSeed("p0", rec["trace"]["seed_box"]), fr, "axis", 4)
    return render_canvas([plan], rec["size"])[0]


def _one(args):
    row, image_dir = args
    try:
        return make_record(row, load_params(), Path(image_dir) if image_dir else None)
    except Exception as e:
        return {"plan_id": row["plan_id"], "error": f"{type(e).__name__}: {e}"[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True, help="TSV of rendered drawings, columns plan_id, image, gt_dir, split, building, storey, tier, scale, noise")
    ap.add_argument("--images", required=True, help="folder for the sent-size images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--roundtrip", type=int, default=0)
    ap.add_argument("--roundtrip-split", default="train")
    ap.add_argument("--roundtrip-out", default=None)
    a = ap.parse_args()
    from PIL import Image
    t0 = time.time()
    rows = read_tsv(a.sheets)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        recs = list(ex.map(_one, [(r, a.images) for r in rows], chunksize=4))
    fails = [r for r in recs if "error" in r]
    ok = [r for r in recs if "error" not in r]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in ok:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = {"records": len(ok), "failed": fails, "seconds": round(time.time() - t0, 1),
           "scale_basis": {b: sum(r["scale_basis"] == b for r in ok) for b in ("scalebar", "doors", "none")}}
    if a.roundtrip:
        pool = sorted(r["plan_id"] for r in ok if r["split"] == a.roundtrip_split)
        pick = set(random.Random(20261027).sample(pool, min(a.roundtrip, len(pool))))
        by_id = {r["plan_id"]: r for r in ok}
        gt = {r["plan_id"]: r["gt_dir"] for r in rows}
        acc, acc_uncut, acc_float, per = {}, {}, {}, []
        for pid in sorted(pick):
            rec = by_id[pid]
            lab = np.asarray(Image.open(Path(gt[pid]) / "label.png"))
            gpl = load_state(Path(gt[pid]) / "state.json").plans[0]
            p = MR.iou_accumulate(roundtrip_label(rec), lab, acc)
            MR.iou_accumulate(roundtrip_label(rec, gpl, split=False), lab, acc_uncut)
            MR.iou_accumulate(roundtrip_label(rec, gpl, split=False, integer=False), lab, acc_float)
            per.append({"plan_id": pid, "scale": rec["scale"], "tier": rec["tier"], "noise": rec["noise"],
                        "frame_scale": round(rec["trace"]["frame_scale"], 4),
                        **{k: (round(v, 4) if v is not None else None) for k, v in p.items()}})

        def pooled(acc):
            d = {k: round(i / u, 4) for k, (i, u) in acc.items()}
            d["mIoU"] = round(float(np.mean(list(d.values()))), 4)
            return d
        ds_iou = pooled(acc)
        rt = {"n_sheets": len(per), "split": a.roundtrip_split, "seed": 20261027, "dataset_iou": ds_iou,
              "diagnosis": {"walls_whole_integer": pooled(acc_uncut), "walls_whole_float": pooled(acc_float),
                            "note": "the stored replies cut every wall at its openings (the trace prompt's rule) and "
                                    "round to integers in the sent frame; the two variants rebuild the reply from the "
                                    "ground truth without the cut, and without the cut and the rounding"},
              "per_sheet_mean_iou": {k: round(float(np.mean([r[k] for r in per if r[k] is not None])), 4)
                                     for k in MR.CLASSES.values()},
              "by_scale": {s: sum(r["scale"] == s for r in per) for s in ("100", "200", "300")}, "sheets": per}
        res["roundtrip"] = {k: v for k, v in rt.items() if k != "sheets"}
        if a.roundtrip_out:
            Path(a.roundtrip_out).write_text(json.dumps(rt, indent=1))
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
