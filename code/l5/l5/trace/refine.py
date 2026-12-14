"""Stage 3, render-back refinement of walls and columns: focus boxes, fix, effect gate (two rounds).

Ported from stage0_src/run_raster.py (`overlay`, `parse_boxes`, `fix_inputs`, the refine block of
`run_plan`). Each round:
1. the current walls and columns are drawn as a translucent red mask (alpha 0.35, thin red outline) on
   the trace image (sent frame) and the model returns signed focus boxes (at most 12, at least 40 px);
2. the overlay with the numbered green boxes goes to the fix call; every wall whose axis touches a box and
   every column touching a box is deleted and replaced by the returned walls and columns;
3. effect gate: the change is kept only if the wall mask changes on more than 0.2 % of the boxes' area
   (pixels counted in the sent frame with PIL polygon fill, the Stage 0 rule; the canvas frame of
   ARCHITECTURE.md is not used here so the Stage 0 gate decisions reproduce);
4. no boxes, or a failed call, stops the refinement; the later rounds then carry the plan unchanged.
Doors, windows and rooms are never changed here. Inputs are the drawing and the current state only.
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, box as sbox

from ..io import Sheet
from ..model import Adapter, call_json
from ..raster import poly_ok, raster_fill, union_walls_columns, wall_band
from ..state import Plan, assign_ids
from .frames import SentFrame, crop_image
from .parse import clean_cols, clean_walls_as, parse_boxes, parse_json
from .prompts import BASIS_WORDS, fmt, scale_hint
from .tracing import cols_to_sheet, max_edge, sent_px_per_m, stage_file, walls_to_sheet


def _font():
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 22)   # found through the system font directories
    except OSError:
        return ImageFont.load_default()


def wall_mask(plan: Plan, frame: SentFrame) -> np.ndarray:
    """Bool mask (sent frame, PIL fill) of the union of wall bands and column polygons."""
    return raster_fill(union_walls_columns([plan], frame), tuple(frame.sent_size))


def overlay(img: Image.Image, plan: Plan, frame: SentFrame, boxes: list[dict] | None = None,
            alpha: float = 0.35) -> tuple[Image.Image, np.ndarray]:
    """Trace image with the wall mask in translucent red, thin red outlines and optional numbered green
    boxes (sent frame); returns (image, mask)."""
    m = wall_mask(plan, frame)
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    red = np.array([230, 0, 0], np.float32)
    base[m] = base[m] * (1 - alpha) + red * alpha
    out = base.astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (220, 0, 0), 1)
    im = Image.fromarray(out)
    if boxes:
        d, font = ImageDraw.Draw(im), _font()
        for i, b in enumerate(boxes):
            d.rectangle(b["box"], outline=(0, 170, 0), width=3)
            d.text((b["box"][0] + 4, b["box"][1] + 2), str(i + 1), fill=(0, 140, 0), font=font)
    return im, m


def fix_inputs(plan: Plan, frame: SentFrame, boxes: list[dict], wall_format: str = "axis"
               ) -> tuple[list[int], list[int], str, str]:
    """Indices of the walls and columns touching a box, and the SEGS and BOXES texts (sent frame).

    Axis format (Stage 0): a wall touches a box when its axis does; SEGS lists axis end points and thickness.
    Polygon format: a wall touches a box when its outline does; SEGS lists the outline corners and kind."""
    bgs = [sbox(*b["box"]) for b in boxes]
    if wall_format == "polygon":
        touched, segs = _touched_outlines(plan, frame, bgs)
    else:
        sw = [(frame.to_sent(w.a), frame.to_sent(w.b), w.thickness_px * frame.scale, w.kind) for w in plan.walls]
        touched = [i for i, (a, b, _, _) in enumerate(sw)
                   if a != b and any(LineString([a, b]).intersects(g) for g in bgs)]
        segs = "\n".join(f"- a=({a[0]:.0f},{a[1]:.0f}) b=({b[0]:.0f},{b[1]:.0f}) t={t:.0f} {k}"
                         for a, b, t, k in (sw[i] for i in touched)) or "- none"
    cp = [poly_ok([frame.to_sent(p) for p in c.polygon]) for c in plan.columns]
    touched_c = [i for i, p in enumerate(cp) if p is not None and any(p.intersects(g) for g in bgs)]
    btxt = "\n".join(f'{i + 1}. sign {b["sign"]}, box [{b["box"][0]:.0f}, {b["box"][1]:.0f}, {b["box"][2]:.0f}, '
                     f'{b["box"][3]:.0f}]: {b["reason"]}' for i, b in enumerate(boxes))
    return touched, touched_c, segs, btxt


def _touched_outlines(plan: Plan, frame: SentFrame, bgs: list) -> tuple[list[int], str]:
    touched, lines = [], []
    for i, w in enumerate(plan.walls):
        g = wall_band(w, frame.to_sent, frame.scale)
        if g is not None and any(g.intersects(b) for b in bgs):
            touched.append(i)
            pts = [frame.to_sent(p) for p in w.polygon] if w.polygon else list(g.exterior.coords)[:-1]
            lines.append("- polygon [" + ", ".join(f"[{x:.0f}, {y:.0f}]" for x, y in pts) + f"] {w.kind}")
    return touched, "\n".join(lines) or "- none"


def box_mask(boxes: list[dict], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for b in boxes:
        bx0, by0, bx1, by1 = [int(round(v)) for v in b["box"]]
        m[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = True
    return m


def _with_record(plan: Plan, rec: dict, stopped: str | None) -> Plan:
    out = copy.deepcopy(plan)
    prev = (plan.refinement or {}).get("rounds", [])
    out.refinement = {"rounds": prev + [rec], "stopped": stopped}
    return out


def _boxes_record(boxes: list[dict], frame: SentFrame) -> list[dict]:
    return [dict(b, box_sheet=frame.box_to_sheet(b["box"])) for b in boxes]


def apply_fix(plan: Plan, frame: SentFrame, fixed: dict, touched: list[int], touched_c: list[int],
              wall_format: str = "axis", min_points: int = 4) -> Plan:
    """Plan with the touched walls and columns replaced by the fix reply's (ids renumbered in list order)."""
    ts, tcs = set(touched), set(touched_c)
    new = copy.deepcopy(plan)
    new.walls = [w for i, w in enumerate(new.walls) if i not in ts] + walls_to_sheet(
        clean_walls_as(fixed.get("walls"), wall_format, min_points), frame)
    new.columns = [c for i, c in enumerate(new.columns) if i not in tcs] + cols_to_sheet(clean_cols(fixed.get("columns")), frame)
    for x in new.walls + new.columns:
        x.id = ""
    return assign_ids(new)


def refine_round(img: Image.Image, plan: Plan, frame: SentFrame, adapter: Adapter, rnd: int, raw_dir: Path,
                 meta: dict, params: dict) -> tuple[Plan, str | None]:
    """One focus-fix round; returns (plan after the round with its record, stop reason or None)."""
    pxm = sent_px_per_m(plan.scale.px_per_m, frame)
    hint = scale_hint(pxm, BASIS_WORDS.get(plan.scale.basis, plan.scale.basis))
    w, h = img.size
    ov, m0 = overlay(img, plan, frame, alpha=params["overlay_alpha"])
    fo = call_json(adapter, fmt("focus", W=w, H=h, SCALEHINT=scale_hint(pxm, None, long=False)), [ov],
                   params["effort"], int(params["focus_max_output_tokens"]),
                   dict(meta, stage=f"refine{rnd}_focus", plan_id=plan.plan_id),
                   raw_dir / stage_file(f"refine{rnd}_focus", plan.plan_id), parse_json)
    boxes = parse_boxes(fo["parsed"], int(params["max_boxes"]), float(params["min_box_px"]))
    stopped = (f"round {rnd} focus call failed: {fo['failure']}" if not fo["parsed"]
               else None if boxes else f"round {rnd}: no focus boxes returned")
    if stopped:
        return _with_record(plan, {"round": rnd, "focus": _boxes_record(boxes, frame), "note": stopped}, stopped), stopped
    wf, mp = params.get("wall_format", "axis"), int(params.get("min_points", 4))
    touched, touched_c, segs, btxt = fix_inputs(plan, frame, boxes, wf)
    ov2, _ = overlay(img, plan, frame, boxes, alpha=params["overlay_alpha"])
    fx = call_json(adapter, fmt(params.get("fix_prompt", "fix"), W=w, H=h, SCALEHINT=hint, BOXES=btxt, SEGS=segs), [ov2], params["effort"],
                   int(params["fix_max_output_tokens"]), dict(meta, stage=f"refine{rnd}_fix", plan_id=plan.plan_id),
                   raw_dir / stage_file(f"refine{rnd}_fix", plan.plan_id), parse_json)
    if not fx["parsed"]:
        stopped = f"round {rnd} fix call failed: {fx['failure']}"
        return _with_record(plan, {"round": rnd, "focus": _boxes_record(boxes, frame), "note": stopped}, stopped), stopped
    new = apply_fix(plan, frame, fx["parsed"], touched, touched_c, wf, mp)
    changed = int((m0 ^ wall_mask(new, frame)).sum())
    area = int(box_mask(boxes, m0.shape).sum())
    gate = changed > float(params["effect_gate_frac"]) * max(area, 1)
    rec = {"round": rnd, "n_boxes": len(boxes), "n_walls_replaced": len(touched),
           "n_walls_returned": len(clean_walls_as(fx["parsed"].get("walls"), wf, mp)), "n_cols_replaced": len(touched_c),
           "changed_px": changed, "box_area_px": area, "effect_gate_passed": bool(gate),
           "focus": _boxes_record(boxes, frame)}
    return _with_record(new if gate else plan, rec, None), None


def refine(sheet: Sheet, plan: Plan, adapter: Adapter, raw_dir: str | Path, meta: dict, params: dict,
           rounds: int | None = None) -> list[Plan]:
    """Run the refinement rounds on one plan (sheet frame in and out); return the plan after each round
    (refine1, refine2, ...). After a stop, the later rounds carry the plan unchanged with the note
    'not run: <reason>'."""
    rounds = int(rounds or params["rounds"])
    frame = SentFrame.from_crop(plan.crop)
    img = crop_image(sheet.image(), frame)
    out, cur, stopped = [], plan, None
    for rnd in range(1, rounds + 1):
        if stopped:
            cur = _with_record(cur, {"round": rnd, "note": f"not run: {stopped}"}, stopped)
        else:
            cur, stopped = refine_round(img, cur, frame, adapter, rnd, Path(raw_dir), meta, params)
        out.append(cur)
    return out


__all__ = ["refine", "refine_round", "overlay", "fix_inputs", "apply_fix", "wall_mask", "max_edge"]
