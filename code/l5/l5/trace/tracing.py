"""Stage 2, trace: walls, columns, rooms, doors and windows of one plan from its full-resolution crop.

Ported from stage0_src/run_raster.py (`crop_from_box`, the trace block of `run_plan`). The model replies
in the sent frame; `plan_from_reply` converts every element to the sheet frame before the Plan exists.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..io import Sheet
from ..model import Adapter, call_json
from ..state import Column, Opening, Plan, Room, Scale, Wall, assign_ids
from .detect import PlanSeed
from .frames import SentFrame, crop_from_box
from .parse import clean_cols, clean_rooms, clean_segs, clean_walls_as, parse_json
from .prompts import BASIS_WORDS, fmt, room_hint, scale_hint


def max_edge(params: dict, adapter: Adapter | None) -> int:
    """Long-side cap of the trace image: params (3000 px) or the API's own limit when lower."""
    lim = getattr(adapter, "max_long_side", None) if adapter is not None else None
    return int(min(params["max_edge"], lim)) if lim else int(params["max_edge"])


def sent_px_per_m(seed_or_plan_ppm: float | None, frame: SentFrame) -> float | None:
    """Pixels per metre of the sent image (sheet value times the crop scale)."""
    return seed_or_plan_ppm * frame.scale if seed_or_plan_ppm else None


def trace_inputs(sheet: Sheet, seed: PlanSeed, params: dict, adapter: Adapter | None = None
                 ) -> tuple[Image.Image, SentFrame, str]:
    """(trace image, its frame, the filled trace prompt)."""
    crop, frame = crop_from_box(sheet.image(), seed.box_sheet, max_edge(params, adapter),
                                float(params.get("pad_frac", 0.03)), int(params.get("min_crop_px", 16)),
                                limit=getattr(adapter, "image_limit", None) if adapter is not None else None)
    pxm = sent_px_per_m(seed.px_per_m, frame)
    hint = scale_hint(pxm, BASIS_WORDS.get(seed.scale_basis_raw, seed.scale_basis_raw))
    prompt = fmt(params.get("prompt", "trace"), W=crop.size[0], H=crop.size[1], SCALEHINT=hint, ROOMHINT=room_hint(seed.labels, frame))
    return crop, frame, prompt


def seed_scale(seed: PlanSeed) -> Scale:
    """The plan's scale record (Stage 0 had no confidence word: medium when a scale was found)."""
    note = seed.scale_note
    if seed.scale_basis_raw != seed.scale_basis:
        note = f"{note or ''} [basis given as '{seed.scale_basis_raw}']".strip()
    conf = seed.scale_confidence or ("medium" if seed.px_per_m else "none")
    return Scale(px_per_m=seed.px_per_m, basis=seed.scale_basis, confidence=conf, note=note)


def walls_to_sheet(ws: list[dict], frame: SentFrame) -> list[Wall]:
    """Cleaned sent-frame walls to sheet-frame Walls (a returned outline is kept as `polygon`)."""
    out = [Wall(id="", a=frame.to_sheet(w["a"]), b=frame.to_sheet(w["b"]), thickness_px=w["thickness_px"] / frame.scale,
                kind=w["kind"], thickness_source="model") for w in ws]
    for wall, w in zip(out, ws):
        if "polygon" in w:
            wall.polygon = [frame.to_sheet(p) for p in w["polygon"]]
    return out


def cols_to_sheet(cs: list[dict], frame: SentFrame) -> list[Column]:
    return [Column(id="", polygon=[frame.to_sheet(p) for p in c["polygon"]]) for c in cs]


def plan_from_reply(parsed: dict, seed: PlanSeed, frame: SentFrame, wall_format: str = "axis",
                    min_points: int = 4) -> Plan:
    """A sheet-frame Plan from the cleaned trace reply (walls as axis + thickness, or as outlines)."""
    bb = seed.box_sheet
    plan = Plan(plan_id=seed.plan_id,
                building_box_px=[min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3])],
                storey_name=seed.storey_name, storey_index=seed.storey_index, scale=seed_scale(seed),
                crop=frame.crop_record(),
                walls=walls_to_sheet(clean_walls_as(parsed.get("walls"), wall_format, min_points), frame),
                columns=cols_to_sheet(clean_cols(parsed.get("columns")), frame),
                doors=[Opening(id="", a=frame.to_sheet(o["a"]), b=frame.to_sheet(o["b"]))
                       for o in clean_segs(parsed.get("doors"))],
                windows=[Opening(id="", a=frame.to_sheet(o["a"]), b=frame.to_sheet(o["b"]))
                         for o in clean_segs(parsed.get("windows"))],
                rooms=[Room(id="", name=r["name"], outdoor=r["outdoor"], polygon=[frame.to_sheet(p) for p in r["polygon"]])
                       for r in clean_rooms(parsed.get("rooms"))],
                refinement=None)
    return assign_ids(plan)


def stage_file(stage: str, plan_id: str) -> str:
    """Raw-file name of a per-plan stage: '<stage>.json' for p0 (the Stage 0 name), '<plan_id>_<stage>.json'
    for the further plans of a multi-plan sheet."""
    return f"{stage}.json" if plan_id == "p0" else f"{plan_id}_{stage}.json"


def trace(sheet: Sheet, seed: PlanSeed, adapter: Adapter, raw_dir: str | Path, meta: dict, params: dict
          ) -> tuple[Plan | None, dict]:
    """Call (or resume) the trace stage for one seed; return the Plan (None on failure) and the raw dict."""
    crop, frame, prompt = trace_inputs(sheet, seed, params, adapter)
    tr = call_json(adapter, prompt, [crop], params["effort"], int(params["max_output_tokens"]),
                   dict(meta, stage="trace", plan_id=seed.plan_id), Path(raw_dir) / stage_file("trace", seed.plan_id),
                   parse_json)
    if not tr["parsed"]:
        return None, tr
    return plan_from_reply(tr["parsed"], seed, frame, params.get("wall_format", "axis"),
                           int(params.get("min_points", 4))), tr
