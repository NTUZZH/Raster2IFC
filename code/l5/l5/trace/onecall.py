"""The 'onecall' variant of the representation ablation: one model call per sheet does the work of detect,
trace and refinement (building box, storey name, scale with basis, walls, columns, doors, windows, rooms).

The image sent is the whole sheet with the trace rule (long side at most 3000 px or the API's limit, never
enlarged); the prompt is l5/trace/prompts/onecall.txt (the detect and trace instructions in one text, same
conventions and field names). The reply is in the sent frame and is converted to a sheet-frame Plan here.
A reply with a 'plans' list (one entry per building box, each with the fields of a single reply) gives one Plan
per entry. There is no refinement and no thickness guard for this variant, and no room-label anchors are
returned (the rooms carry their printed names instead).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..io import Sheet
from ..model import Adapter, call_json
from ..state import Plan
from .detect import PlanSeed
from .frames import SentFrame, crop_from_box
from .parse import parse_json
from .prompts import fmt
from .tracing import plan_from_reply


def onecall_inputs(sheet: Sheet, cfg: dict, adapter: Adapter | None = None) -> tuple[Image.Image, SentFrame, str]:
    """(whole-sheet image at the trace resolution rule, its frame, the filled prompt)."""
    lim = getattr(adapter, "max_long_side", None) if adapter is not None else None
    edge = int(min(cfg["max_edge"], lim)) if lim else int(cfg["max_edge"])
    w, h = sheet.size
    img, frame = crop_from_box(sheet.image(), [0.0, 0.0, float(w), float(h)], edge, pad_frac=0.0,
                               limit=getattr(adapter, "image_limit", None) if adapter is not None else None)
    return img, frame, fmt(cfg.get("prompt", "onecall"), W=img.size[0], H=img.size[1])


def _seed(i: int, e: dict, frame: SentFrame, n: int) -> PlanSeed | None:
    """The sheet-frame seed of one reply entry (box and scale converted from the sent frame)."""
    try:
        bb = [float(v) for v in e["building_box"]]
        box = frame.box_to_sheet(bb) if len(bb) == 4 else None
    except Exception:
        box = None
    if box is None:
        box = [float(frame.x0), float(frame.y0), float(frame.x1), float(frame.y1)]
    try:
        v = float(e.get("px_per_m"))
        ppm = v / frame.scale if v > 0 and v == v and v != float("inf") else None
    except Exception:
        ppm = None
    name = e.get("storey_name")
    return PlanSeed(plan_id=f"p{i}", box_sheet=box, storey_name=None if name is None else str(name),
                    storey_index=e.get("storey_index") if n > 1 else None, labels=[], px_per_m=ppm,
                    scale_basis_raw=str(e.get("scale_basis") or "none"), scale_note=e.get("scale_note"))


def plans_from_onecall(parsed: dict | None, frame: SentFrame) -> list[Plan]:
    """Sheet-frame Plans from the one-call reply (one, or one per entry of a 'plans' list)."""
    if not isinstance(parsed, dict):
        return []
    entries = [e for e in parsed.get("plans") or [] if isinstance(e, dict)] or [parsed]
    out = []
    for i, e in enumerate(entries):
        out.append(plan_from_reply(e, _seed(i, e, frame, len(entries)), frame))
    return out


def onecall(sheet: Sheet, adapter: Adapter, raw_dir: str | Path, meta: dict, cfg: dict) -> tuple[list[Plan], dict]:
    """Call (or resume, raw_dir/onecall.json) the single call; return the Plans and the raw-file dict."""
    img, frame, prompt = onecall_inputs(sheet, cfg, adapter)
    out = call_json(adapter, prompt, [img], cfg["effort"], int(cfg["max_output_tokens"]), dict(meta, stage="onecall"),
                    Path(raw_dir) / "onecall.json", parse_json)
    return plans_from_onecall(out["parsed"], frame), out
