"""Stage 1, detect: building boxes, room labels and the drawing scale from the sheet resized to 2048 px.

Ported from stage0_src/run_raster.py (`prepare`, `detect_scale`, the detect block of `run_plan`).
The detect image is the sheet resized to exactly `long_side` px on its long side, enlarged when the sheet
is smaller (Stage 0 behaviour, kept: CubiCasa sheets of about 1500 px were sent at 2048 px).
Reasoning effort and output budget come from params.json (Stage 0: medium, 8000 tokens).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..io import Sheet, resize_long_side
from ..model import Adapter, call_json
from .parse import parse_json
from .prompts import fmt

SCALE_BASES = ("scalebar", "dimension", "doors", "grid", "none")


@dataclass
class PlanSeed:
    """One plan found by detect, in the sheet frame (sheet pixels).

    box_sheet: [x0, y0, x1, y1] of the building footprint. labels: [{'name', 'anchor': [x, y]}].
    px_per_m: sheet pixels per metre or None. scale_basis_raw: the basis word as returned (used verbatim
    in the trace prompt, as in Stage 0)."""
    plan_id: str
    box_sheet: list[float]
    storey_name: str | None = None
    storey_index: int | None = None
    labels: list[dict] = field(default_factory=list)
    px_per_m: float | None = None
    scale_basis_raw: str = "none"
    scale_note: str | None = None
    scale_confidence: str | None = None

    @property
    def scale_basis(self) -> str:
        """The basis as a schema word; an unknown word becomes 'none' (the raw word stays in the note)."""
        return self.scale_basis_raw if self.scale_basis_raw in SCALE_BASES else "none"


def detect_long_side(params: dict, limit: int | None = None, size=None, image_limit: dict | None = None) -> int:
    """Long side of the detect image: params (2048 px) or the API's own limit (adapter.max_long_side) when lower;
    with `image_limit` (the adapter's image_limit) and the sheet `size`, lowered further until the resized image
    fits that limit (l5.model.image_limit.fit_long_side)."""
    n = int(min(params["long_side"], limit)) if limit else int(params["long_side"])
    if image_limit and size is not None:
        from ..model.image_limit import fit_long_side
        if not params.get("allow_enlarge", True):
            n = min(n, max(int(size[0]), int(size[1])))
        n = fit_long_side(size, n, image_limit)
    return n


def detect_image(sheet: Sheet, params: dict, limit: int | None = None,
                 image_limit: dict | None = None) -> tuple[Image.Image, float]:
    """(detect image, ds) with detect_px = ds * sheet_px; `limit` is the adapter's max_long_side (None = none),
    `image_limit` the adapter's image_limit (None = none)."""
    return resize_long_side(sheet.image(), detect_long_side(params, limit, sheet.size, image_limit),
                            bool(params.get("allow_enlarge", True)))


def detect_scale(entry: dict, ds: float) -> float | None:
    """px_per_m of the SHEET from a reply entry (given in the detect-image frame), or None."""
    try:
        v = float(entry.get("px_per_m"))
    except Exception:
        return None
    if not np.isfinite(v) or v <= 0:
        return None
    return v / ds


def _labels(rooms, ds: float, box: list[float] | None = None) -> list[dict]:
    out = []
    for r in rooms or []:
        try:
            ax, ay = float(r["anchor"][0]) / ds, float(r["anchor"][1]) / ds
        except Exception:
            continue
        if box is None or (box[0] <= ax <= box[2] and box[1] <= ay <= box[3]):
            out.append({"name": r.get("name"), "anchor": [ax, ay]})
    return out


def _seed(i: int, entry: dict, top: dict, ds: float, n: int) -> PlanSeed | None:
    try:
        bb = [float(v) / ds for v in entry["building_box"]]
    except Exception:
        return None
    if len(bb) != 4:
        return None
    box = [min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3])]
    src = entry if "px_per_m" in entry else top
    rooms = entry.get("rooms") if "rooms" in entry else top.get("rooms")
    name = entry.get("storey_name")
    conf = src.get("scale_confidence")
    return PlanSeed(plan_id=f"p{i}", box_sheet=bb, storey_name=None if name is None else str(name),
                    storey_index=entry.get("storey_index") if n > 1 else None,
                    labels=_labels(rooms, ds, None if entry is top or "rooms" in entry else box),
                    px_per_m=detect_scale(src, ds), scale_basis_raw=str(src.get("scale_basis") or "none"),
                    scale_note=src.get("scale_note"),
                    scale_confidence=conf if conf in ("high", "medium", "low", "none") else None)


def seeds_from_reply(parsed: dict | None, ds: float) -> list[PlanSeed]:
    """Plan seeds from the detect reply.

    The Stage 0 prompt returns one 'building_box' (the target plan: the whole footprint drawn on the
    sheet), giving one seed with every label. A reply with a 'plans' list (one entry per building box, each
    with its own building_box and optionally rooms, storey_name, px_per_m) gives one seed per entry; an
    entry without rooms takes the top-level labels whose anchor lies inside its box, an entry without a
    scale takes the top-level scale. box_sheet keeps the reply's corner order (Stage 0 sorted the corners
    only when cropping)."""
    if not parsed:
        return []
    entries = [e for e in parsed.get("plans") or [] if isinstance(e, dict) and "building_box" in e]
    if not entries and "building_box" in parsed:
        entries = [parsed]
    seeds = [_seed(i, e, parsed, ds, len(entries)) for i, e in enumerate(entries)]
    seeds = [s for s in seeds if s is not None]
    for i, s in enumerate(seeds):
        s.plan_id = f"p{i}"
    return seeds


def detect(sheet: Sheet, adapter: Adapter, raw_dir: str | Path, meta: dict, params: dict) -> tuple[list[PlanSeed], dict]:
    """Call (or resume) the detect stage; return the seeds and the raw-file dict (raw_dir/detect.json)."""
    small, ds = detect_image(sheet, params, getattr(adapter, "max_long_side", None), getattr(adapter, "image_limit", None))
    det = call_json(adapter, fmt("detect", W=small.size[0], H=small.size[1]), [small], params["effort"],
                    int(params["max_output_tokens"]), dict(meta, stage="detect"), Path(raw_dir) / "detect.json",
                    parse_json)
    return seeds_from_reply(det["parsed"], ds), det
