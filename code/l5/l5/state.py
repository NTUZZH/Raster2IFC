"""The structured floor-plan geometry (schema/geometry-v1.json) as Python objects.

Frames and units: every coordinate is a SHEET pixel of the original input image (x right, y down,
origin top-left); thickness is in sheet pixels. See ARCHITECTURE.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import jsonschema

from .paths import SCHEMA_DIR

VERSION = "geometry-v1"
CANVAS_VERSION = "canvas-1024-v1"
_SCHEMA: dict | None = None


def schema() -> dict:
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = json.loads((SCHEMA_DIR / "geometry-v1.json").read_text())
    return _SCHEMA


@dataclass
class Wall:
    id: str
    a: list[float]
    b: list[float]
    thickness_px: float
    kind: str = "wall"                     # wall | curtain | railing
    thickness_source: str = "model"        # model | measured | fallback | ground_truth
    thickness_model_px: float | None = None
    guard: dict | None = None
    globalid: str | None = None
    part: str | None = None                # "cut" | "below_cut" for ground-truth walls (the renderer's cut part); None for traced walls
    polygon: list[list[float]] | None = None  # footprint outline returned by the 'polygon' variant (sheet px); else None


@dataclass
class Column:
    id: str
    polygon: list[list[float]]
    globalid: str | None = None


@dataclass
class Opening:
    id: str
    a: list[float]
    b: list[float]
    host_wall: str | None = None
    globalid: str | None = None


@dataclass
class Room:
    id: str
    name: str | None
    outdoor: bool
    polygon: list[list[float]]
    globalid: str | None = None


@dataclass
class Scale:
    px_per_m: float | None
    basis: str = "none"                    # scalebar | dimension | doors | grid | none | ground_truth
    confidence: str = "none"               # high | medium | low | none
    note: str | None = None


@dataclass
class Crop:
    x0: float
    y0: float
    x1: float
    y1: float
    scale: float                           # sent_px = scale * sheet_px
    sent_size: list[int]


@dataclass
class Plan:
    plan_id: str
    building_box_px: list[float]
    storey_name: str | None
    scale: Scale
    crop: Crop
    walls: list[Wall] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)
    doors: list[Opening] = field(default_factory=list)
    windows: list[Opening] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    storey_index: int | None = None
    refinement: dict | None = None


@dataclass
class State:
    sheet: dict                            # path, size_px [w, h], dpi, sha1
    plans: list[Plan]
    contract: dict                         # model, prompt_hashes, reasoning, canvas_version, pipeline_version, source
    version: str = VERSION


# ------------------------------------------------------------------ serialisation
def to_dict(state: State) -> dict:
    d = asdict(state)
    for p in d["plans"]:            # a wall's polygon is written only when present (default states unchanged)
        for w in p["walls"]:
            if w.get("polygon") is None:
                w.pop("polygon", None)
    return {"version": d["version"], "sheet": d["sheet"], "plans": d["plans"], "contract": d["contract"]}


def from_dict(d: dict) -> State:
    plans = []
    for p in d["plans"]:
        plans.append(Plan(
            plan_id=p["plan_id"], building_box_px=p["building_box_px"], storey_name=p.get("storey_name"),
            scale=Scale(**{k: p["scale"].get(k) for k in ("px_per_m", "basis", "confidence", "note")}),
            crop=Crop(**{k: p["crop"][k] for k in ("x0", "y0", "x1", "y1", "scale", "sent_size")}),
            walls=[Wall(**_pick(w, Wall)) for w in p.get("walls", [])],
            columns=[Column(**_pick(c, Column)) for c in p.get("columns", [])],
            doors=[Opening(**_pick(o, Opening)) for o in p.get("doors", [])],
            windows=[Opening(**_pick(o, Opening)) for o in p.get("windows", [])],
            rooms=[Room(**_pick(r, Room)) for r in p.get("rooms", [])],
            storey_index=p.get("storey_index"), refinement=p.get("refinement")))
    return State(sheet=d["sheet"], plans=plans, contract=d["contract"], version=d.get("version", VERSION))


def _pick(d: dict, cls) -> dict:
    keys = cls.__dataclass_fields__.keys()
    return {k: d[k] for k in keys if k in d}


def validate_state(state: State | dict) -> None:
    """Raise jsonschema.ValidationError when the state does not satisfy schema/geometry-v1.json."""
    d = state if isinstance(state, dict) else to_dict(state)
    jsonschema.validate(d, schema(), cls=jsonschema.Draft202012Validator)


def save_state(state: State, path: str | Path, validate: bool = True) -> None:
    d = to_dict(state)
    if validate:
        validate_state(d)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1))


def load_state(path: str | Path, validate: bool = True) -> State:
    d = json.loads(Path(path).read_text())
    if validate:
        validate_state(d)
    return from_dict(d)


def file_sha1(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ ids
_PREFIX = {"walls": "w", "columns": "c", "doors": "d", "windows": "n", "rooms": "r"}


def assign_ids(plan: Plan) -> Plan:
    """Give every element a stable id (w0.., c0.., d0.., n0.., r0..) in list order. Existing ids are kept
    only when every element of the list already has a non-empty id."""
    for attr, pre in _PREFIX.items():
        items = getattr(plan, attr)
        if items and all(getattr(x, "id", None) for x in items):
            continue
        for i, x in enumerate(items):
            x.id = f"{pre}{i}"
    return plan


# ------------------------------------------------------------------ Stage 0 compatibility
def from_stage0(state_json: str | Path, image_path: str | Path | None = None, plan_id: str = "p0",
                model: str = "gpt-6.1-sol", prompt_hashes: dict | None = None) -> State:
    """Convert a Stage 0 geometry state (sent frame, run_raster.py) to a geometry-v1 State in the sheet frame.

    Stage 0 stored walls/doors/windows/rooms/columns in the frame of the image SENT to the trace stage; the
    stored `crop` {x0, y0, x1, y1, scale, sent_size} maps sent -> sheet by sheet = sent / scale + (x0, y0).
    Thickness is divided by the crop scale. Stage 0 elements had no ids; ids are assigned in list order.
    """
    s = json.loads(Path(state_json).read_text())
    cr = s["crop"]
    sc = float(cr["scale"])

    def pt(p):
        return [float(p[0]) / sc + cr["x0"], float(p[1]) / sc + cr["y0"]]

    walls = [Wall(id="", a=pt(w["a"]), b=pt(w["b"]), thickness_px=float(w["thickness_px"]) / sc,
                  kind=w.get("kind", "wall"), thickness_source="model") for w in s.get("walls", [])]
    cols = [Column(id="", polygon=[pt(p) for p in c["polygon"]]) for c in s.get("columns", [])
            if len(c.get("polygon", [])) >= 3]
    doors = [Opening(id="", a=pt(o["a"]), b=pt(o["b"])) for o in s.get("doors", [])]
    wins = [Opening(id="", a=pt(o["a"]), b=pt(o["b"])) for o in s.get("windows", [])]
    rooms = [Room(id="", name=r.get("name"), outdoor=bool(r.get("outdoor", False)),
                  polygon=[pt(p) for p in r["polygon"]]) for r in s.get("rooms", []) if len(r.get("polygon", [])) >= 3]
    img = str(image_path or s.get("image"))
    size = list(s.get("image_size") or [0, 0])
    pxm = s.get("px_per_m_sheet")
    plan = Plan(plan_id=plan_id, building_box_px=[cr["x0"], cr["y0"], cr["x1"], cr["y1"]],
                storey_name=None,
                scale=Scale(px_per_m=float(pxm) if pxm else None, basis=s.get("scale_basis") or "none",
                            confidence="medium" if pxm else "none", note=s.get("scale_note")),
                crop=Crop(x0=cr["x0"], y0=cr["y0"], x1=cr["x1"], y1=cr["y1"], scale=sc, sent_size=list(cr["sent_size"])),
                walls=walls, columns=cols, doors=doors, windows=wins, rooms=rooms,
                refinement={"note": s.get("refine_note"), "stopped": s.get("stopped")})
    assign_ids(plan)
    st = State(sheet={"path": img, "size_px": size, "dpi": None, "sha1": None}, plans=[plan],
               contract={"model": model, "prompt_hashes": prompt_hashes or {}, "reasoning": {},
                         "canvas_version": CANVAS_VERSION, "pipeline_version": "stage0", "source": "stage0"})
    return st


def deepcopy_state(state: State) -> State:
    return copy.deepcopy(state)
