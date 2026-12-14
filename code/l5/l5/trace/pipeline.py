"""One sheet through detect, trace and refine, with the run-folder layout of ARCHITECTURE.md:

runs/<run>/raw/<key>/<stage>.json            raw replies (Stage 0 format; resume reuses them)
runs/<run>/state/<key>/{trace,refine1,...}.json  geometry-v1 states (sheet frame, every plan of the sheet)
runs/<run>/pred/<key>/<state>/{pred_label.png, pred_rooms.json, pred_vis.png}   canvas outputs
runs/<run>/overlays/<key>_<plan>_<state>.png  wall mask on the trace image, for viewing
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .. import __version__
from ..io import Sheet, load_sheet
from ..model import Adapter
from ..raster import write_pred
from ..state import CANVAS_VERSION, State, to_dict, validate_state
from .detect import PlanSeed, detect, detect_image
from .frames import SentFrame, crop_image
from .parse import parse_boxes
from .prompts import BASIS_WORDS, fmt, load_params, prompt_hashes, scale_hint
from .refine import fix_inputs, overlay, refine
from .onecall import onecall, onecall_inputs
from .tracing import trace, trace_inputs

log = logging.getLogger("l5.trace")


def reasoning(params: dict) -> dict:
    """Stage (or template) name -> reasoning effort of the calls the variant makes."""
    if params.get("onecall"):
        return {params["onecall"].get("prompt", "onecall"): params["onecall"]["effort"]}
    return {"detect": params["detect"]["effort"], "trace": params["trace"]["effort"],
            "focus": params["refine"]["effort"], "fix": params["refine"]["effort"]}


def contract(adapter: Adapter, params: dict) -> dict:
    """The contract record of every state written by this module. A variant of the representation ablation
    appears in pipeline_version as '<version>+<variant>' and in its prompt hashes; the default is unchanged."""
    variant = params.get("variant", "default")
    return {"model": adapter.model, "prompt_hashes": prompt_hashes(variant), "reasoning": reasoning(params),
            "canvas_version": CANVAS_VERSION,
            "pipeline_version": __version__ if variant == "default" else f"{__version__}+{variant}",
            "source": "model", "arm": adapter.arm}


def _save(sheet: Sheet, plans: list, ctr: dict, path: Path) -> bool:
    """Write the state; return False (and leave the file and its time stamp alone) when the file already
    holds the same content, so the later stages of l5.pipeline see it as up to date."""
    st = State(sheet=sheet.sheet_dict(), plans=plans, contract=ctr)
    validate_state(st)
    text = json.dumps(to_dict(st), indent=1)
    if path.exists() and path.read_text() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return True


def _outputs(sheet: Sheet, key: str, name: str, plans: list, run_dir: Path, render: bool,
             changed: bool = True) -> None:
    if not render or not plans:
        return
    if not changed and (run_dir / "pred" / key / name / "pred_label.png").exists():
        return
    write_pred(plans, sheet.gray, run_dir / "pred" / key / name)
    od = run_dir / "overlays"
    od.mkdir(parents=True, exist_ok=True)
    for p in plans:
        fr = SentFrame.from_crop(p.crop)
        overlay(crop_image(sheet.image(), fr), p, fr)[0].save(od / f"{key}_{p.plan_id}_{name}.png")


def run_sheet(image_path: str | Path, key: str, run_dir: str | Path, adapter: Adapter, stages: set[str],
              params: dict | None = None, render: bool = True, run: str | None = None) -> dict:
    """Detect, trace and refine one sheet; write raw replies, states and canvas outputs; return a summary.

    Raises l5.model.CapReached when the spending cap stops a call (outputs written so far stay)."""
    params = params or load_params()
    run_dir = Path(run_dir)
    run = run or run_dir.name
    sheet = load_sheet(image_path)
    raw = run_dir / "raw" / key
    meta = {"run": run, "plan": key}
    if params.get("onecall"):
        return _run_onecall(sheet, key, run_dir, adapter, params, render, run, raw, meta)
    seeds, det = detect(sheet, adapter, raw, meta, params["detect"])
    summary = {"key": key, "size": sheet.size, "n_plans": len(seeds), "cost_usd": det["cost_usd"], "states": []}
    if not seeds:
        log.info("%s %s detect failed: %s", run, key, det["failure"])
        return summary
    log.info("%s %s detect: %d plan(s), sheet %dx%d, px_per_m %s, $%.4f", run, key, len(seeds), *sheet.size,
             seeds[0].px_per_m and round(seeds[0].px_per_m, 1), det["cost_usd"])
    if "trace" not in stages:
        return summary
    ctr = contract(adapter, params)
    traced = []
    for seed in seeds:
        plan, tr = trace(sheet, seed, adapter, raw, meta, params["trace"])
        summary["cost_usd"] += tr["cost_usd"]
        if plan is None:
            log.info("%s %s %s trace failed: %s", run, key, seed.plan_id, tr["failure"])
            continue
        log.info("%s %s %s trace: %d walls, %d columns, %d rooms, %d doors, %d windows, $%.4f", run, key,
                 plan.plan_id, len(plan.walls), len(plan.columns), len(plan.rooms), len(plan.doors),
                 len(plan.windows), tr["cost_usd"])
        traced.append(plan)
    if not traced:
        return summary
    sd = run_dir / "state" / key
    ch = _save(sheet, traced, ctr, sd / "trace.json")
    _outputs(sheet, key, "trace", traced, run_dir, render, ch)
    summary["states"].append("trace")
    if "refine" not in stages:
        return summary
    per_plan = [refine(sheet, p, adapter, raw, meta, params["refine"]) for p in traced]
    for rnd in range(len(per_plan[0])):
        plans = [pp[rnd] for pp in per_plan]
        name = f"refine{rnd + 1}"
        ch = _save(sheet, plans, ctr, sd / f"{name}.json")
        _outputs(sheet, key, name, plans, run_dir, render, ch)
        summary["states"].append(name)
        for p in plans:
            log.info("%s %s %s %s: %s", run, key, p.plan_id, name, (p.refinement or {}).get("rounds", [{}])[-1])
    return summary


def _run_onecall(sheet: Sheet, key: str, run_dir: Path, adapter: Adapter, params: dict, render: bool, run: str,
                 raw: Path, meta: dict) -> dict:
    """The 'onecall' variant: one call, its state saved as state/<key>/trace.json (no refinement)."""
    plans, out = onecall(sheet, adapter, raw, meta, params["onecall"])
    summary = {"key": key, "size": sheet.size, "n_plans": len(plans), "cost_usd": out["cost_usd"], "states": []}
    if not plans:
        log.info("%s %s onecall failed: %s", run, key, out["failure"])
        return summary
    log.info("%s %s onecall: %d plan(s), %d walls, %d rooms, $%.4f", run, key, len(plans), len(plans[0].walls),
             len(plans[0].rooms), out["cost_usd"])
    ch = _save(sheet, plans, contract(adapter, params), run_dir / "state" / key / "trace.json")
    _outputs(sheet, key, "trace", plans, run_dir, render, ch)
    summary["states"].append("trace")
    return summary


def dry_sheet(image_path: str | Path, key: str, out_dir: str | Path, params: dict | None = None,
              adapter: Adapter | None = None) -> dict:
    """Write every image and prompt of the three stages without any call (Stage 0 `dry_plan`): detect on
    the sheet; trace on a whole-sheet box with one example label; focus and fix on a one-wall example
    state and one example box; plus the canvas outputs of that example state. The prompts are the variant's
    (params from load_params(variant=...)); for 'onecall' only the single image and prompt are written."""
    from ..state import Plan, Scale, Wall
    params = params or load_params()
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sheet = load_sheet(image_path)
    if params.get("onecall"):
        img, frame, prompt = onecall_inputs(sheet, params["onecall"], adapter)
        img.save(od / "onecall_image.png")
        (od / "onecall_prompt.txt").write_text(prompt)
        info = {"key": key, "image": sheet.size, "onecall_image": list(img.size), "scale": frame.scale}
        log.info("dry %s: %s", key, info)
        return info
    small, ds = detect_image(sheet, params["detect"], getattr(adapter, "max_long_side", None),
                             getattr(adapter, "image_limit", None))
    small.save(od / "detect_image.png")
    (od / "detect_prompt.txt").write_text(fmt("detect", W=small.size[0], H=small.size[1]))
    seed = PlanSeed("p0", [0.0, 0.0, float(sheet.size[0]), float(sheet.size[1])],
                    labels=[{"name": "OH", "anchor": [sheet.size[0] / 2, sheet.size[1] / 2]}])
    crop, frame, prompt = trace_inputs(sheet, seed, params["trace"], adapter)
    crop.save(od / "trace_image.png")
    (od / "trace_prompt.txt").write_text(prompt)
    pxm = 50.0
    tname, fname = params["trace"].get("prompt", "trace"), params["refine"].get("fix_prompt", "fix")
    wf = params["refine"].get("wall_format", "axis")
    (od / "trace_prompt_with_scale.txt").write_text(fmt(tname, W=crop.size[0], H=crop.size[1],
                                                         SCALEHINT=scale_hint(pxm, BASIS_WORDS["doors"]), ROOMHINT=""))
    cw, ch = crop.size
    wall = Wall(id="w0", a=frame.to_sheet([cw * 0.2, ch * 0.5]), b=frame.to_sheet([cw * 0.8, ch * 0.5]),
                thickness_px=12.0 / frame.scale)
    if wf == "polygon":
        wall.polygon = [frame.to_sheet(p) for p in ([cw * 0.2, ch * 0.5 - 6], [cw * 0.8, ch * 0.5 - 6],
                                                     [cw * 0.8, ch * 0.5 + 6], [cw * 0.2, ch * 0.5 + 6])]
    plan = Plan("p0", [0.0, 0.0, float(sheet.size[0]), float(sheet.size[1])], None, Scale(None), frame.crop_record(),
                walls=[wall])
    ov, _ = overlay(crop, plan, frame)
    ov.save(od / "focus_image.png")
    (od / "focus_prompt.txt").write_text(fmt("focus", W=cw, H=ch, SCALEHINT=scale_hint(None, None, long=False)))
    boxes = parse_boxes({"focus": [{"sign": "+", "box": [cw * 0.4, ch * 0.4, cw * 0.6, ch * 0.6],
                                    "reason": "example box"}]})
    _, _, segs, btxt = fix_inputs(plan, frame, boxes, wf)
    overlay(crop, plan, frame, boxes)[0].save(od / "fix_image.png")
    (od / "fix_prompt.txt").write_text(fmt(fname, W=cw, H=ch, SCALEHINT=scale_hint(None, None), BOXES=btxt, SEGS=segs))
    write_pred([plan], sheet.gray, od / "pred_example")
    info = {"key": key, "image": sheet.size, "detect_image": list(small.size), "trace_image": list(crop.size),
            "trace_scale": frame.scale}
    log.info("dry %s: %s", key, info)
    return info
