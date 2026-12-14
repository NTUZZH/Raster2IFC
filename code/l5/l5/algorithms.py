"""Entry points of the two drawing-grounded algorithms of Raster2IFC, usable without the rest of the pipeline.

DGWM, Drawing-Grounded Wall Metrology (Algorithm 1 of the paper): dgwm() measures the thickness of every wall of an
intermediate representation (IR, a geometry-v1 State) on its drawn wall band (stage 1, l5.measure.guard, with the
wall convention of l5.measure.wallconv) and, on a CAD-exported drawing, fits each wall axis to its band (stage 2,
l5.measure.fit). It is the measurement part of the pipeline's guard stage (l5.pipeline.stage_guard calls it), so
its output equals the walls of the pipeline's guarded.json for the same IR, drawing and options; the pipeline then
applies the scale estimate (l5.measure.scale_estimate), which dgwm() leaves out.

DGCA, Drawing-Grounded Consistency Audit (Algorithm 2): dgca() audits a draft IFC model against its source drawing.
On a CAD-exported drawing the model is rendered back with the benchmark renderer at the tier and scale of the
drawing; every element of the IR gets a support score and a check result, and the flagged elements and the
unexplained ink form the review list (l5.verify). It is the pipeline's verify stage (l5.pipeline.stage_verify calls
it) and writes the same report.json and report.png per plan.

Command line: `python cli.py dgwm ...` and `python cli.py dgca ...` (cli.py --help). Python:

    from l5.io import load_sheet
    from l5.state import load_state
    from l5.algorithms import dgwm, dgca
    sheet = load_sheet("sheet.png")
    measured, record = dgwm(load_state("refine2.json"), sheet, mode="drafting", convention="outlined")
    reports = dgca("guarded.json", sheet, "model.ifc", out_dir="audit", mode="drafting", tier="tier0", scale=100)

Modes: 'drafting' (a drawing exported from a CAD or BIM program) and 'scan' (a scanned plan). Wall convention
(drafting mode only): None or 'outlined' (the default: each face of a cut wall drawn as a line), 'filled' (a solid
band without face lines) or 'auto' (decided per plan from the drawing; 'none' keeps the outlined path).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .io import Sheet
from .measure import guard_state
from .measure import load_params as load_guard_params
from .state import State, load_state

DRAFTING, SCAN = "drafting", "scan"


def dgwm(state: State, sheet: Sheet, mode: str = DRAFTING, convention: str | None = None, fit: bool = True, *,
         guard_params: dict | None = None, fit_params: dict | None = None, fit_steps=None,
         wallconv_params: dict | None = None, guard_off: bool = False,
         input_name: str | None = None) -> tuple[State, dict | None]:
    """DGWM on one sheet: (the measured State, the wall-convention record or None).

    state           the IR of the sheet (geometry-v1 State, sheet frame); not changed
    sheet           the drawing (l5.io.load_sheet)
    mode            'drafting' or 'scan' (resolve 'auto' first with l5.measure.choose_mode)
    convention      wall convention: None (default path, no record), 'outlined', 'filled' or 'auto'
    fit             stage 2, the wall axis fitting (applied on drafting sheets only; on a scan the contract notes it)
    guard_params, fit_params, wallconv_params   loaded parameter dicts (None: the packaged parameter files)
    fit_steps       subset of l5.measure.fit.STEPS (None: the default steps of fit_params.json)
    guard_off       the ablation without stage 1 (the IR is copied unchanged)
    input_name      the name written to contract.guard.input (the pipeline writes the source file name)
    """
    from .measure import wallconv as WC
    from .measure.fit import load_params as load_fit_params
    GP = guard_params if guard_params is not None else load_guard_params()
    conv, crec, wp = None, None, None
    if convention is not None:
        wp = wallconv_params if wallconv_params is not None else WC.load_params()
        if not guard_off and mode == DRAFTING:
            conv, crec = WC.resolve(convention, sheet.gray, state.plans, GP, wp, sheet.dpi)
            crec = dict(crec, params_sha1=wp["_sha1"])
    g = state if guard_off else guard_state(state, sheet, mode, GP, conv, wp)
    g.contract = dict(g.contract, guard={"mode": "off" if guard_off else mode, "params_sha1": GP["_sha1"],
                                         "input": input_name})
    if conv and any(v == "filled" for v in conv.values()):   # an outlined result is written as without the option
        g.contract = dict(g.contract, wall_convention=crec)
    if fit:
        FP = fit_params if fit_params is not None else load_fit_params()
        if mode == DRAFTING:
            from .measure.fit import fit_state
            g = fit_state(g, sheet, mode, FP, fit_steps, GP, conv, wp)
        else:
            g.contract = dict(g.contract, fit={"mode": mode, "params_sha1": FP["_sha1"], "steps": [],
                                               "note": "not applied: the fit runs on drafting sheets only"})
    return g, crec


def scale_denominator(plan, sheet: Sheet) -> int | None:
    """Drawing scale 1:N from the plan's px_per_m and the sheet dpi (300 when unknown)."""
    ppm = plan.scale.px_per_m if plan.scale else None
    if not ppm:
        return None
    return int(round(float(sheet.dpi or 300) / 0.0254 / ppm))


def dgca(state_path: str | Path, sheet: Sheet, ifc_path: str | Path, out_dir: str | Path, mode: str = DRAFTING,
         tier: str | None = None, scale: int | None = None, *, verify_params: dict | None = None,
         labels: dict | None = None, threads: int = 2) -> list[dict]:
    """DGCA on one sheet: audits the IFC model built from the measured IR at `state_path` against the drawing.

    Per plan i of the IR, writes <out_dir>/report.json and report.png (plan 0) or <out_dir>/<plan_id>/ (further
    plans); in drafting mode the model is first rendered back into <out_dir>/rerender (rerender_<plan_id>) at `tier`
    (default tier0) and `scale` (default: from the plan scale and the sheet resolution). `labels`: {plan_id: room
    labels read from the drawing} (optional; used by the room check). An IR measured under a scale stated by the
    user (contract 'scale_stated') gets summary.delivered_scale, the delivered scale and its source.
    Returns per plan {plan_id, report, rendered_back, counts, review_list_length}.
    """
    from .render import render_sheet
    from .verify import load_params as load_verify_params
    from .verify import verify, write_report
    VP = verify_params if verify_params is not None else load_verify_params()
    src, out_dir, ifc_path = Path(state_path), Path(out_dir), Path(ifc_path)
    st = load_state(src)
    out = []
    for i, plan in enumerate(st.plans):
        vdir = out_dir / ("" if i == 0 else plan.plan_id)
        rb, rinfo = None, None
        if mode == DRAFTING:
            t = tier or "tier0"
            s = scale or scale_denominator(plan, sheet)
            rdir = out_dir / ("rerender" if i == 0 else f"rerender_{plan.plan_id}")
            rdir.mkdir(parents=True, exist_ok=True)
            # the renderer runs in its own folder: it gets absolute paths (a relative path given on the command line)
            rinfo = render_sheet(Path(os.path.abspath(ifc_path)), i, t, s, Path(os.path.abspath(rdir)), threads=threads,
                                 extra_args=[], draw_railings=True)
            rinfo = {"tier": t, "scale": rinfo.get("scale_denominator"), "seconds": rinfo.get("wall_seconds"),
                     "scale_source": "given" if scale else "estimated" if s else "renderer"}
            rb = {"map": rdir / "map.json", "build_json": ifc_path.parent / "build.json"}
        kw = {}
        if "scale_stated" in (st.contract or {}):   # a scale stated by the user: name the scale's source
            from .measure import stated_scale as _ss
            kw["delivered_scale"] = _ss.delivered_scale(plan, _ss.display_dpi(getattr(sheet, "dpi", None),
                                                                              (st.sheet or {}).get("dpi")))
        rep = verify(st, sheet, mode, VP, rb, plan_id=plan.plan_id, labels=(labels or {}).get(plan.plan_id),
                     geometry_path=src, **kw)
        write_report(rep, vdir, sheet.gray)
        out.append({"plan_id": plan.plan_id, "report": str(vdir / "report.json"), "rendered_back": rinfo,
                    "counts": rep["summary"]["counts"], "review_list_length": rep["summary"]["review_list_length"]})
    return out


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
