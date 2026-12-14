"""The end-to-end pipeline of one sheet: detect -> trace -> refine (model, l5.trace) ->
guard (l5.measure) -> build (l5.build) -> verify (l5.verify) -> report.

Run folder (runs/<run>/), per sheet key <key>:
  raw/<key>/<stage>.json                      model replies (resume reuses them; l5.trace)
  state/<key>/{trace,refine1,refine2}.json    model states (sheet frame, geometry-v1)
  state/<key>/guarded.json                    after the thickness guard
  pred/<key>/<state>/                         canvas outputs of every state, `guarded` included
  ifc/<key>/model.ifc, ifc/<key>/build.json   the built IFC4 model (one storey per plan)
  verify/<key>/{report.json,report.png}       verification of plan p0; further plans in verify/<key>/<plan_id>/
  verify/<key>/rerender[_<plan_id>]/          drafting mode: the built IFC rendered back by code/renderer
  summary/<key>.json                          stages run or reused, mode, tier, scale, cost, seconds, outputs
  timing.jsonl                                one line per stage per sheet (below)

Resume. Each local stage (guard, build, verify) reads its input file and writes its output file; it is
skipped when the output exists and is newer than its input, unless the stage is in `force`. The model stages
resume on their stored replies, and a state file is rewritten only when its content changes, so a resumed
run does not invalidate the later stages.

Timing (timing.jsonl): {run, plan, stage, wall_s, api_s, local_s, cost_usd, n_calls, reused, time}. For a
model stage (the 'onecall' variant's single call counts as trace), api_s and cost_usd sum the calls made in this invocation (their raw files are newer than the
stage start; reused replies count 0 s) and local_s is the stage's share of the remaining time, recorded once
on the line with stage 'model_local'. For a local stage api_s = 0 and local_s = wall_s.

Variants (representation ablation): Params.variant selects 'default', 'polygon' (walls returned
as outlines) or 'onecall' (one call per sheet, l5/trace/onecall.py); both alternatives run with the guard off
(their guarded.json is the model state, contract.guard.mode 'off').

Inference layer (optional, Params.fit and Params.scale_estimate; both off by default, which is the pipeline of the
reported runs): after the guard and before guarded.json is written, the ink fit (l5.measure.fit, drafting mode only)
moves the record's walls onto the drawn bands, and then the scale estimate (l5.measure.scale_estimate) replaces a scale
the model read from the doors, or no scale, by the combined estimate. guarded.json is the state the build reads; its
contract records guard, fit and scale_estimate with their parameter SHA-1.

Scale stated by the user (optional, Params.stated_scale with SheetJob.stated_scale; off by default): before the guard,
the stated scale 1:N, converted with the raster's resolution (SheetJob.stated_resolution, else the one recorded in the
image file, else the geometry record's; a sheet with none of the three is refused), replaces the scale of every plan of
the record (l5.measure.stated_scale), so the guard, the fit, the build and the verification use it; the scale estimate is not
applied to that sheet. The verification report then names the source of the delivered scale (summary.delivered_scale)
and carries a warning when a scale bar read on the sheet differs from the stated scale by more than 2 %.

Wall convention (optional, Params.wall_convention with SheetJob.extra['wall_convention']; drafting mode only): how
the drawing prints a cut wall, stated by the user ('outlined', the default, or 'filled') or decided from the drawing
('auto'). Under 'filled' the guard and the fit measure the solid band without an outline stroke (l5.measure.wallconv);
the path taken is written to runs/<run>/wallconv/<key>.json. Without the option, and under 'outlined', every output
equals the default measurement.

Mode. 'drafting' (digital drawing in the renderer's convention), 'scan', or 'auto' (l5.measure.choose_mode on
the sheet and its first plan); the resolved mode drives both the guard and the verification. In drafting mode
the built IFC is rendered back at the sheet's tier and scale (given by the caller; when the scale is unknown,
the denominator is estimated from the plan scale and the sheet dpi, 300 dpi by default; when the tier is
unknown, tier0) and the rendered elements are verified against the input drawing.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .algorithms import dgca, dgwm
from .algorithms import scale_denominator as _scale_denominator
from .build import build_ifc
from .build.ifc_writer import params_sha1 as build_params_sha1
from .io import Sheet, load_sheet
from .measure import choose_mode, guard_state
from .measure import load_params as load_guard_params
from .model import Adapter
from .raster import write_pred
from .render import render_sheet
from .state import State, load_state, save_state
from .trace import load_params as load_trace_params
from .trace import run_sheet as run_model_stages
from .verify import load_params as load_verify_params
from .verify import verify, write_report

log = logging.getLogger("l5.pipeline")

MODEL_STAGES = ("detect", "trace", "refine")
LOCAL_STAGES = ("guard", "build", "verify")
ALL_STAGES = MODEL_STAGES + LOCAL_STAGES
STATE_ORDER = ("refine2", "refine1", "trace")
INCH_M = 0.0254


@dataclass
class Params:
    """Parameters of every stage: the trace params dict, and the guard, build and verify overrides (None =
    the module's params.json)."""
    trace: dict | None = None
    guard: dict | None = None
    build: dict | None = None
    verify: dict | None = None
    render_threads: int = 2
    guard_off: bool = False          # ablation: the guard stage copies its input unchanged (contract.guard.mode 'off')
    guard_always: bool = False       # ablation: the guard replaces every measurable wall (l5.measure.guard, always_replace)
    variant: str = "default"         # representation ablation: 'default', 'polygon' or 'onecall' (l5/trace/variants.json)
    fit: bool = False                # inference layer: ink fit after the guard (l5.measure.fit), drafting mode only
    fit_steps: tuple | None = None   # fit steps (None: the default steps of l5/measure/fit_params.json)
    fit_overrides: dict | None = None
    scale_estimate: bool = False     # inference layer: the combined scale estimate replaces a scale read from the doors
                                     # or no scale (l5.measure.scale_estimate.apply_to_state), after the fit
    scale_overrides: dict | None = None   # {cue: {name: value}} merged into scale_priors.json (sensitivity runs)
    wall_convention: str | None = None    # wall convention (l5.measure.wallconv): None = the outlined default;
                                          # 'outlined', 'filled' (stated for every sheet unless the job states one)
                                          # or 'auto' (decided per plan from the sheet and the IR); drafting mode only
    wallconv_overrides: dict | None = None   # {block: {name: value}} merged into wallconv_params.json (development)
    stated_scale: bool = False       # the command was given a scale stated by the user (--stated-scale or a manifest
                                     # column stated_scale): SheetJob.stated_scale replaces the delivered scale before
                                     # the guard (l5.measure.stated_scale) and the reports name the source of the scale

    def loaded(self) -> dict:
        tp = self.trace or load_trace_params(variant=self.variant)
        go = self.guard
        if self.guard_always:
            go = {**(go or {})}
            for m in ("scan", "drafting"):
                go[m] = {**(go.get(m) or {}), "always_replace": True}
        out = {"trace": tp, "guard": load_guard_params(overrides=go),
               "verify": load_verify_params(overrides=self.verify),
               "guard_off": self.guard_off or not tp.get("guard", True)}
        if self.fit:
            from .measure import fit as _fit
            out["fit"] = _fit.load_params(overrides=self.fit_overrides)
            out["fit_steps"] = tuple(self.fit_steps) if self.fit_steps is not None else None
        if self.scale_estimate:
            from .measure import scale_estimate as _se
            pr, sha = _se.load_priors(), _se.priors_sha1()
            if self.scale_overrides:
                import copy
                import hashlib
                pr = copy.deepcopy(pr)
                for cue, kv in self.scale_overrides.items():
                    if isinstance(kv, dict) and isinstance(pr.get(cue), dict):
                        pr[cue].update(kv)
                    else:
                        pr[cue] = kv
                sha = sha + ":" + hashlib.sha1(json.dumps(self.scale_overrides, sort_keys=True).encode()).hexdigest()
            out["scale_priors"] = dict(pr, _sha1=sha)
        if self.wall_convention is not None:
            from .measure import wallconv as _wc
            out["wallconv"] = _wc.load_params(overrides=self.wallconv_overrides)
            out["wall_convention"] = self.wall_convention
        if self.stated_scale:
            out["stated_scale"] = True
        return out


@dataclass
class SheetJob:
    """One manifest row: key, image path, and the optional tier, scale denominator and ground-truth dir
    (the last is used only by the scorers, never here). `scale` is the scale at which a drafting sheet's built model
    is rendered back for verification; `stated_scale` is the denominator N of a scale 1:N stated by the user, which
    becomes the delivered scale of the model, and `stated_resolution` the raster's resolution in dpi stated with it
    (both used only when Params.stated_scale is on)."""
    key: str
    image: str
    tier: str | None = None
    scale: int | None = None
    gt_dir: str | None = None
    extra: dict = field(default_factory=dict)
    stated_scale: float | None = None
    stated_resolution: float | None = None


# ------------------------------------------------------------------ helpers
def _fresh(out: Path, inp: Path | None) -> bool:
    """Output exists and is at least as new as its input."""
    return out.exists() and (inp is None or not inp.exists() or out.stat().st_mtime_ns >= inp.stat().st_mtime_ns)


def _timing(run_dir: Path, rec: dict) -> None:
    rec = dict(rec, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(run_dir / "timing.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def _new_calls(raw_dir: Path, since: float) -> dict:
    """Per model stage: seconds, cost and number of the calls whose raw files were written after `since`."""
    out = {s: {"api_s": 0.0, "cost_usd": 0.0, "n_calls": 0} for s in MODEL_STAGES}
    for p in raw_dir.glob("*.json") if raw_dir.exists() else []:
        if p.stat().st_mtime < since:
            continue
        stem = p.stem.split("_", 1)[1] if p.stem.startswith("p") and "_" in p.stem and p.stem[1].isdigit() else p.stem
        stage = "detect" if stem == "detect" else "trace" if stem in ("trace", "onecall") else "refine"
        d = json.loads(p.read_text())
        out[stage]["api_s"] += float(d.get("seconds") or 0)
        out[stage]["cost_usd"] += float(d.get("cost_usd") or 0)
        out[stage]["n_calls"] += len(d.get("calls") or [])
    return out


def latest_model_state(run_dir: Path, key: str) -> Path | None:
    for name in STATE_ORDER:
        p = run_dir / "state" / key / f"{name}.json"
        if p.exists():
            return p
    return None


def scale_denominator(plan, sheet: Sheet) -> int | None:
    """Drawing scale 1:N from the plan's px_per_m and the sheet dpi (300 when unknown)."""
    return _scale_denominator(plan, sheet)


def run_image_limit(run_dir: Path) -> int | None:
    """The adapter's image limit recorded in the run config (image_sizes.api_max_long_side), or None."""
    c = Path(run_dir) / "config.json"
    try:
        return (json.loads(c.read_text()).get("image_sizes") or {}).get("api_max_long_side") if c.exists() else None
    except Exception:
        return None


def run_api_image_limit(run_dir: Path) -> dict | None:
    """The adapter's whole image limit recorded in the run config (image_sizes.api_image_limit, --image-limit),
    or None (absent in every run made without the option)."""
    c = Path(run_dir) / "config.json"
    try:
        return (json.loads(c.read_text()).get("image_sizes") or {}).get("api_image_limit") if c.exists() else None
    except Exception:
        return None


def detect_labels(run_dir: Path, key: str, sheet: Sheet, trace_params: dict, limit: int | None = None) -> dict:
    """plan_id -> the detect stage's room labels in the sheet frame (empty when detect did not run). `limit`:
    the adapter's max_long_side the detect image was capped to (default: read from the run config); the whole image
    limit of the run config (image_sizes.api_image_limit), when recorded, lowers it as the detect stage did."""
    p = run_dir / "raw" / key / "detect.json"
    if not p.exists():
        return {}
    return labels_from_detect(p, sheet, trace_params, limit, run_dir)


def labels_from_detect(path: Path, sheet: Sheet, trace_params: dict, limit: int | None = None,
                       run_dir: Path | None = None) -> dict:
    """plan_id -> the room labels of a stored detect reply (detect.json) in the sheet frame. A reply that records
    no image size is read in the frame that the run config of `run_dir` implies (the detect parameters without it)."""
    from .trace import seeds_from_reply
    from .trace.detect import detect_long_side
    d = trace_params["detect"]
    reply = json.loads(Path(path).read_text())
    n = reply_detect_long_side(reply)      # the frame of the image the reply answered, when the reply records it
    if n is None:                          # a reply without image sizes: the frame the run config implies
        lim = limit if limit is not None else (run_image_limit(run_dir) if run_dir else None)
        n = detect_long_side(d, lim, sheet.size, run_api_image_limit(run_dir) if run_dir else None)
    f = float(n) / max(sheet.size)
    ds = f if (f < 1.0 or d.get("allow_enlarge", True)) else 1.0
    return {s.plan_id: s.labels for s in seeds_from_reply(reply.get("parsed"), ds)}


def reply_detect_long_side(reply: dict) -> int | None:
    """The long side of the detect image recorded in a stored detect reply (calls[-1].image_sizes[0], written by
    the adapter for every call), or None when the reply records no image size. The reply's own record is the frame
    its coordinates are in; the run config of a rebuild folder (pipeline-from-state) carries no image sizes, so
    reading the frame from the config there assumed the 2048 px default for every reading model."""
    calls = reply.get("calls") or []
    sizes = (calls[-1] or {}).get("image_sizes") if calls and isinstance(calls[-1], dict) else None
    if not sizes or not sizes[0]:
        return None
    return int(max(sizes[0]))


def resolve_mode(mode: str, sheet: Sheet, state: State, guard_params: dict) -> tuple[str, dict | None]:
    if mode != "auto":
        return mode, None
    plan = state.plans[0] if state.plans else None
    return choose_mode(sheet.gray, plan, guard_params, sheet.dpi)


# ------------------------------------------------------------------ local stages
def stage_guard(sheet: Sheet, src: Path, out: Path, mode: str, P: dict, run_dir: Path, key: str,
                off: bool = False, convention: str | None = None, stated_scale: float | None = None,
                stated_dpi: float | None = None) -> State:
    """Measurement stage: the stated scale (optional), the guard under the wall convention (optional), the ink fit
    and the scale estimate; writes guarded.json. `convention` is the wall convention stated for this sheet
    ('outlined', 'filled' or 'auto'; None = the run's Params.wall_convention)."""
    st = load_state(src)
    stated = stated_scale if P.get("stated_scale") else None
    if stated is not None:           # a scale stated by the user: the delivered scale from here on (before the guard)
        from .measure import stated_scale as _ss
        res = _ss.stated_resolution(stated_dpi, sheet.dpi, (st.sheet or {}).get("dpi"), pdf=sheet.page is not None,
                                    key=key)          # ResolutionMissing when the raster's resolution is unknown
        st = _ss.apply_to_state(st, stated, res)
    # DGWM (l5.algorithms.dgwm): stage 1 under the wall convention, then stage 2, the ink fit (drafting sheets only)
    g, crec = dgwm(st, sheet, mode, (convention or P["wall_convention"]) if P.get("wallconv") is not None else None,
                   P.get("fit") is not None, guard_params=P["guard"], fit_params=P.get("fit"),
                   fit_steps=P.get("fit_steps"), wallconv_params=P.get("wallconv"), guard_off=off,
                   input_name=src.name)
    if crec is not None:             # the wall convention taken for each plan
        (run_dir / "wallconv").mkdir(parents=True, exist_ok=True)
        (run_dir / "wallconv" / f"{key}.json").write_text(json.dumps(crec, indent=1))
    if P.get("scale_priors") is not None and stated is None:   # inference layer, step 2: the scale estimate
        from .measure.scale_estimate import apply_to_state
        g = apply_to_state(g, P["scale_priors"])
    if P.get("stated_scale"):
        from .measure.stated_scale import contract_record
        g.contract = dict(g.contract, scale_stated=contract_record(g, stated, P.get("scale_priors") is not None))
    save_state(g, out)
    write_pred(g, sheet.gray, run_dir / "pred" / key / "guarded")
    return g


def stage_build(src: Path, ifc_dir: Path, overrides: dict | None):
    return build_ifc(load_state(src), ifc_dir / "model.ifc", overrides)


def _render_back(ifc: Path, idx: int, tier: str, scale: int | None, out_dir: Path, threads: int,
                 reuse: Path | None = None) -> dict:
    """The built model drawn back onto a sheet for verification; built railings (IfcRailing) are drawn as
    below-cut footprint outlines, as the benchmark draws walls below the plan cut. `reuse`: the map.json
    of an earlier render-back of the same model, whose sheet frame (scale, rotation, origin) is kept (renderer
    --reuse), so that every element other than the railings comes back at the same pixel coordinates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = ["--reuse", str(reuse)] if reuse else []
    return render_sheet(ifc, idx, tier, scale, out_dir, threads=threads, extra_args=extra, draw_railings=True)


def delivered_scale_of(plan, state: State, sheet: Sheet | None = None) -> dict:
    """The delivered scale of a plan and its source for the verification report (l5.measure.stated_scale). A stated
    scale carries its own resolution; 1:N of any other scale is printed at the recorded resolution, else 300 dpi."""
    from .measure import stated_scale as _ss
    return _ss.delivered_scale(plan, _ss.display_dpi(getattr(sheet, "dpi", None), (state.sheet or {}).get("dpi")))


def stage_verify(sheet: Sheet, src: Path, job: SheetJob, mode: str, P: dict, run_dir: Path, ifc_dir: Path,
                 labels: dict, threads: int) -> list[dict]:
    """Verify every plan of the state with DGCA (l5.algorithms.dgca); return per plan {plan_id, report path,
    rendered_back summary}. Reports in verify/<key>/ (plan 0) and verify/<key>/<plan_id>/; drafting mode renders
    the built model back into verify/<key>/rerender[_<plan_id>]/ at the job's tier and scale."""
    return dgca(src, sheet, ifc_dir / "model.ifc", run_dir / "verify" / job.key, mode, job.tier, job.scale,
                verify_params=P["verify"], labels=labels, threads=threads)


# ------------------------------------------------------------------ the sheet
def run_sheet(sheet_path: str | Path, run_dir: str | Path, key: str, adapter: Adapter | None, stages,
              params: Params | None = None, mode: str = "auto", job: SheetJob | None = None,
              state_file: str | Path | None = None, force: set[str] | None = None, render: bool = True) -> dict:
    """Run the requested stages on one sheet and return its summary (also written to summary/<key>.json).

    `adapter` is needed only for the model stages. `state_file` replaces the model stages: the local stages
    start from that geometry-v1 state (pipeline-from-state). Raises l5.model.CapReached from the model stages.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stages = set(stages)
    force = set(force or ())
    params = params or Params()
    P = params.loaded()
    job = job or SheetJob(key, str(sheet_path))
    summary: dict = {"key": key, "image": str(sheet_path), "stages": {}, "cost_usd": 0.0}

    src = Path(state_file) if state_file else None
    if src is None and stages & set(MODEL_STAGES):
        if adapter is None:
            raise ValueError("the model stages need an adapter")
        t0 = time.time()
        ms = run_model_stages(sheet_path, key, run_dir, adapter, stages & set(MODEL_STAGES), P["trace"],
                              render=render, run=run_dir.name)
        wall = time.time() - t0
        calls = _new_calls(run_dir / "raw" / key, t0 - 1.0)
        api = sum(c["api_s"] for c in calls.values())
        for s in MODEL_STAGES:
            if s in stages:
                _timing(run_dir, {"run": run_dir.name, "plan": key, "stage": s, "wall_s": None,
                                  "api_s": round(calls[s]["api_s"], 2), "local_s": None,
                                  "cost_usd": calls[s]["cost_usd"], "n_calls": calls[s]["n_calls"],
                                  "reused": calls[s]["n_calls"] == 0})
        _timing(run_dir, {"run": run_dir.name, "plan": key, "stage": "model_local", "wall_s": round(wall, 2),
                          "api_s": round(api, 2), "local_s": round(max(0.0, wall - api), 2), "cost_usd": 0.0,
                          "n_calls": 0, "reused": False})
        summary["cost_usd"] += sum(c["cost_usd"] for c in calls.values())
        summary["stages"]["model"] = {"states": ms["states"], "n_plans": ms["n_plans"], "wall_s": round(wall, 2),
                                      "api_s": round(api, 2)}
    if not stages & set(LOCAL_STAGES):
        return _write_summary(run_dir, key, summary)
    src = src or latest_model_state(run_dir, key)
    guarded = run_dir / "state" / key / "guarded.json"
    if src is None and not guarded.exists():
        log.info("%s %s: no state to continue from", run_dir.name, key)
        return _write_summary(run_dir, key, summary)

    sheet = load_sheet(sheet_path)
    base = load_state(src) if src is not None else load_state(guarded)
    mode, auto = resolve_mode(mode, sheet, base, P["guard"])
    summary.update(mode=mode, mode_evidence=auto, input_state=str(src) if src else None, tier=job.tier, scale=job.scale)
    if P.get("stated_scale"):        # written only in a run with a scale stated by the user (other summaries unchanged)
        summary["stated_scale"], summary["stated_resolution"] = job.stated_scale, job.stated_resolution

    def step(name: str, out: Path, inp: Path | None, fn):
        if name not in stages:
            return None
        if name not in force and _fresh(out, inp):
            summary["stages"][name] = {"reused": True}
            _timing(run_dir, {"run": run_dir.name, "plan": key, "stage": name, "wall_s": 0.0, "api_s": 0.0,
                              "local_s": 0.0, "cost_usd": 0.0, "n_calls": 0, "reused": True})
            return None
        t0 = time.time()
        res = fn()
        sec = time.time() - t0
        summary["stages"][name] = {"reused": False, "seconds": round(sec, 2)}
        _timing(run_dir, {"run": run_dir.name, "plan": key, "stage": name, "wall_s": round(sec, 2), "api_s": 0.0,
                          "local_s": round(sec, 2), "cost_usd": 0.0, "n_calls": 0, "reused": False})
        return res

    if src is not None:
        step("guard", guarded, src, lambda: stage_guard(sheet, src, guarded, mode, P, run_dir, key,
                                                                P["guard_off"], (job.extra or {}).get("wall_convention"),
                                                                job.stated_scale, job.stated_resolution))
    if not guarded.exists():
        return _write_summary(run_dir, key, summary)
    ifc_dir = run_dir / "ifc" / key
    res = step("build", ifc_dir / "model.ifc", guarded, lambda: stage_build(guarded, ifc_dir, params.build))
    if res is not None:
        summary["stages"]["build"].update(counts=[p.get("counts") for p in res.report.get("plans", [])])
    if not (ifc_dir / "model.ifc").exists() and mode == "drafting":
        return _write_summary(run_dir, key, summary)
    labels = detect_labels(run_dir, key, sheet, P["trace"])
    vin = ifc_dir / "model.ifc" if mode == "drafting" else guarded
    vres = step("verify", run_dir / "verify" / key / "report.json", vin,
                lambda: stage_verify(sheet, guarded, job, mode, P, run_dir, ifc_dir, labels, params.render_threads))
    if vres is not None:
        summary["stages"]["verify"].update(plans=vres)
    summary["outputs"] = {"guarded": str(guarded), "ifc": str(ifc_dir / "model.ifc"),
                          "build_json": str(ifc_dir / "build.json"),
                          "report": str(run_dir / "verify" / key / "report.json")}
    summary["params_sha1"] = {"guard": P["guard"]["_sha1"], "build": build_params_sha1(),
                              "verify": P["verify"]["_sha1"]}
    return _write_summary(run_dir, key, summary)


def _write_summary(run_dir: Path, key: str, summary: dict) -> dict:
    p = run_dir / "summary" / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, indent=1, default=str))
    return summary
