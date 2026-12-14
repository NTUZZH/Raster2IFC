"""Command line of the l5 package.

  python cli.py run   --manifest <tsv> --run <name> [--stages detect,trace,refine,guard,build,verify]
                      [--mode auto|drafting|scan] [--tier tier0|tier1] [--scale N] [--workers 2] [--cap 3.0]
                      [--arm openai|anthropic|local|gemini|deepseek] [--model ID] [--base-url URL] [--dry]
                      [--no-render] [--max-long-side N] [--send-reasoning] [--pad-square]
                      (local, gemini and deepseek arms) [--extra-body JSON] (gemini and deepseek arms) [--local-thinking default|on|off] [--context-len N]
                      [--local-temperature T]
                      (local arm only)
                      [--force guard,build,verify] [--variant default|polygon|onecall] [--stated-scale N [--stated-resolution D]]
  python cli.py dry   --manifest <tsv> --run <name> [--variant default|polygon|onecall]
  python cli.py pipeline-from-state --state-file <state.json> --run <name> --key <key> [--image <sheet>]
                      [--stages guard,build,verify] [--mode ...] [--tier ...] [--scale N] [--force ...]
                      [--guard default|off|always] [--fit [--fit-steps recentre,thickness,pool]] [--scale-estimate]
                      [--param-overrides <overrides.json>] [--stated-scale N [--stated-resolution D]]
                      [--wall-convention outlined|filled|auto|manifest]
  python cli.py pipeline-from-state --source-run <run> [--source-state refine2] --manifest <tsv> --run <name>
                      [--plans <ids.txt>] [--guard default|off|always] [--workers N] [--mode ...] ...
                      (batch: every manifest plan from <runs-root>/<source-run>/state/<plan_id>/<state>.json;
                      only that state file is read from the source run)
  python cli.py verify --manifest <tsv> --run <name> [--mode ...] [--tier ...] [--scale N]
  python cli.py reverify --run <name> [--manifest <tsv>] [--workers N] [--rerender <previous folder name>]
  python cli.py score --manifest <tsv> --run <name> [--gt <gt root>] [--state refine2] [--out <prefix>]
                      [--ifc] [--verification]
  python cli.py build (--run <name> [--state refine2] | --state-file <state.json> [--out <model.ifc>])
                      [--params <overrides.json>]
  python cli.py dgwm  --state-file <ir.json> --image <sheet> --out <measured.json> [--mode auto|drafting|scan]
                      [--wall-convention outlined|filled|auto] [--no-fit] [--stated-scale N [--stated-resolution D]]
                      (Algorithm 1, DGWM: thickness measurement and wall axis fitting; l5/algorithms.py)
  python cli.py dgca  --state-file <measured.json> --image <sheet> --ifc <model.ifc> --out <dir>
                      [--mode auto|drafting|scan] [--tier tier0|tier1] [--scale N] [--detect <detect.json>]
                      (Algorithm 2, DGCA: consistency audit of the IFC model against the drawing; l5/algorithms.py)

Manifest: tab-separated, one row per sheet. Either two columns without a header ("<plan_id>\t<image path>",
the Stage 0 format) or a header line "plan_id\timage\ttier\tscale\tgt_dir" whose last three columns may be
empty. Blank lines and lines starting with # are skipped. tier and scale (the denominator N of 1:N) describe a
rendered sheet and are used to render the built IFC back in drafting mode; gt_dir (a folder with label.png,
rooms.json, openings.json, map.json, state.json) is read only by `score`. An optional column stated_scale (N or
1:N) gives the scale stated by the user for that sheet (`run`, `pipeline-from-state`; it overrides --stated-scale,
an empty cell leaves the sheet without one): the built model uses it as its scale (l5/measure/stated_scale.py). A
column stated_resolution (dots per inch) gives the raster's resolution with it (it overrides --stated-resolution).
A column convention (outlined, filled or auto) states the wall convention of each sheet for `pipeline-from-state
--wall-convention manifest` (l5/measure/wallconv.py).
Outputs under runs/<run>/ (l5.paths.RUNS_DIR unless --runs-root), laid out in l5/pipeline.py; `dry` writes
dry/<plan>/; `score` writes <out>.{json,csv,md} (default out = runs/<run>/scores_<state>) and, with --ifc /
--verification, <out>_ifc.json and <out>_verification.{json,md} plus <out>_verification_elements.csv.
Keys for the API are read from the environment by the provider SDK at the first call; set them in the
shell before `run` (never pass them on the command line).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from l5.paths import RUNS_DIR  # noqa: E402
from l5.measure.stated_scale import ResolutionMissing  # noqa: E402

MANIFEST_COLUMNS = ("plan_id", "image", "tier", "scale", "gt_dir")
COMPAT_ARM_NAMES = ("gemini", "deepseek")   # commercial arms served by OpenAICompatible (l5.model.COMPAT_ARMS)


def read_manifest_rows(path: str | Path) -> list[dict]:
    """Manifest rows as dicts with the keys of MANIFEST_COLUMNS (missing or empty cells are None; scale int)."""
    rows, header = [], None
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if header is None and cells[0] == "plan_id":
            header = cells
            continue
        names = header or list(MANIFEST_COLUMNS[:2])
        r = {k: None for k in MANIFEST_COLUMNS}
        r.update({k: (v or None) for k, v in zip(names, cells)})
        r["scale"] = int(float(r["scale"])) if r.get("scale") else None
        rows.append(r)
    return rows


def read_manifest(path: str | Path) -> list[tuple[str, str]]:
    """(plan_id, image) pairs of a manifest."""
    return [(r["plan_id"], r["image"]) for r in read_manifest_rows(path)]


def _logger(run_dir: Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("l5")
    lg.setLevel(logging.INFO)
    for h in list(lg.handlers):
        lg.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def _run_config(a, adapter, params: dict) -> dict:
    from l5 import __version__
    from l5.state import CANVAS_VERSION
    from l5.trace import prompt_hashes
    from l5.model import anthropic_thinking_spec
    from l5.trace.pipeline import reasoning
    v = getattr(a, "variant", "default")
    return {"run": a.run, "command": a.cmd, "manifest": str(Path(a.manifest).resolve()), "arm": a.arm,
            "model": adapter.model if adapter else None, "base_url": a.base_url, "stages": a.stages, "cap_usd": a.cap,
            "workers": a.workers, "variant": v,
            "pipeline_version": __version__ if v == "default" else f"{__version__}+{v}",
            "prompt_hashes": prompt_hashes(v), "reasoning": reasoning(params),
            "effort_by_arm": params.get("effort_by_arm"), "effort_override": params.get("effort_override"),
            "onecall": params.get("onecall"),
            "guard": params.get("guard", True),
            "max_output_tokens": {"detect": params["detect"]["max_output_tokens"],
                                  "trace": params["trace"]["max_output_tokens"],
                                  "focus": params["refine"]["focus_max_output_tokens"],
                                  "fix": params["refine"]["fix_max_output_tokens"]},
            "image_sizes": _image_sizes(adapter, params),
            "canvas_version": CANVAS_VERSION,
            "anthropic_thinking": (anthropic_thinking_spec(adapter.thinking)
                                   if adapter is not None and adapter.arm == "anthropic" else None),
            "local_options": (_local_options(adapter) if adapter is not None and adapter.arm == "local" else None),
            "compat_options": (_compat_options(adapter) if adapter is not None and adapter.arm in COMPAT_ARM_NAMES
                               else None)}



def _local_options(adapter) -> dict:
    """The local arm's request options for the run config; `temperature` is present only when it is set
    (--local-temperature), so a run without it resolves to the stored block (the server's default sampling)."""
    d = {"max_long_side": adapter.max_long_side, "send_reasoning": adapter.send_reasoning,
         "enable_thinking": adapter.enable_thinking, "context_len": adapter.context_len,
         "pad_square": adapter.pad_square}
    if getattr(adapter, "temperature", None) is not None:
        d["temperature"] = adapter.temperature
    return d


def _image_sizes(adapter, params: dict) -> dict:
    """The image-size block of the run config; `api_image_limit` (the adapter's whole image limit, l5.model.image_limit)
    is present only when the option is on (--image-limit), so a run without it resolves to the stored block."""
    d = {"detect_long_side": params["detect"]["long_side"], "trace_max_edge": params["trace"]["max_edge"],
         "api_max_long_side": adapter.max_long_side if adapter else None}
    lim = getattr(adapter, "image_limit", None) if adapter is not None else None
    if lim:
        d["api_image_limit"] = dict(lim)
    return d


def _compat_options(adapter) -> dict:
    """Endpoint, key variable name (never the key), image handling and thinking settings of a commercial
    OpenAI-compatible arm, for the run config. Thinking is the provider's default for the model, steered only by
    the reasoning word when send_reasoning is true (reasoning_effort; the config's `reasoning` block lists the
    words); extra_body lists any provider field added to every request."""
    return {"base_url": adapter.base_url, "key_env": adapter.key_env, "price_key": adapter.price_key,
            "max_long_side": adapter.max_long_side, "send_reasoning": adapter.send_reasoning,
            "pad_square": adapter.pad_square, "extra_body": adapter.extra_body or None,
            "thinking": _compat_thinking(adapter)}


def _compat_thinking(adapter) -> str:
    """The thinking setting of a compat arm in words: 'disabled' / 'enabled' when extra_body sets
    thinking.type (DeepSeek), else the provider default; plus whether the reasoning word goes out."""
    t = (adapter.extra_body or {}).get("thinking")
    t = t.get("type") if isinstance(t, dict) else None
    head = str(t) if t in ("disabled", "enabled") else "provider default"
    return head + (", reasoning_effort = the stage's reasoning word" if adapter.send_reasoning
                   else ", no reasoning_effort sent")


def _adapter_kw(a) -> dict:
    """Arm-specific adapter options from the command line: the Anthropic thinking mode and image limit; for the local arm the
    largest image side the server keeps in its own pixel frame (--max-long-side) and whether the reasoning word
    is sent (--send-reasoning), the thinking switch (--local-thinking) and the decoding temperature
    (--local-temperature). They reach the run config (api_max_long_side, local_options)."""
    if getattr(a, "image_limit", False) and a.arm != "anthropic":
        raise SystemExit("--image-limit is an option of the anthropic arm")
    if getattr(a, "local_temperature", None) is not None and a.arm != "local":
        raise SystemExit("--local-temperature is an option of the local arm")
    if a.arm == "anthropic":
        if getattr(a, "image_limit", False):
            from l5.model.image_limit import ANTHROPIC_IMAGE_LIMIT
            return {"thinking": a.thinking, "image_limit": dict(ANTHROPIC_IMAGE_LIMIT)}
        return {"thinking": a.thinking}
    if a.arm in COMPAT_ARM_NAMES:
        return {"max_long_side": getattr(a, "max_long_side", None),
                "send_reasoning": bool(getattr(a, "send_reasoning", False)),
                "pad_square": bool(getattr(a, "pad_square", False)),
                "extra_body": json.loads(getattr(a, "extra_body", None) or "{}")}
    if a.arm == "local":
        th = getattr(a, "local_thinking", "default")
        kw = {"max_long_side": getattr(a, "max_long_side", None),
              "send_reasoning": bool(getattr(a, "send_reasoning", False)),
              "enable_thinking": None if th == "default" else th == "on",
              "context_len": getattr(a, "context_len", None),
              "pad_square": bool(getattr(a, "pad_square", False))}
        if getattr(a, "local_temperature", None) is not None:
            kw["temperature"] = a.local_temperature
        return kw
    return {}


def _local_config(a) -> dict:
    """Guard, build and verify parameter hashes and the pipeline options of a run (the scale stated by the user
    only when the command has one, so the configs of the other runs are unchanged)."""
    from l5.build.ifc_writer import params_sha1 as build_sha1
    from l5.measure import load_params as gp
    from l5.verify import load_params as vp
    out = {"mode": getattr(a, "mode", None), "tier": getattr(a, "tier", None), "scale": getattr(a, "scale", None),
           "guard_params_sha1": gp()["_sha1"], "build_params_sha1": build_sha1(),
           "verify_thresholds_sha1": vp()["_sha1"]}
    if _stated_on(a):
        out.update(stated_scale=getattr(a, "stated_scale", None),
                   stated_scale_column=bool(getattr(a, "stated_scale_column", False)),
                   stated_resolution=getattr(a, "stated_resolution", None),
                   stated_resolution_column=bool(getattr(a, "stated_resolution_column", False)))
    return out


def stated_scale_arg(value: str) -> float:
    """argparse type of --stated-scale: the denominator N of a scale 1:N, given as N or 1:N."""
    from l5.measure.stated_scale import parse_denominator
    try:
        return parse_denominator(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def stated_resolution_arg(value: str) -> float:
    """argparse type of --stated-resolution: the raster's resolution in dots per inch."""
    from l5.measure.stated_scale import parse_resolution
    try:
        return parse_resolution(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _stated_on(a) -> bool:
    """The command was given a scale stated by the user: --stated-scale, or a manifest column stated_scale."""
    return getattr(a, "stated_scale", None) is not None or bool(getattr(a, "stated_scale_column", False))


def _mark_stated_column(a, rows: list[dict]) -> None:
    """Record on the namespace whether the manifest has a stated_scale or a stated_resolution column (read by _stated_on
    and _local_config, also in the workers)."""
    a.stated_scale_column = any("stated_scale" in r for r in rows)
    a.stated_resolution_column = any("stated_resolution" in r for r in rows)


def _row_resolution(r: dict, a) -> float | None:
    """The raster's resolution stated by the user for a manifest row: its stated_resolution cell, else
    --stated-resolution, else None; it is used only together with a stated scale."""
    cell = r.get("stated_resolution")
    if cell:
        from l5.measure.stated_scale import parse_resolution
        try:
            v = parse_resolution(cell)
        except ValueError as e:
            raise SystemExit(f"manifest row {r['plan_id']}: {e}") from None
        if _row_stated(r, a) is None:
            raise SystemExit(f"manifest row {r['plan_id']}: stated_resolution is used only with a stated scale "
                             f"(a stated_scale cell or --stated-scale)")
        return v
    return getattr(a, "stated_resolution", None) if _row_stated(r, a) is not None else None


def _check_stated(a, rows: list[dict]) -> dict:
    """{plan_id: (stated scale, stated resolution)} of the rows, after the checks that stop the command before any
    build: a value that is not a scale or a resolution, and a resolution without a stated scale."""
    if getattr(a, "stated_resolution", None) is not None and getattr(a, "stated_scale", None) is None \
            and not any(r.get("stated_scale") for r in rows):
        raise SystemExit("--stated-resolution is used only with a stated scale (--stated-scale or a manifest column "
                         "stated_scale)")
    return {r["plan_id"]: (_row_stated(r, a), _row_resolution(r, a)) for r in rows}


def _row_stated(r: dict, a) -> float | None:
    """The scale stated by the user for a manifest row: its stated_scale cell, else --stated-scale, else None."""
    cell = r.get("stated_scale")
    if cell:
        from l5.measure.stated_scale import parse_denominator
        try:
            return parse_denominator(cell)
        except ValueError as e:
            raise SystemExit(f"manifest row {r['plan_id']}: {e}") from None
    return getattr(a, "stated_scale", None)


def _job(r: dict, a):
    from l5.pipeline import SheetJob
    return SheetJob(r["plan_id"], r["image"], r.get("tier") or a.tier, r.get("scale") or a.scale, r.get("gt_dir"),
                    stated_scale=_row_stated(r, a), stated_resolution=_row_resolution(r, a))


def _split(s: str | None) -> set[str]:
    return {x for x in (s or "").split(",") if x}


def _pipeline_jobs(a, rows: list[dict], adapter, lg) -> None:
    from l5.model import CapReached
    from l5.pipeline import Params, run_sheet
    from l5.trace import load_params
    v = getattr(a, "variant", "default")
    params = Params(trace=load_params(variant=v, arm=getattr(a, "arm", None)), render_threads=a.render_threads, variant=v,
                    stated_scale=_stated_on(a))
    stages, force = _split(a.stages), _split(getattr(a, "force", None))
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_sheet, r["image"], Path(a.runs_root) / a.run, r["plan_id"], adapter, stages, params,
                          a.mode, _job(r, a), None, force, not getattr(a, "no_render", False)): r["plan_id"]
                for r in rows}
        for f in cf.as_completed(futs):
            try:
                s = f.result()
                lg.info("%s %s done: %s", a.run, futs[f], {k: v for k, v in s.get("stages", {}).items()})
            except CapReached as e:
                lg.info("%s %s STOPPED by spend guard: %s", a.run, futs[f], e)
            except ResolutionMissing as e:
                lg.info("%s %s REFUSED: %s", a.run, futs[f], e)
            except Exception as e:  # one sheet's failure must not stop the others
                lg.exception("%s %s ERROR %s: %s", a.run, futs[f], type(e).__name__, e)


def cmd_run(a) -> int:
    from l5.model import Ledger, config_dump, make_adapter
    from l5.pipeline import MODEL_STAGES
    from l5.trace import load_params
    if a.dry:
        return cmd_dry(a)
    rows = read_manifest_rows(a.manifest)
    _mark_stated_column(a, rows)
    _check_stated(a, rows)           # a stated value that is not a scale or a resolution stops before anything is written
    run_dir = Path(a.runs_root) / a.run
    lg = _logger(run_dir)
    ledger = Ledger(run_dir / "cost_ledger.jsonl", a.cap)
    adapter = (make_adapter(a.arm, ledger=ledger, model=a.model, base_url=a.base_url, **_adapter_kw(a))
               if _split(a.stages) & set(MODEL_STAGES) else None)
    config_dump(run_dir, {**_run_config(a, adapter, load_params(variant=a.variant, arm=a.arm)), **_local_config(a)})
    _pipeline_jobs(a, rows, adapter, lg)
    lg.info("ledger total $%.4f", ledger.total)
    return 0


def cmd_verify(a) -> int:
    """The verification stage alone (forced) over the sheets of a manifest whose guard and build exist."""
    from l5.model import config_dump
    a.stages, a.force = "verify", "verify"
    run_dir = Path(a.runs_root) / a.run
    lg = _logger(run_dir)
    config_dump(run_dir, {"verify_command": {**_local_config(a), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}})
    _pipeline_jobs(a, read_manifest_rows(a.manifest), None, lg)
    return 0


def reverify_sheet(run_dir: str | Path, key: str, previous: str | None = None, threads: int = 1) -> dict:
    """Rebuild the verification report(s) of one sheet from its stored final state with the current verifier.

    Inputs, all read only: state/<key>/guarded.json (the final state), the sheet named by the stored report
    (or by the state), the stored report's mode, the detect reply's room labels (raw/<key>/detect.json) and,
    in drafting mode, the rendered-back drawing already in verify/<key>/rerender[_<plan_id>]/ (the built IFC
    is unchanged, so it is not rendered again). Output: verify/<key>[/<plan_id>]/report.json, overwritten;
    the first time, the stored report is kept as report_v1.json next to it. Nothing else is written (no
    report.png, no timing, no summary). No model call.

    With `previous` (the name of a folder runs/<run>/<previous>/ that holds the earlier verify/ tree, moved
    there by cmd_reverify --rerender): the stored report and the stored rendered-back drawing are read from
    <previous>/<key>/, the built IFC (ifc/<key>/model.ifc, read only) is rendered back again with the
    verification render-back (l5.pipeline._render_back: built railings drawn as below-cut outlines) at
    the tier, scale and sheet frame of the stored drawing (renderer --reuse of its map.json, so every other
    element keeps its pixel coordinates), into verify/<key>/rerender[_<plan_id>]/, and report.json and
    report.png are written to verify/<key>[/<plan_id>]/ as the pipeline's verify stage writes them. Nothing
    else is written (no timing, no summary). No model call."""
    import shutil
    from l5.io import load_sheet
    from l5.pipeline import _render_back, detect_labels
    from l5.state import load_state
    from l5.trace import load_params as load_trace_params
    from l5.verify import load_params as load_verify_params
    from l5.verify import verify, write_report
    from l5.verify.report import validate_report
    run_dir = Path(run_dir)
    src = run_dir / "state" / key / "guarded.json"
    if not src.exists():
        return {"key": key, "status": "no final state", "reports": 0}
    st = load_state(src)
    vroot = run_dir / previous / key if previous else run_dir / "verify" / key
    old0 = vroot / "report.json"
    stored = json.loads(old0.read_text()) if old0.exists() else {}
    summ = run_dir / "summary" / f"{key}.json"
    mode = stored.get("mode") or (json.loads(summ.read_text()).get("mode") if summ.exists() else None)
    if mode not in ("scan", "drafting"):
        return {"key": key, "status": "no stored mode", "reports": 0}
    sheet = load_sheet(stored.get("sheet_path") or st.sheet["path"])
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    tp = load_trace_params(variant=cfg.get("variant") or "default", arm=cfg.get("arm"))
    labels = detect_labels(run_dir, key, sheet, tp)
    P = load_verify_params()
    n, missing_rb, rendered = 0, 0, []
    for i, plan in enumerate(st.plans):
        vdir = run_dir / "verify" / key / ("" if i == 0 else plan.plan_id)
        rb = None
        if mode == "drafting":
            rname = "rerender" if i == 0 else f"rerender_{plan.plan_id}"
            rdir = run_dir / "verify" / key / rname
            if previous:
                pmap = run_dir / previous / key / rname / "map.json"
                ifc = run_dir / "ifc" / key / "model.ifc"
                if not (pmap.exists() and ifc.exists()):
                    missing_rb += 1
                    continue
                ps = json.loads(pmap.read_text())["sheet"]
                if int(ps.get("storey_index", i)) != i:
                    raise ValueError(f"{key}: stored drawing {rname} shows storey {ps.get('storey_index')}, not {i}")
                tier, scale = ps["style"], int(ps["scale_denominator"])
                t0 = time.time()
                info = _render_back(ifc, i, tier, scale, rdir, threads, reuse=pmap)
                rendered.append({"plan_id": plan.plan_id, "tier": tier, "scale": scale,
                                 "seconds": round(time.time() - t0, 2),
                                 "walls_below_cut": (info.get("stats") or {}).get("walls_below_cut")})
            elif not (rdir / "map.json").exists():
                missing_rb += 1
                continue
            rb = {"map": rdir / "map.json", "build_json": run_dir / "ifc" / key / "build.json"}
        kw = {}
        if "scale_stated" in (st.contract or {}):     # a run with a scale stated by the user: name the scale's source
            from l5.pipeline import delivered_scale_of
            kw["delivered_scale"] = delivered_scale_of(plan, st, sheet)
        rep = verify(st, sheet, mode, P, rb, plan_id=plan.plan_id, labels=labels.get(plan.plan_id),
                     geometry_path=src, **kw)
        validate_report(rep)
        if previous:
            write_report(rep, vdir, sheet.gray)
        else:
            out, bak = vdir / "report.json", vdir / "report_v1.json"
            if out.exists() and not bak.exists():
                shutil.copy2(out, bak)
            vdir.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        n += 1
    status = "ok" if not missing_rb else f"{missing_rb} plan(s) without a rendered-back drawing"
    return {"key": key, "status": status, "reports": n, "mode": mode, "thresholds_sha1": P["_sha1"],
            "rendered_back": rendered}


def cmd_reverify(a) -> int:
    """Offline re-verification of a run with the current verifier (reverify_sheet), no API key needed.

    --rerender NAME: the run's verify/ folder is first moved to runs/<run>/NAME/ (once; when NAME exists from an
    interrupted pass it is kept and verify/ is rebuilt from it), then every sheet's built IFC is rendered back
    again and verified (reverify_sheet with previous=NAME); a log line per sheet goes to
    runs/<run>/reverify_<NAME>.jsonl."""
    run_dir = Path(a.runs_root) / a.run
    prev = getattr(a, "rerender", None)
    if prev:
        if prev in ("verify", "state", "ifc", "raw", "pred", "summary") or "/" in prev:
            raise SystemExit(f"--rerender {prev!r}: not a folder name for the previous verify tree")
        if not (run_dir / prev).exists():
            if not (run_dir / "verify").is_dir():
                raise SystemExit(f"{run_dir}: no verify/ folder to move to {prev}/")
            (run_dir / "verify").rename(run_dir / prev)
        (run_dir / "verify").mkdir(exist_ok=True)
    if a.manifest:
        ids = [r["plan_id"] for r in read_manifest_rows(a.manifest)]
        keys = [k for k in ids if (run_dir / "state" / k).is_dir()]
        unknown = len(ids) - len(keys)
    else:
        keys = sorted(p.name for p in (run_dir / "state").iterdir() if p.is_dir()) if (run_dir / "state").exists() else []
        unknown = 0
    res = []
    t_start = time.time()
    log_path = run_dir / f"reverify_{prev}.jsonl" if prev else None
    with cf.ProcessPoolExecutor(max(1, a.workers)) as ex:
        futs = {ex.submit(reverify_sheet, run_dir, k, prev, getattr(a, "render_threads", 1)): k for k in keys}
        for f in cf.as_completed(futs):
            try:
                res.append(f.result())
            except Exception as e:  # one sheet's failure must not stop the others
                res.append({"key": futs[f], "status": f"error {type(e).__name__}: {e}", "reports": 0})
            if log_path is not None:
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(res[-1], default=str) + "\n")
    if prev:
        print(f"{a.run}: rendered back and verified in {time.time() - t_start:.0f} s with {a.workers} workers")
    done = [r for r in res if r["reports"]]
    print(f"{a.run}: {sum(r['reports'] for r in res)} reports re-verified on {len(done)} of {len(keys)} sheets"
          + (f" ({unknown} manifest plans without a state folder)" if unknown else ""))
    for r in sorted(res, key=lambda r: r["key"]):
        if r["status"] != "ok":
            print(f"  {r['key']}: {r['status']}")
    return 0 if len(done) == len(keys) else 1


def _from_state_params(a):
    from l5.pipeline import Params
    g = getattr(a, "guard", "default")
    steps = getattr(a, "fit_steps", None)
    ov = _param_overrides(a)
    return Params(render_threads=a.render_threads, guard_off=g == "off", guard_always=g == "always",
                  fit=bool(getattr(a, "fit", False)), fit_steps=_fit_steps(steps),
                  scale_estimate=bool(getattr(a, "scale_estimate", False)),
                  guard=ov.get("guard"), fit_overrides=ov.get("fit"), scale_overrides=ov.get("scale_priors"),
                  wall_convention=_wall_convention(a), wallconv_overrides=ov.get("wallconv"),
                  stated_scale=_stated_on(a))


def _wall_convention(a) -> str | None:
    """--wall-convention: None without the option; 'manifest' states the convention per
    sheet from the manifest column 'convention' (each row must give outlined, filled or auto)."""
    v = getattr(a, "wall_convention", None)
    return None if v is None else ("auto" if v == "manifest" else v)


OVERRIDE_KEYS = ("guard", "fit", "scale_priors", "wallconv")


def _param_overrides(a) -> dict:
    """--param-overrides: a JSON file {"guard": {block: {name: value}}, "fit": {"fit": {name: value}},
    "scale_priors": {cue: {name: value}}} whose values replace those of l5/measure/params.json, fit_params.json
    and scale_priors.json for this run only (the files are not changed; config.json records the overrides and
    their SHA-1). Used by the threshold sensitivity sweep (runs/sensitivity.sh)."""
    path = getattr(a, "param_overrides", None)
    if not path:
        return {}
    ov = json.loads(Path(path).read_text())
    bad = set(ov) - set(OVERRIDE_KEYS)
    if bad:
        raise SystemExit(f"unknown override blocks {sorted(bad)}; choose from {', '.join(OVERRIDE_KEYS)}")
    return ov


def _override_config(a) -> dict:
    """The overrides of --param-overrides and the SHA-1 of their canonical JSON (empty without the option)."""
    import hashlib
    ov = _param_overrides(a)
    if not ov:
        return {}
    return {"param_overrides": ov, "param_overrides_file": str(Path(a.param_overrides).resolve()),
            "param_overrides_sha1": hashlib.sha1(json.dumps(ov, sort_keys=True).encode()).hexdigest()}


def _fit_steps(steps: str | None):
    """The fit steps of --fit-steps in the module's order (None: the parameter file's default steps)."""
    if not steps:
        return None
    from l5.measure.fit import STEPS
    bad = _split(steps) - set(STEPS)
    if bad:
        raise SystemExit(f"unknown fit steps {sorted(bad)}; choose from {', '.join(STEPS)}")
    return tuple(s for s in STEPS if s in _split(steps))


def _layer_config(a) -> dict:
    """Flags and parameter-file SHA-1 of the optional inference layer of pipeline-from-state."""
    from l5.measure import fit as F
    from l5.measure import scale_estimate as SE
    on_fit, on_scale = bool(getattr(a, "fit", False)), bool(getattr(a, "scale_estimate", False))
    steps = getattr(a, "fit_steps", None)
    return {"fit": on_fit,
            "fit_steps": (list(_fit_steps(steps)) if steps else
                          [s for s in F.STEPS if F.load_params()["fit"]["steps"].get(s)]) if on_fit else [],
            "fit_params_sha1": F.load_params()["_sha1"] if on_fit else None,
            "scale_estimate": on_scale, "scale_replace_bases": list(SE.REPLACE_BASES) if on_scale else [],
            "scale_priors_sha1": SE.priors_sha1() if on_scale else None,
            **_wallconv_config(a)}


def _wallconv_config(a) -> dict:
    """Written only with --wall-convention, so configs without it are unchanged."""
    v = getattr(a, "wall_convention", None)
    if v is None:
        return {}
    from l5.measure import wallconv as WC
    return {"wall_convention": v, "wallconv_params_sha1": WC.load_params(overrides=_param_overrides(a).get("wallconv"))["_sha1"]}


def _from_state_one(run_dir: str, key: str, image: str, tier, scale, state_file: str, a,
                    convention: str | None = None, stated: float | None = None,
                    stated_dpi: float | None = None) -> dict:
    from l5.pipeline import SheetJob, run_sheet
    extra = {"wall_convention": convention} if convention else {}
    s = run_sheet(image, Path(run_dir), key, None, _split(a.stages), _from_state_params(a), a.mode,
                  SheetJob(key, image, tier, scale, extra=extra, stated_scale=stated, stated_resolution=stated_dpi),
                  state_file, _split(a.force))
    return {k: s.get(k) for k in ("key", "mode", "stages")}


def cmd_from_state(a) -> int:
    """Guard, build and verify from an existing geometry-v1 state (no model call): one state file, or a batch
    over a manifest from the stored states of a source run."""
    from l5.model import config_dump
    from l5.state import load_state
    run_dir = Path(a.runs_root) / a.run
    lg = _logger(run_dir)
    when = time.strftime("%Y-%m-%dT%H:%M:%S")
    if not a.source_run:
        if not (a.state_file and a.key):
            raise SystemExit("pipeline-from-state needs --state-file and --key, or --source-run and --manifest")
        _check_stated(a, [])
        image = a.image or load_state(a.state_file, validate=False).sheet["path"]
        config_dump(run_dir, {"pipeline_from_state": {**_local_config(a), "guard": a.guard, **_layer_config(a), **_override_config(a),
                                                      "state_file": str(Path(a.state_file).resolve()), "time": when}})
        try:
            one = _from_state_one(str(run_dir), a.key, image, a.tier, a.scale, a.state_file, a,
                                  stated=getattr(a, "stated_scale", None),
                                  stated_dpi=getattr(a, "stated_resolution", None))
        except ResolutionMissing as e:
            raise SystemExit(f"refused: {e}") from None
        print(json.dumps(one, default=str))
        return 0
    if not a.manifest:
        raise SystemExit("--source-run needs --manifest")
    src = Path(a.runs_root) / a.source_run
    if src.resolve() == run_dir.resolve():
        raise SystemExit("the source run and the new run must differ")
    rows = read_manifest_rows(a.manifest)
    if a.plans:
        keep = {ln.strip() for ln in Path(a.plans).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
        rows = [r for r in rows if r["plan_id"] in keep]
    _mark_stated_column(a, rows)
    stated = _check_stated(a, rows)          # a cell that is not a scale or a resolution stops before any build
    jobs, absent = [], []
    for r in rows:
        sf = src / "state" / r["plan_id"] / f"{a.source_state}.json"
        (jobs if sf.exists() else absent).append((r, sf))
    config_dump(run_dir, {"pipeline_from_state": {**_local_config(a), "guard": a.guard, **_layer_config(a), **_override_config(a),
                                                  "source_run": a.source_run, "source_run_dir": str(src.resolve()),
                                                  "source_state": a.source_state,
                                                  "manifest": str(Path(a.manifest).resolve()),
                                                  "plans_file": str(Path(a.plans).resolve()) if a.plans else None,
                                                  "plans": len(jobs), "plans_without_state": [r["plan_id"] for r, _ in absent],
                                                  "time": when}})
    done = 0
    with cf.ProcessPoolExecutor(max(1, a.workers)) as ex:
        if getattr(a, "wall_convention", None) == "manifest":    # stated per sheet
            bad = [r["plan_id"] for r, _ in jobs if r.get("convention") not in ("outlined", "filled", "auto")]
            if bad:
                raise SystemExit(f"--wall-convention manifest: {len(bad)} rows without a convention, e.g. {bad[:3]}")
        futs = {ex.submit(_from_state_one, str(run_dir), r["plan_id"], r["image"], r.get("tier") or a.tier,
                          r.get("scale") or a.scale, str(sf), a,
                          r.get("convention") if getattr(a, "wall_convention", None) == "manifest" else None,
                          *stated[r["plan_id"]]):
                r["plan_id"] for r, sf in jobs}
        refused = 0
        for f in cf.as_completed(futs):
            try:
                f.result()
                done += 1
            except ResolutionMissing as e:     # a stated scale without a known resolution: this sheet is not built
                refused += 1
                lg.info("%s %s REFUSED: %s", a.run, futs[f], e)
                print(f"refused: {e}")
            except Exception as e:  # one sheet's failure must not stop the others
                lg.exception("%s %s ERROR %s: %s", a.run, futs[f], type(e).__name__, e)
    print(f"{a.run}: {done} of {len(jobs)} plans built from {a.source_run}/{a.source_state}"
          + (f"; {len(absent)} manifest plans without that state" if absent else "")
          + (f"; {refused} refused for want of a resolution" if refused else ""))
    return 0 if done == len(jobs) else 1


def cmd_dry(a) -> int:
    from l5.model import config_dump, make_adapter
    from l5.trace import dry_sheet, load_params
    run_dir = Path(a.runs_root) / a.run
    _logger(run_dir)
    params = load_params(variant=a.variant, arm=a.arm)
    adapter = (make_adapter(a.arm, model=a.model, base_url=a.base_url, **_adapter_kw(a))
               if a.arm != "local" or a.base_url else None)
    if adapter is not None:
        config_dump(run_dir, dict(_run_config(a, adapter, params), dry=True))
    for pid, img in read_manifest(a.manifest):
        dry_sheet(img, pid, run_dir / "dry" / pid, params, adapter)
    return 0


def _gt_dir(r: dict, a) -> Path:
    if r.get("gt_dir"):
        return Path(r["gt_dir"])
    if a.gt:
        return Path(a.gt) / r["plan_id"]
    raise SystemExit(f"no ground truth for {r['plan_id']}: give --gt or a gt_dir column")


def score_ifc_rows(rows: list[dict], run_dir: Path, a) -> dict:
    """score_ifc of runs/<run>/ifc/<key>/model.ifc against <gt_dir>/map.json (ground-truth state reused
    from <gt_dir>/state.json when present)."""
    from l5.eval.ifc_level import score_ifc
    from l5.state import load_state
    out = {}
    for r in rows:
        g, ifc = _gt_dir(r, a), run_dir / "ifc" / r["plan_id"] / "model.ifc"
        if not ifc.exists():
            out[r["plan_id"]] = None
            continue
        gst = load_state(g / "state.json", validate=False) if (g / "state.json").exists() else None
        s = score_ifc(ifc, g / "map.json", gt_state=gst)
        s.pop("per_element", None)
        out[r["plan_id"]] = s
    return out


def cmd_score(a) -> int:
    from l5.eval.canvas_scores import score_pairs, write_report
    from l5.model import config_dump
    run_dir = Path(a.runs_root) / a.run
    rows = read_manifest_rows(a.manifest)
    summary, prow = score_pairs([(r["plan_id"], _gt_dir(r, a), run_dir / "pred" / r["plan_id"] / a.state)
                                 for r in rows])
    out = Path(a.out) if a.out else run_dir / f"scores_{a.state}"
    write_report(summary, prow, out, title=f"Canvas scores, run {a.run}, state {a.state}")
    done = {"canvas": str(out)}
    print(Path(f"{out}.md").read_text())
    if a.ifc:
        res = score_ifc_rows(rows, run_dir, a)
        Path(f"{out}_ifc.json").write_text(json.dumps(res, indent=1, default=str))
        done["ifc"] = f"{out}_ifc.json"
        for k, s in res.items():
            print(k, "IFC:", None if s is None else {"walls_recall": s["walls"].get("recall"),
                                                     "placement": s["walls"].get("placement_share"),
                                                     "fully_correct": s["fully_correct"]})
    if a.verification:
        from l5.eval.verification import score_verification, write_outputs
        reps, gts = [], []
        for r in rows:
            rp = run_dir / "verify" / r["plan_id"] / "report.json"
            g = _gt_dir(r, a)
            if rp.exists():
                reps.append(rp)
                gts.append(g / "state.json" if (g / "state.json").exists() else g)
        res = score_verification(reps, gts)
        write_outputs(res, f"{out}_verification", title=f"Verification, run {a.run}")
        done["verification"] = f"{out}_verification"
    config_dump(run_dir, {f"score_{a.state}": {"gt_root": str(Path(a.gt).resolve()) if a.gt else None,
                                               "manifest": str(a.manifest), "out": done,
                                               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}})
    return 0


def cmd_build(a) -> int:
    """State(s) in the sheet frame -> IFC4.  With --state-file: one state to --out.  With --run: every
    runs/<run>/state/<plan>/<state>.json to runs/<run>/ifc/<plan>/model.ifc (and build.json next to it)."""
    from l5.build import build_ifc
    from l5.build.ifc_writer import params_sha1
    from l5.model import config_dump
    from l5.state import load_state
    params = json.loads(Path(a.params).read_text()) if a.params else None
    if a.state_file:
        res = build_ifc(load_state(a.state_file), a.out or Path(a.state_file).with_suffix(".ifc"), params)
        for pr in res.report["plans"]:
            print(json.dumps({"plan": pr["plan_id"], "ifc": res.ifc_path, **pr["counts"]}))
        return 0
    run_dir = Path(a.runs_root) / a.run
    lg = _logger(run_dir)
    n = 0
    for sp in sorted((run_dir / "state").glob(f"*/{a.state}.json")):
        pid = sp.parent.name
        try:
            res = build_ifc(load_state(sp), run_dir / "ifc" / pid / "model.ifc", params)
            c = res.report["plans"][0]["counts"] if res.report["plans"] else {}
            lg.info("%s %s build walls %s->%s unhosted %s", a.run, pid, c.get("walls_in"), c.get("walls_out"),
                    c.get("unhosted"))
            n += 1
        except Exception as e:  # one sheet's failure must not stop the others
            lg.exception("%s %s BUILD ERROR %s: %s", a.run, pid, type(e).__name__, e)
    config_dump(run_dir, {f"build_{a.state}": {"params_sha1": params_sha1(), "overrides": params, "built": n,
                                               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}})
    return 0


def _pipeline_args(p, model: bool = True) -> None:
    p.add_argument("--mode", choices=("auto", "drafting", "scan"), default="auto")
    p.add_argument("--tier", choices=("tier0", "tier1"), default=None, help="default tier of rendered sheets")
    p.add_argument("--scale", type=int, default=None,
                   help="default scale denominator N of 1:N of a rendered sheet, used only to draw a drafting sheet's "
                        "built model back for verification (the built model's scale is unchanged; see --stated-scale)")
    p.add_argument("--force", default="", help="comma list of local stages to recompute even when up to date")
    p.add_argument("--render-threads", type=int, default=2)
    p.add_argument("--runs-root", default=str(RUNS_DIR))


def _stated_scale_option(p) -> None:
    p.add_argument("--stated-scale", type=stated_scale_arg, default=None, metavar="N",
                   help="scale stated by the user, as the denominator N of 1:N (100 or 1:100), for every sheet of the "
                        "command; a manifest column stated_scale gives one value per sheet. The built model uses it "
                        "as its scale in place of the scale bar or the estimated scale, converted to pixels per metre "
                        "with the raster's resolution (--stated-resolution, else the one recorded in the image file, "
                        "else the geometry record's; a sheet with none is refused); the report warns when a scale bar "
                        "on the sheet differs from it by more than 2 %%. The option --scale only sets the scale at "
                        "which a drafting sheet's built model is drawn back for verification")
    p.add_argument("--stated-resolution", type=stated_resolution_arg, default=None, metavar="D",
                   help="resolution of the raster in dots per inch, stated by the user with a stated scale (for "
                        "example the scanner setting); a manifest column stated_resolution gives one value per sheet. "
                        "It is used in place of the resolution recorded in the image file, and the report warns when "
                        "the two differ by more than 1 %%")


def cmd_dgwm(a) -> int:
    """DGWM (Algorithm 1) on one drawing: the IR's walls measured on their drawn bands (l5.algorithms.dgwm)."""
    from l5.algorithms import dgwm
    from l5.io import load_sheet
    from l5.measure import load_params as gp
    from l5.pipeline import resolve_mode
    from l5.raster import write_pred
    from l5.state import load_state, save_state
    sheet = load_sheet(a.image)
    st = load_state(a.state_file)
    if a.stated_scale is not None:
        from l5.measure import stated_scale as ss
        res = ss.stated_resolution(a.stated_resolution, sheet.dpi, (st.sheet or {}).get("dpi"),
                                   pdf=sheet.page is not None, key=Path(a.state_file).stem)
        st = ss.apply_to_state(st, a.stated_scale, res)
    G = gp()
    mode, _ = resolve_mode(a.mode, sheet, st, G)
    g, rec = dgwm(st, sheet, mode, a.wall_convention, not a.no_fit, guard_params=G, input_name=Path(a.state_file).name)
    out = Path(a.out)
    save_state(g, out)
    if rec is not None:
        out.with_name(out.stem + "_wallconv.json").write_text(json.dumps(rec, indent=1))
    if a.pred:
        write_pred(g, sheet.gray, Path(a.pred))
    walls = [w for p in g.plans for w in p.walls]
    paths: dict = {}
    for w in walls:
        k = (w.guard or {}).get("path", "none")
        paths[k] = paths.get(k, 0) + 1
    print(json.dumps({"out": str(out), "mode": mode, "plans": len(g.plans), "walls": len(walls),
                      "measurement_paths": paths, "wall_convention": (rec or {}).get("plans")}, default=str))
    return 0


def cmd_dgca(a) -> int:
    """DGCA (Algorithm 2) on one drawing: the IFC model audited against the drawing (l5.algorithms.dgca)."""
    from l5.algorithms import dgca
    from l5.io import load_sheet
    from l5.measure import load_params as gp
    from l5.pipeline import resolve_mode
    from l5.state import load_state
    sheet = load_sheet(a.image)
    mode, _ = resolve_mode(a.mode, sheet, load_state(a.state_file), gp())
    labels = None
    if a.detect:                     # room labels read from the drawing by the interpreter's detect step
        from l5.pipeline import labels_from_detect
        from l5.trace import load_params as tp
        d = Path(a.detect)
        labels = labels_from_detect(d, sheet, tp(), run_dir=d.parents[2] if len(d.parents) > 2 else None)
    out = dgca(a.state_file, sheet, a.ifc, a.out, mode, a.tier, a.scale, labels=labels, threads=a.render_threads)
    for r in out:
        print(json.dumps({"plan": r["plan_id"], "report": r["report"], "review_list_length": r["review_list_length"],
                          **r["counts"]}, default=str))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="l5")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dry"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--run", required=True)
        p.add_argument("--stages", default="detect,trace,refine,guard,build,verify")
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--cap", type=float, default=3.0, help="USD; no call once the run's ledger total reaches it")
        p.add_argument("--arm", choices=("openai", "anthropic", "local") + COMPAT_ARM_NAMES, default="openai")
        p.add_argument("--model", default=None, help="model id (default: the arm's model)")
        p.add_argument("--base-url", default=None, help="OpenAI-compatible server for --arm local (gemini and "
                                                         "deepseek default to the provider endpoint)")
        p.add_argument("--thinking", choices=("adaptive", "budget", "omit"), default="adaptive",
                       help="Anthropic arm: adaptive thinking (default), a fixed budget per reasoning word "
                            "(low 2000, medium 8000, high 16000; rejected by 5.x models), or no thinking field")
        p.add_argument("--image-limit", action="store_true",
                       help="anthropic arm: send every detect, trace and refine image at a scale that fits the "
                            "interface's whole image limit (2576 px long side and 4784 patches of 28 px, "
                            "l5/model/image_limit.py; the sent frame states the scale; recorded as "
                            "image_sizes.api_image_limit). Default off: the long side alone is capped (stored runs)")
        p.add_argument("--max-long-side", type=int, default=None,
                       help="local, gemini and deepseek arms: largest image side sent; trace and refine crops "
                            "are capped to it (recorded as api_max_long_side)")
        p.add_argument("--send-reasoning", action="store_true",
                       help="local, gemini and deepseek arms: send the stage's reasoning word as reasoning_effort")
        p.add_argument("--local-thinking", choices=("default", "on", "off"), default="default",
                       help="local arm: chat_template_kwargs.enable_thinking (default: not sent, template default)")
        p.add_argument("--context-len", type=int, default=None,
                       help="local arm: served context length; max_tokens is lowered to fit it (OpenAICompatible)")
        p.add_argument("--local-temperature", type=float, default=None,
                       help="local arm: temperature sent with every request (0: greedy decoding; recorded as "
                            "local_options.temperature). Default: not sent, the server's default sampling (stored runs)")
        p.add_argument("--pad-square", action="store_true",
                       help="local, gemini and deepseek arms: paste every image on a white max-long-side square "
                            "canvas (OpenAICompatible)")
        p.add_argument("--extra-body", default=None,
                       help="gemini and deepseek arms: JSON object of provider fields added to every request, e.g. "
                            "'{\"thinking\": {\"type\": \"disabled\"}}' (recorded as compat_options.extra_body)")
        p.add_argument("--dry", action="store_true", help="write every image and prompt, make no call")
        p.add_argument("--no-render", action="store_true")
        p.add_argument("--variant", choices=("default", "polygon", "onecall"), default="default",
                       help="output representation of the ablation (l5/trace/variants.json)")
        if name == "run":
            _stated_scale_option(p)
        _pipeline_args(p)
        p.set_defaults(func=cmd_run if name == "run" else cmd_dry)
    p = sub.add_parser("pipeline-from-state", help="guard, build and verify from an existing state file")
    p.add_argument("--state-file", default=None)
    p.add_argument("--run", required=True)
    p.add_argument("--key", default=None, help="sheet key (folder name inside the run)")
    p.add_argument("--source-run", default=None, help="batch: build every manifest plan from this run's stored state")
    p.add_argument("--source-state", default="refine2", help="batch: the state file name in the source run")
    p.add_argument("--manifest", default=None)
    p.add_argument("--plans", default=None, help="batch: file of plan ids (one per line) to keep from the manifest")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--guard", choices=("default", "off", "always"), default="default",
                   help="ablation: guard as configured, off (input copied), or replacing every measurable wall")
    p.add_argument("--image", default=None, help="the sheet (default: the state's sheet.path)")
    p.add_argument("--fit", action="store_true", help="inference layer: ink fit after the guard (drafting mode only)")
    p.add_argument("--fit-steps", default=None, help="comma list of fit steps (default: l5/measure/fit_params.json)")
    p.add_argument("--scale-estimate", action="store_true",
                   help="inference layer: the combined scale estimate replaces a scale read from the doors or none")
    p.add_argument("--param-overrides", default=None,
                   help="JSON file of parameter values used in place of the guard, fit and scale-prior files "
                        "for this run only: {guard: {block: {name: v}}, fit: {fit: {name: v}}, scale_priors: "
                        "{cue: {name: v}}}")
    p.add_argument("--stages", default="guard,build,verify")
    p.add_argument("--wall-convention", choices=("outlined", "filled", "auto", "manifest"), default=None,
                   help="how cut walls are drawn (l5/measure/wallconv.py; drafting mode only). "
                        "outlined = the default measurement; filled = solid bands, no stroke; auto = decided per plan "
                        "from the sheet and the IR (no decision: outlined); manifest = the manifest column "
                        "'convention' per sheet. Without the option nothing changes")
    _stated_scale_option(p)
    _pipeline_args(p)
    p.set_defaults(func=cmd_from_state)
    p = sub.add_parser("verify", help="re-run the verification stage of a run")
    p.add_argument("--manifest", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=2)
    _pipeline_args(p)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("reverify", help="rebuild every verification report of a run from its stored final state "
                                        "with the current verifier (no model call)")
    p.add_argument("--run", required=True)
    p.add_argument("--manifest", default=None, help="only the plans of this manifest (default: every state folder)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--runs-root", default=str(RUNS_DIR))
    p.add_argument("--rerender", default=None, metavar="NAME",
                   help="move verify/ to NAME/ and render every built IFC back again (built railings drawn as "
                        "below-cut outlines) at the stored tier and scale before verifying; writes report.png too")
    p.add_argument("--render-threads", type=int, default=1, help="threads per render-back (with --rerender)")
    p.set_defaults(func=cmd_reverify)
    p = sub.add_parser("score")
    p.add_argument("--manifest", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--gt", default=None, help="ground-truth root with <plan_id>/label.png, rooms.json, openings.json "
                                              "(rows with a gt_dir column use that folder)")
    p.add_argument("--state", default="refine2")
    p.add_argument("--out", default=None, help="output prefix (default runs/<run>/scores_<state>)")
    p.add_argument("--ifc", action="store_true", help="also score the built IFC against <gt_dir>/map.json")
    p.add_argument("--verification", action="store_true", help="also score the verification reports")
    p.add_argument("--runs-root", default=str(RUNS_DIR))
    p.set_defaults(func=cmd_score)
    p = sub.add_parser("build", help="geometry state(s) -> IFC4 (l5.build)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="build every runs/<run>/state/<plan>/<state>.json")
    g.add_argument("--state-file", help="build one state file")
    p.add_argument("--state", default="refine2", help="state name inside a run (default refine2)")
    p.add_argument("--out", default=None, help="output IFC for --state-file (default: next to the state)")
    p.add_argument("--params", default=None, help="JSON overrides of l5/build/params.json")
    p.add_argument("--runs-root", default=str(RUNS_DIR))
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("dgwm", help="DGWM (Algorithm 1): measure the walls of one IR on their drawn bands",
                       description="Drawing-Grounded Wall Metrology on one drawing: the thickness of every wall of the "
                                   "IR measured on its wall band under the stated drawing convention (stage 1) and, on "
                                   "a CAD-exported drawing, each wall axis fitted to its band (stage 2). Writes the "
                                   "measured IR (geometry-v1). The scale estimate and the IFC writer are not run; "
                                   "pipeline-from-state runs the whole chain.")
    p.add_argument("--state-file", required=True, help="the IR of the drawing (geometry-v1 JSON, sheet frame)")
    p.add_argument("--image", required=True, help="the drawing (raster image)")
    p.add_argument("--out", required=True, help="output path of the measured IR (JSON)")
    p.add_argument("--mode", choices=("auto", "drafting", "scan"), default="auto",
                   help="drafting = CAD-exported drawing, scan = scanned plan (default: decided from the drawing)")
    p.add_argument("--wall-convention", choices=("outlined", "filled", "auto"), default=None,
                   help="how the drawing prints a cut wall (drafting mode): outlined (the default path) or filled "
                        "(solid band); auto = decided per plan from the drawing")
    p.add_argument("--no-fit", action="store_true", help="stage 1 only (no wall axis fitting)")
    p.add_argument("--pred", default=None, help="folder for the canvas outputs of the measured IR (optional)")
    _stated_scale_option(p)
    p.set_defaults(func=cmd_dgwm)
    p = sub.add_parser("dgca", help="DGCA (Algorithm 2): audit one IFC model against its drawing",
                       description="Drawing-Grounded Consistency Audit on one drawing: on a CAD-exported drawing the "
                                   "IFC model is rendered back at the tier and scale of the drawing; every element "
                                   "gets a support score and a check result, and the flagged elements and the "
                                   "unexplained ink form the review list. Writes report.json and report.png per plan.")
    p.add_argument("--state-file", required=True, help="the measured IR the model was built from (geometry-v1 JSON)")
    p.add_argument("--image", required=True, help="the drawing (raster image)")
    p.add_argument("--ifc", required=True, help="the IFC model built from the IR (build.json is read next to it)")
    p.add_argument("--out", required=True, help="output folder of the reports")
    p.add_argument("--mode", choices=("auto", "drafting", "scan"), default="auto")
    p.add_argument("--tier", choices=("tier0", "tier1"), default=None,
                   help="annotation tier of the drawing for the render-back (default tier0)")
    p.add_argument("--scale", type=int, default=None,
                   help="scale denominator N of the drawing for the render-back (default: from the IR's scale)")
    p.add_argument("--detect", default=None,
                   help="stored detect reply of the interpreter (runs/<run>/raw/<plan>/detect.json): the room labels "
                        "it read are checked against the model's rooms (optional)")
    p.add_argument("--render-threads", type=int, default=2)
    p.set_defaults(func=cmd_dgca)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
