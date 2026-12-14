"""A drawing scale stated by the user (1:N), used as the delivered scale of the built model.

A modeler often knows the scale of a sheet from its title block or the drawing list.  `cli.py run` and
`cli.py pipeline-from-state` take it as --stated-scale N, or as a manifest column stated_scale with one value per
sheet (a cell overrides the option; an empty cell leaves the sheet without a stated scale).  The denominator N is
converted to sheet pixels per metre with the resolution of the raster,

    px_per_m = dpi / 0.0254 / N.

Resolution.  A raster has no physical size, so a stated scale is used only with a known resolution, taken in this
order (stated_resolution): the resolution stated by the user (--stated-resolution D or the manifest column
stated_resolution, used only with a stated scale), else the resolution recorded in the image file (for a PDF page, the
resolution it was rasterised at), else the one in the geometry record.  When none of the three exists, the sheet is
refused (ResolutionMissing, a message that names what is missing and how to give it); there is no default resolution
under a stated scale.  When a stated resolution differs from the recorded one by more than RES_LIMIT_PCT = 1 %, a
warning is written into the record and the verification report, and the stated value is used.  The record and the
scale note name the source of the resolution.

Where it acts.  apply_to_state writes the stated scale into every plan of the record before the guard, so the guard,
the ink fit, the build and the verification use it, as they use a scale that the reading model read from a printed
scale bar.  The combined scale estimate (l5.measure.scale_estimate) is not applied to a sheet with a stated scale, and
a stated scale has no interval.  Without a stated scale nothing here runs and every output is unchanged.

Comparison with a scale bar.  When the reading model read the plan's scale from a printed scale bar (basis
'scalebar'), the stated scale is compared with that reading, e = 100 (k_stated / k_bar - 1) percent, the sign
convention of the scale error of the sheet criterion (l5.eval.ifc_level).  When |e| exceeds the 2 % scale limit of
that criterion (LIMIT_PCT, l5.eval.ifc_level.default_tolerances), a warning is written into the record and into the
verification report.  The stated value is used either way.  A sheet whose scale bar the model did not read gets no
comparison.

Record.  plan.refinement['scale_stated'] holds the stated scale, the resolution used and its source, the reading it
replaced, the scale-bar comparison and the two warnings; plan.scale.note names the stated scale (the builder writes the
note as ScaleNote and the scale as PxPerM in the property set of every storey).  plan.scale.basis and
plan.scale.confidence keep the reading model's values, as the scale estimate does, because the record schema
(schema/geometry-v1.json) has no basis for a value given by the user.  contract['scale_stated'] records the input of
the sheet, also for a sheet without a stated scale in a run where other sheets have one.

Source of the delivered scale (delivered_scale, written to summary.delivered_scale of the verification report in a
run with the input): 'scale stated by the user'; 'scale bar' (read by the reading model from a printed scale bar);
'estimated scale' (the combined estimate with its 95 % interval, the reading model's door rule, or, without any
reading, the builder's default of 1:100 at 300 dpi); and, on drawings that print dimensions, 'dimension string' (read
by the reading model from a dimension string or a dimensioned grid, which is neither a scale bar nor an estimate).
"""
from __future__ import annotations

import copy
import logging
import math

log = logging.getLogger(__name__)

INCH_M = 0.0254
DEFAULT_DPI = 300.0                      # resolution of a sheet that records none (l5.pipeline.scale_denominator); used
                                         # only to print 1:N of a scale that is not stated, never under a stated scale
LIMIT_PCT = 2.0                          # scale limit of the sheet criterion (l5.eval.ifc_level.default_tolerances)
RES_LIMIT_PCT = 1.0                      # limit between a stated and a recorded resolution
RES_STATED = "stated by the user"
RES_FILE = "recorded in the image file"
RES_PDF = "set when the PDF page was rasterised"
RES_RECORD = "from the geometry record"
FALLBACK_PX_PER_M = 118.110236           # the builder's fallback, 1:100 at 300 dpi (l5/build/params.json)
SOURCE_STATED = "scale stated by the user"
SOURCE_BAR = "scale bar"
SOURCE_ESTIMATED = "estimated scale"
SOURCE_DIMENSION = "dimension string"
BASIS_WORDS = {"scalebar": "a scale bar", "dimension": "a dimension string", "grid": "a dimensioned grid",
               "doors": "the door openings"}


# ------------------------------------------------------------------ input
def parse_denominator(value) -> float:
    """The denominator N of a scale 1:N from 'N' or '1:N' (a number or a string); ValueError for anything that is not
    a finite positive number (zero, a negative value, text, '1:0', '2:100')."""
    s = str(value).strip()
    if ":" in s:
        head, _, s = s.partition(":")
        if head.strip() != "1":
            raise ValueError(f"scale {value!r}: write the scale as 1:N or as the denominator N")
    try:
        n = float(s.strip())
    except ValueError:
        raise ValueError(f"scale {value!r}: not a number; write the scale as 1:N or as the denominator N") from None
    if not math.isfinite(n) or n <= 0:
        raise ValueError(f"scale {value!r}: the denominator must be a positive number")
    return n


def parse_resolution(value) -> float:
    """A resolution in dots per inch from 'D' or 'D dpi'; ValueError for anything that is not a finite positive
    number."""
    s = str(value).strip()
    if s.lower().endswith("dpi"):
        s = s[:-3].strip()
    try:
        d = float(s)
    except ValueError:
        raise ValueError(f"resolution {value!r}: not a number; give the resolution in dots per inch, e.g. 300") from None
    if not math.isfinite(d) or d <= 0:
        raise ValueError(f"resolution {value!r}: the resolution must be a positive number of dots per inch")
    return d


class ResolutionMissing(ValueError):
    """A stated scale on a sheet whose resolution is neither stated nor recorded."""


def fmt_scale(n: float) -> str:
    """'1:N' with N as an integer when it is one, else with one decimal."""
    return f"1:{int(round(n))}" if abs(n - round(n)) < 1e-9 else f"1:{n:.1f}"


def px_per_m(denominator: float, dpi: float) -> float:
    """Sheet pixels per metre of a drawing at 1:N on a sheet of `dpi` dots per inch."""
    return float(dpi) / INCH_M / float(denominator)


def denominator_of(k: float, dpi: float) -> float:
    """The denominator N of the scale 1:N that gives k px/m at `dpi`."""
    return float(dpi) / INCH_M / float(k)


def _recorded(file_dpi: float | None, record_dpi: float | None, pdf: bool = False) -> tuple[float | None, str | None]:
    """The recorded resolution and its source: the image file's (a PDF page's rasterisation resolution), else the
    geometry record's. Rounded to 0.1 dpi because a PNG file stores its resolution as a whole number of pixels per
    metre (300 dpi is written as 11811 px/m and read back as 299.9994 dpi); the rounding changes the scale by less
    than 0.02 %."""
    if file_dpi:
        return round(float(file_dpi), 1), RES_PDF if pdf else RES_FILE
    if record_dpi:
        return round(float(record_dpi), 1), RES_RECORD
    return None, None


def stated_resolution(stated: float | None, file_dpi: float | None, record_dpi: float | None, pdf: bool = False,
                      key: str | None = None) -> dict:
    """The resolution under a stated scale (module docstring): {dpi, dpi_source, recorded_dpi, recorded_dpi_source,
    resolution_difference_pct, resolution_warning}. ResolutionMissing when none of the three sources exists."""
    rec_dpi, rec_src = _recorded(file_dpi, record_dpi, pdf)
    out = {"recorded_dpi": rec_dpi, "recorded_dpi_source": rec_src, "resolution_difference_pct": None,
           "resolution_warning": None}
    if stated:
        out.update(dpi=float(stated), dpi_source=RES_STATED)
        if rec_dpi:
            e = 100.0 * (float(stated) / rec_dpi - 1.0)
            out["resolution_difference_pct"] = round(e, 3)
            if abs(e) > RES_LIMIT_PCT:
                out["resolution_warning"] = (
                    f"The resolution stated by the user ({float(stated):g} dpi) differs from the resolution "
                    f"{rec_src} ({rec_dpi:g} dpi) by {e:+.1f} %, more than the {RES_LIMIT_PCT:g} % limit; the stated "
                    f"resolution is used.")
        return out
    if rec_dpi:
        return dict(out, dpi=rec_dpi, dpi_source=rec_src)
    raise ResolutionMissing(
        f"sheet {key or '?'}: a stated scale needs the resolution of the raster, and neither the image file nor the "
        f"geometry record records one; give it in dots per inch with --stated-resolution D or in the manifest column "
        f"stated_resolution")


def display_dpi(file_dpi: float | None, record_dpi: float | None) -> float:
    """The resolution used only to print 1:N of a scale that is not stated: the recorded one, else DEFAULT_DPI (the
    pipeline's resolution for a sheet that records none)."""
    return _recorded(file_dpi, record_dpi)[0] or DEFAULT_DPI


# ------------------------------------------------------------------ the stated scale in the record
def compare_with_scale_bar(k_stated: float, k_bar: float | None, dpi: float) -> dict:
    """The comparison of a stated scale with a scale-bar reading: difference in percent (stated relative to the scale
    bar) and the warning text when |difference| > LIMIT_PCT (None otherwise, and without a reading)."""
    if not k_bar:
        return {"scale_bar_px_per_m": None, "difference_pct": None, "warning": None}
    e = 100.0 * (float(k_stated) / float(k_bar) - 1.0)
    warning = None
    if abs(e) > LIMIT_PCT:
        warning = (f"The scale stated by the user ({fmt_scale(denominator_of(k_stated, dpi))}) differs from the scale "
                   f"bar ({fmt_scale(denominator_of(k_bar, dpi))}) by {e:+.1f} %, more than the {LIMIT_PCT:g} % "
                   f"limit; the stated scale is used.")
    return {"scale_bar_px_per_m": float(k_bar), "difference_pct": round(e, 3), "warning": warning}


def apply_to_plan(plan, denominator: float, res: dict):
    """A copy of the record plan whose delivered scale is the stated scale, converted with the resolution `res`
    (stated_resolution) (module docstring)."""
    out = copy.deepcopy(plan)
    sc = out.scale
    k_model = sc.px_per_m if sc is not None else None
    basis = (sc.basis if sc is not None else None) or "none"
    dpi = float(res["dpi"])
    k = px_per_m(denominator, dpi)
    rec = {"denominator": float(denominator), "scale": fmt_scale(denominator), "dpi": dpi,
           "dpi_source": res["dpi_source"], "recorded_dpi": res.get("recorded_dpi"),
           "recorded_dpi_source": res.get("recorded_dpi_source"),
           "resolution_difference_pct": res.get("resolution_difference_pct"),
           "resolution_warning": res.get("resolution_warning"), "px_per_m": k, "replaced_px_per_m": k_model,
           "replaced_basis": basis, **compare_with_scale_bar(k, k_model if basis == "scalebar" else None, dpi)}
    for w in (rec["resolution_warning"], rec["warning"]):
        if w:
            log.warning("plan %s: %s", out.plan_id, w)
    read = (f"the reading model read {k_model:.2f} px/m from {BASIS_WORDS.get(basis, basis)}" if k_model
            else "the reading model read no scale")
    note = (f"scale stated by the user: {fmt_scale(denominator)} ({k:.2f} px/m at {dpi:g} dpi, resolution "
            f"{res['dpi_source']}); {read}")
    out.scale.px_per_m = k
    out.scale.note = note if not sc.note else f"{note}; {sc.note}"
    out.refinement = dict(out.refinement or {}, scale_stated=rec)
    return out


def apply_to_state(state, denominator: float, res: dict):
    """apply_to_plan on every plan of a geometry-v1 state (one stated scale and one resolution per sheet)."""
    out = copy.deepcopy(state)
    out.plans = [apply_to_plan(p, denominator, res) for p in state.plans]
    return out


def contract_record(state, denominator: float | None, estimate_on: bool = False) -> dict:
    """contract['scale_stated'] of a sheet in a run with the input: the stated scale (None when the sheet has none),
    the plans whose scale-bar reading differs by more than LIMIT_PCT, and whether the scale estimate was skipped."""
    if denominator is None:
        return {"denominator": None, "note": "no scale stated for this sheet"}
    recs = {p.plan_id: (p.refinement or {}).get("scale_stated") or {} for p in state.plans}
    first = next(iter(recs.values()), {})
    out = {"denominator": float(denominator), "scale": fmt_scale(denominator), "dpi": first.get("dpi"),
           "dpi_source": first.get("dpi_source"), "recorded_dpi": first.get("recorded_dpi"),
           "resolution_warning": first.get("resolution_warning"), "limit_pct": LIMIT_PCT,
           "warnings": [pid for pid, r in recs.items() if r.get("warning")]}
    if estimate_on:
        out["scale_estimate"] = "not applied: the scale is stated by the user"
    return out


# ------------------------------------------------------------------ the source of the delivered scale
def delivered_scale(plan, dpi: float | None = None) -> dict:
    """The delivered scale of a plan and its source (module docstring), for the verification report: source,
    px_per_m, scale (1:N at the resolution used), the 95 % interval (only for the combined estimate), a plain
    detail, and the scale-bar and resolution warnings (only for a stated scale). `dpi` prints 1:N of a scale that is
    not stated (display_dpi)."""
    ref = plan.refinement or {}
    sc = plan.scale
    k = sc.px_per_m if sc is not None and sc.px_per_m else None
    basis = (sc.basis if sc is not None else None) or "none"
    st, est = ref.get("scale_stated"), ref.get("scale_estimate") or {}
    if st:
        dpi = st.get("dpi") or dpi
    dpi = float(dpi or DEFAULT_DPI)
    interval, warning, res_warning = None, None, None
    if st:
        src = SOURCE_STATED
        detail = (f"{st['scale']} at {st['dpi']:g} dpi (resolution {st['dpi_source']})"
                  + (f"; scale bar {st['difference_pct']:+.1f} %" if st.get("difference_pct") is not None else ""))
        warning, res_warning = st.get("warning"), st.get("resolution_warning")
    elif basis == "scalebar" and k:
        src, detail = SOURCE_BAR, "read by the reading model from a printed scale bar"
    elif basis in ("dimension", "grid") and k:
        src, detail = SOURCE_DIMENSION, f"read by the reading model from {BASIS_WORDS[basis]}"
    elif est.get("replaced"):
        e = est.get("estimate") or {}
        src = SOURCE_ESTIMATED
        interval = [e.get("lo"), e.get("hi")]
        detail = f"combined estimate from {', '.join(e.get('cues') or [])}"
    elif k:
        how = f"read by the reading model from {BASIS_WORDS[basis]}" if basis in BASIS_WORDS else \
            f"the scale of the record (basis {basis})"
        src, detail = SOURCE_ESTIMATED, f"{how}; no interval"
    else:
        k = FALLBACK_PX_PER_M
        src, detail = SOURCE_ESTIMATED, "no scale read; the builder's default of 1:100 at 300 dpi"
    return {"source": src, "px_per_m": k, "scale": fmt_scale(round(denominator_of(k, dpi), 1)), "dpi": dpi,
            "interval_px_per_m": interval, "detail": detail, "warning": warning, "resolution_warning": res_warning}
