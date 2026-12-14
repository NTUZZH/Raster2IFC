"""Wall convention of a drafting sheet: how cut walls are drawn, stated per drawing or decided from the drawing.

Switch: l5.pipeline.Params.wall_convention (cli.py pipeline-from-state --wall-convention
outlined|filled|auto|manifest); without the switch nothing here runs and the measurement is the outlined default.
Constants: wallconv_params.json, set on the development drawings and frozen before any test run.

Conventions (frames and units: sheet px; darkness = 1 - grey / 255):
  outlined  a cut wall is a closed outline of stroke width ws centred on the wall faces, around white or hatching
            (the benchmark renderer, tiers 0 and 1). The drawn band is t + ws. This is the default measurement,
            unchanged by this module: l5.measure.drafting subtracts ws (read from the sheet by stroke_widths) and ws sets the
            profile reach (1.25 t0 + ws + 4), min_run (half a stroke) and the band and stroke limits.
  filled    a cut wall is a solid dark band with no outline stroke. The drawn band is t. In the guard and the fit
            the stroke width is 0 everywhere (no subtraction in the station thickness, the leaf thicknesses, the
            extent check, the fit's band pick, its band share and its recentre limit; reach 1.25 t0 + 4), and the
            drafting block is replaced by filled_block(): a dark run of at least filled.min_run_px is a band (a
            solid band of any width down to about 2 px is a wall band), dark runs are joined only across white gaps
            of at most 1.5 px (no hatch bridging: a solid band has no hatching), the fit reads no stroke pairs,
            and the lower plausibility bound of the band against the record's thickness is filled.ratio_lo.
Stated: the convention given per drawing (like a stated scale). auto: decide() below, from the drawing and the IR
only; 'none' (no decision) keeps the outlined path.

decide(): per IR wall of kind 'wall' (at least read.min_len_px long), stations along its middle outside the IR's
openings (the guard's end_skip and opening rule); per station the across profile (step read.step_n, averaged over
+-read.along px along the wall) over +-(t0 / 2 + read.pad_px + 2) px. The station's drawn band is the extent of the
dark runs (darkness >= the guard's drafting.dark, not touching the window edge) that overlap the IR band widened by
read.pad_px on each side, from the first such run to the last; its interior darkness is the lowest averaged darkness
over the central read.centre_frac of the extent. The wall's band is the median station band; only the stations
within read.agree_px of it count, at least max(read.min_stations, the guard's min_valid share of the stations). Wall
votes, with the band in paper mm (px x 25.4 / dpi):
  wide   band >= vote.wide_mm (vote.wide_mm_binary on a binary sheet, where photocopy toner closes the light gap of an
         outlined band): 'filled' when the median interior darkness >= vote.dark_filled, 'outlined' when it is
         <= vote.dark_outlined. An outlined band of width t + ws has a light interior of width about t - ws; a filled
         band is dark throughout; along-averaged tier-1 hatching reads light grey.
  thin   band <= vote.thin_mm with interior darkness >= vote.dark_filled: 'filled' (a solid band narrower than an
         outline stroke cannot be an outlined cut wall); only when vote.thin_mm > 0.
Sheet: 'filled' when at least decide.min_walls walls vote filled and they are at least decide.share of the votes;
'outlined' likewise; otherwise 'none'. A sheet is binary when fewer than decide.binary_share of its pixels lie
strictly between black and white.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import drafting
from .params import load_params as _load
from .scan import frame, runs, sample_px

PARAMS_PATH = Path(__file__).with_name("wallconv_params.json")
CONVENTIONS = ("outlined", "filled")


def load_params(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    return _load(path or PARAMS_PATH, overrides)


def filled_block(dp: dict, wp: dict) -> dict:
    """The guard's drafting block for a filled sheet (module docstring): a copy with the filled flag, the solid-band
    min_run and the filled lower plausibility bound; every other value unchanged."""
    f = wp["filled"]
    return dict(dp, filled=True, filled_min_run_px=float(f["min_run_px"]), ratio_lo=float(f["ratio_lo"]))


def is_binary(gray: np.ndarray, share: float) -> bool:
    return float(((gray > 0) & (gray < 255)).mean()) < share


def wall_reading(dk: np.ndarray, w, openings: list, gp: dict, R: dict) -> dict | None:
    """{band_px, dark, n} of one IR wall (module docstring), or None when the wall gives no reading."""
    t0 = float(w.thickness_px or 0)
    a_, b_, L, u, n = frame(w.a, w.b)
    if u is None or t0 <= 0 or L < R["min_len_px"]:
        return None
    st = drafting._stations(L, gp, drafting.opening_spans(w.a, w.b, t0, openings))
    if st.size == 0:
        return None
    step = R["step_n"]
    lim = t0 / 2 + R["pad_px"]
    W = lim + 2.0
    offs = np.arange(-W, W + 1e-6, step)
    alo = np.arange(-R["along"], R["along"] + 1e-6, 1.0)
    P = (a_[None, None, None, :] + (st[:, None, None, None] + alo[None, :, None, None]) * u
         + offs[None, None, :, None] * n).reshape(-1, len(offs), 2)
    prof = sample_px(dk, P[..., 0], P[..., 1]).reshape(len(st), len(alo), len(offs)).mean(1)
    rows = []
    for pr in prof:
        rr = [(s, e) for s, e in runs(pr >= gp["dark"]) if s > 0 and e < len(offs)]
        sel = [(s, e) for s, e in rr if offs[e - 1] + step / 2 > -lim and offs[s] - step / 2 < lim]
        if not sel:
            continue
        s, e = sel[0][0], sel[-1][1]
        m = int(round(0.5 * (1.0 - R["centre_frac"]) * (e - s)))
        core = pr[s + m:e - m] if e - m > s + m else pr[s:e]
        rows.append(((e - s) * step, float(core.min())))
    if not rows:
        return None
    wmed = float(np.median([r[0] for r in rows]))
    ag = [r for r in rows if abs(r[0] - wmed) <= R["agree_px"]]
    if len(ag) < max(R["min_stations"], gp["min_valid"] * len(st)):
        return None
    return {"band_px": wmed, "dark": float(np.median([r[1] for r in ag])), "n": len(ag)}


def decide(gray: np.ndarray, plan, gparams: dict, wparams: dict, dpi: float | None = None,
           walls_out: list | None = None) -> dict:
    """The sheet's wall convention, 'outlined', 'filled' or 'none', with its evidence (module docstring). `gparams`:
    the guard's parameters (drafting block: dark, end_skip, min_valid, default_dpi). `walls_out`, when given, receives
    one record per read wall (development analysis)."""
    gp = gparams["drafting"]
    R, V, D = wparams["read"], wparams["vote"], wparams["decide"]
    d = float(dpi or gp["default_dpi"])
    dk = drafting.darkness(gray)
    binary = is_binary(gray, D["binary_share"])
    wide_mm = V["wide_mm_binary"] if binary else V["wide_mm"]
    openings = [(o.a, o.b) for o in plan.doors + plan.windows if o.a is not None and o.b is not None]
    n_f = n_o = n_read = n_wide_f = n_thin_f = 0
    for w in plan.walls:
        if w.kind != "wall":
            continue
        r = wall_reading(dk, w, openings, gp, R)
        if r is None:
            continue
        n_read += 1
        mm = r["band_px"] * 25.4 / d
        vote = None
        if mm >= wide_mm:
            if r["dark"] >= V["dark_filled"]:
                vote, n_wide_f = "filled", n_wide_f + 1
            elif r["dark"] <= V["dark_outlined"]:
                vote = "outlined"
        elif V["thin_mm"] > 0 and mm <= V["thin_mm"] and r["dark"] >= V["dark_filled"]:
            vote, n_thin_f = "filled", n_thin_f + 1
        n_f += vote == "filled"
        n_o += vote == "outlined"
        if walls_out is not None:
            walls_out.append({"wall": w.id, "t0_px": round(float(w.thickness_px), 3), "band_px": round(r["band_px"], 3),
                              "band_mm": round(mm, 4), "dark": round(r["dark"], 4), "n": r["n"], "vote": vote})
    n = n_f + n_o
    style = "none"
    if n_f >= D["min_walls"] and n_f >= D["share"] * n:
        style = "filled"
    elif n_o >= D["min_walls"] and n_o >= D["share"] * n:
        style = "outlined"
    return {"decision": style, "binary": binary, "walls_read": n_read, "votes_filled": n_f, "votes_outlined": n_o,
            "votes_filled_wide": n_wide_f, "votes_filled_thin": n_thin_f, "dpi": d, "params_sha1": wparams["_sha1"]}


def resolve(stated: str | None, gray: np.ndarray, plans: list, gparams: dict, wparams: dict,
            dpi: float | None = None) -> tuple[dict, dict]:
    """({plan_id: 'outlined' | 'filled'}, record). `stated` is 'outlined', 'filled' or 'auto' (decide(); 'none' keeps
    the outlined path)."""
    if stated in CONVENTIONS:
        return {p.plan_id: stated for p in plans}, {"stated": stated, "plans": {p.plan_id: stated for p in plans}}
    if stated != "auto":
        raise ValueError(f"unknown wall convention {stated!r}")
    conv, ev = {}, {}
    for p in plans:
        e = decide(gray, p, gparams, wparams, dpi)
        ev[p.plan_id] = e
        conv[p.plan_id] = "filled" if e["decision"] == "filled" else "outlined"
    return conv, {"stated": "auto", "plans": conv, "evidence": ev}
