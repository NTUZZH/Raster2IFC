"""Drawing-scale estimate from several cues of a stored geometry record, without a model call.

The scale k of a plan is in sheet pixels per metre.  Every cue is a set of lengths (or areas) in sheet pixels whose
metric size has a known prior: x_px = k * x_m.  In log space, y = log x_px = p * theta + log x_m, with theta = log k and
p = 1 for lengths, 2 for areas.  The metric sizes of one building share a building-level median mu, which is unknown
and has the prior mu ~ N(m, tau^2); single elements scatter around it as a Student-t with scale sigma and nu degrees
of freedom.  The likelihood of theta from one cue integrates mu out numerically (step 0.002 in log space):

    L_c(theta) = integral N(mu; m, tau^2) * prod_i t_nu(y_i - p * theta - mu; sigma) dmu,

so many elements of one building cannot shrink the uncertainty below tau: the building-level spread is the limit of
every cue.  The cues are
  * doors:   opening widths of every door of the record (segment from jamb to jamb);
  * walls:   measured band widths of the walls (guard t_measured_px) as a two-component mixture of an interior and
             an exterior median, each wall weighted by its prior probability of being exterior, which comes from the
             record geometry (exterior_shares: closed ink footprint, two probes per station);
  * windows: window widths (weak);
  * rooms:   floor areas of the indoor rooms (weak; p = 2);
  * model:   the scale read by the model with its basis (scale bar and dimension string tight, door rule loose, no
             term for basis 'none').
The combined log likelihood is the sum over cues on a common theta grid with a flat prior.  The estimate is the
maximum a posteriori theta; the 95 % interval is the 2.5th to 97.5th percentile of the normalised posterior.  Priors
are in l5/measure/scale_priors.json (development sheets and named ranges only).

Everything is deterministic: no random numbers, fixed grids.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp

PRIORS_PATH = Path(__file__).with_name("scale_priors.json")
FALLBACK_PX_PER_M = 118.110236            # 1:100 at 300 dpi, the builder's fallback (l5/build/params.json)
CUES = ("doors", "walls", "windows", "rooms", "model")
WALL_PATHS = ("measured", "measured_always", "kept_ratio", "kept_small_change")
_PRIORS: dict | None = None


def load_priors(path: str | Path | None = None) -> dict:
    global _PRIORS
    if path is not None:
        return json.loads(Path(path).read_text())
    if _PRIORS is None:
        _PRIORS = json.loads(PRIORS_PATH.read_text())
    return _PRIORS


# ------------------------------------------------------------------ grids and densities
def theta_grid(pr: dict) -> np.ndarray:
    g = pr["grid"]
    n = int(round((g["log_k_hi"] - g["log_k_lo"]) / g["step"])) + 1
    return g["log_k_lo"] + g["step"] * np.arange(n)


def _lognorm(r: np.ndarray, tau: float) -> np.ndarray:
    return -0.5 * (r / tau) ** 2 - math.log(tau * math.sqrt(2.0 * math.pi))


def log_t(r: np.ndarray, sigma: float, nu: float) -> np.ndarray:
    """Log density of a Student-t with scale sigma and nu degrees of freedom."""
    c = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi * sigma ** 2)
    return c - 0.5 * (nu + 1.0) * np.log1p((r / sigma) ** 2 / nu)


def _bins(y: np.ndarray, width: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """Observations rounded to bins of `width` in log space with their multiplicities."""
    v, n = np.unique(np.rint(y / width).astype(np.int64), return_counts=True)
    return v * width, n.astype(float)


def hier_loglik(y, theta: np.ndarray, m: float, tau: float, sigma: float, nu: float, power: float,
                pr: dict) -> np.ndarray | None:
    """log L(theta) of one single-component cue (module docstring); None without observations.  With
    c = power * theta + mu, L(theta) = log sum_c exp(S(c)) N(c - power * theta; m, tau) dc, S(c) = sum_i
    log_t(y_i - c), on a c grid of the theta step that spans the data by one log unit on each side."""
    y = np.asarray([v for v in y if np.isfinite(v)], float)
    if len(y) == 0:
        return None
    yb, nb = _bins(y)
    step = pr["grid"]["step"]
    cg = np.arange(yb.min() - 1.0, yb.max() + 1.0 + step, step)
    S = np.empty(len(cg))
    for s in range(0, len(cg), 512):
        S[s:s + 512] = (log_t(yb[None, :] - cg[s:s + 512, None], sigma, nu) * nb[None, :]).sum(1)
    out = np.empty(len(theta))
    for s in range(0, len(theta), 256):
        th = theta[s:s + 256, None]
        out[s:s + 256] = logsumexp(S[None, :] + _lognorm(cg[None, :] - power * th - m, tau), axis=1) + math.log(step)
    return out


def wall_loglik(t_px, p_ext, theta: np.ndarray, pr: dict) -> np.ndarray | None:
    """log L(theta) of the wall cue: each wall is exterior with probability p_ext[i], a mixture of an interior and an
    exterior building-level median, each with its own prior.  With a = theta + mu_int and b = theta + mu_ext,
    S(a, b) = sum_i log((1 - q_i) t(y_i - a) + q_i t(y_i - b)) on a 2-D grid (step 0.02, the data range +- 1.5), and
    L(theta) = log sum_{a, b} exp(S) N(a - theta; m_int, tau_int) N(b - theta; m_ext, tau_ext) da db, evaluated on a
    0.01 theta grid and interpolated to `theta`."""
    w = pr["walls"]
    keep = [(math.log(t), float(q)) for t, q in zip(t_px, p_ext) if t and t > 0 and np.isfinite(t)]
    if not keep:
        return None
    sig, nu = w["sigma"], w["nu"]
    key: dict = {}
    for y_, q_ in keep:                       # bins of (log thickness, prior share) with multiplicities
        kk = (int(round(y_ / 0.002)), round(q_, 4))
        key[kk] = key.get(kk, 0) + 1
    y = np.array([k_[0] * 0.002 for k_ in key])
    q = np.clip(np.array([k_[1] for k_ in key]), 1e-6, 1 - 1e-6)
    n = np.array(list(key.values()), float)
    st = 0.02
    g = np.arange(y.min() - 1.5, y.max() + 1.5 + st, st)
    lt = log_t(y[None, :] - g[:, None], sig, nu)                      # grid x obs
    fi, fe = lt + np.log1p(-q)[None, :], lt + np.log(q)[None, :]
    S = np.empty((len(g), len(g)))
    for ia in range(len(g)):
        S[ia] = (np.logaddexp(fi[ia][None, :], fe) * n[None, :]).sum(1)
    tc = np.arange(theta[0], theta[-1] + 0.01, 0.01)
    out = np.empty(len(tc))
    for j, th in enumerate(tc):
        la = _lognorm(g - th - w["m_int"], w["tau_int"])
        lb = _lognorm(g - th - w["m_ext"], w["tau_ext"])
        out[j] = logsumexp(logsumexp(S + lb[None, :], axis=1) + la) + 2.0 * math.log(st)
    return np.interp(theta, tc, out)


def model_loglik(k_model: float | None, basis: str | None, theta: np.ndarray, pr: dict) -> np.ndarray | None:
    md = pr["model"]
    if not k_model or not basis or basis not in md or not isinstance(md[basis], (int, float)):
        return None
    r = theta - math.log(float(k_model))
    s, so, e = float(md[basis]), float(md["outlier_sigma"]), float(md["outlier_share"])
    a = math.log1p(-e) - 0.5 * (r / s) ** 2 - math.log(s)
    b = math.log(e) - 0.5 * (r / so) ** 2 - math.log(so)
    return np.logaddexp(a, b)


# ------------------------------------------------------------------ cue extraction from a record plan
def _seg_len(o) -> float:
    a, b = o["a"] if isinstance(o, dict) else o.a, o["b"] if isinstance(o, dict) else o.b
    return float(math.hypot(b[0] - a[0], b[1] - a[1]))


def _get(x, k, default=None):
    return x.get(k, default) if isinstance(x, dict) else getattr(x, k, default)


def door_widths_px(plan) -> list[float]:
    return [L for L in (_seg_len(o) for o in _get(plan, "doors", []) or []) if L > 0]


def window_widths_px(plan) -> list[float]:
    return [L for L in (_seg_len(o) for o in _get(plan, "windows", []) or []) if L > 0]


def room_areas_px(plan) -> list[float]:
    out = []
    for r in _get(plan, "rooms", []) or []:
        if _get(r, "outdoor", False):
            continue
        p = np.asarray(_get(r, "polygon", []) or [], float)
        if len(p) < 3:
            continue
        a = 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
        if a > 0:
            out.append(a)
    return out


def measured_walls(plan) -> list[tuple[int, float]]:
    """(index in plan.walls, measured band width px) of the ordinary walls with a usable guard measurement."""
    out = []
    for i, w in enumerate(_get(plan, "walls", []) or []):
        if _get(w, "kind", "wall") != "wall":
            continue
        g = _get(w, "guard") or {}
        t = g.get("t_measured_px")
        if g.get("path") in WALL_PATHS and t is not None and float(t) > 0:
            out.append((i, float(t)))
    return out


def exterior_shares(plan, n_stations: int = 9) -> list[float] | None:
    """Share of each wall's stations that is exterior, from the record geometry alone (no scale): the ink (wall
    bodies, door and window segments at their host's thickness, columns) is closed with a disc of half the median
    door opening (3 x the median wall thickness without doors), its holes are filled (a closed courtyard counts as
    inside), and a station is exterior when exactly one of two probes at half the wall thickness plus 0.3 x the median
    door opening lies outside.  None when the record has no wall."""
    from shapely import contains_xy
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    walls = [w for w in (_get(plan, "walls", []) or []) if _get(w, "kind", "wall") != "railing"]
    if not walls:
        return None
    th = np.array([max(float(_get(w, "thickness_px", 0.0) or 0.0), 1.0) for w in walls])
    t_med = float(np.median(th))
    dw = door_widths_px(plan)
    unit = float(np.median(dw)) if dw else 6.0 * t_med          # about 0.9 m
    by_id = {_get(w, "id"): float(_get(w, "thickness_px", 0.0) or 0.0) for w in walls}
    geoms = []
    for w, t in zip(walls, th):
        a, b = _get(w, "a"), _get(w, "b")
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 0:
            geoms.append(LineString([a, b]).buffer(0.5 * t, cap_style="flat"))
    for o in (_get(plan, "doors", []) or []) + (_get(plan, "windows", []) or []):
        a, b = _get(o, "a"), _get(o, "b")
        t = by_id.get(_get(o, "host_wall")) or t_med
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 0:
            geoms.append(LineString([a, b]).buffer(0.5 * t, cap_style="flat"))
    for c in _get(plan, "columns", []) or []:
        p = _get(c, "polygon", []) or []
        if len(p) >= 3:
            geoms.append(Polygon(p).buffer(0))
    if not geoms:
        return None
    g = 0.5 * unit
    ink = unary_union(geoms).buffer(g, join_style="mitre").buffer(-g, join_style="mitre")
    parts = getattr(ink, "geoms", [ink])
    filled = unary_union([Polygon(p.exterior) for p in parts if not p.is_empty and p.geom_type == "Polygon"])
    out = []
    for w in (_get(plan, "walls", []) or []):
        a, b = np.asarray(_get(w, "a"), float), np.asarray(_get(w, "b"), float)
        L = float(np.hypot(*(b - a)))
        if L <= 0 or _get(w, "kind", "wall") == "railing":
            out.append(0.0)
            continue
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        t = max(float(_get(w, "thickness_px", 0.0) or 0.0), 1.0)
        d = 0.5 * t + 0.3 * unit
        s = (np.arange(n_stations) + 0.5) / n_stations
        mid = a[None, :] + s[:, None] * (b - a)[None, :]
        p1, p2 = mid + d * n, mid - d * n
        in1 = contains_xy(filled, p1[:, 0], p1[:, 1])
        in2 = contains_xy(filled, p2[:, 0], p2[:, 1])
        out.append(float(np.mean(in1 != in2)))
    return out


# ------------------------------------------------------------------ estimate
@dataclass
class Estimate:
    px_per_m: float | None
    lo: float | None = None                 # 95 % posterior interval, px/m
    hi: float | None = None
    sd_log: float | None = None             # posterior standard deviation of log k
    cues: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    source: str = "estimate"                # estimate | model | fallback

    def as_dict(self) -> dict:
        return {"px_per_m": self.px_per_m, "lo": self.lo, "hi": self.hi, "sd_log": self.sd_log, "cues": self.cues,
                "counts": self.counts, "source": self.source}


def cue_logliks(plan, pr: dict | None = None, theta: np.ndarray | None = None) -> tuple[np.ndarray, dict, dict]:
    """theta grid, {cue: log L(theta) or None}, {cue: number of observations}."""
    pr = pr or load_priors()
    theta = theta_grid(pr) if theta is None else theta
    d, wn, r = door_widths_px(plan), window_widths_px(plan), room_areas_px(plan)
    mw = measured_walls(plan)
    ll: dict = {}
    P = pr["doors"]
    ll["doors"] = hier_loglik(np.log(d), theta, P["m"], P["tau"], P["sigma"], P["nu"], 1.0, pr) if d else None
    P = pr["windows"]
    ll["windows"] = hier_loglik(np.log(wn), theta, P["m"], P["tau"], P["sigma"], P["nu"], 1.0, pr) if wn else None
    P = pr["rooms"]
    ll["rooms"] = hier_loglik(np.log(r), theta, P["m"], P["tau"], P["sigma"], P["nu"], 2.0, pr) if r else None
    if mw:
        sh = exterior_shares(plan)
        W = pr["walls"]
        q = [(W["p_ext_labelled"] if sh[i] >= 0.5 else W["p_ext_other"]) if sh is not None else W["p_ext_unknown"]
             for i, _ in mw]
        ll["walls"] = wall_loglik([t for _, t in mw], q, theta, pr)
    else:
        ll["walls"] = None
    sc = _get(plan, "scale")
    k_m, basis = (_get(sc, "px_per_m"), _get(sc, "basis")) if sc is not None else (None, None)
    ll["model"] = model_loglik(k_m, basis, theta, pr)
    counts = {"doors": len(d), "walls": len(mw), "windows": len(wn), "rooms": len(r),
              "model": 1 if ll["model"] is not None else 0}
    return theta, ll, counts


def combine(theta: np.ndarray, ll: dict, use: tuple[str, ...] = CUES) -> Estimate:
    terms = [ll[c] for c in use if ll.get(c) is not None]
    used = [c for c in use if ll.get(c) is not None]
    if not terms:
        return Estimate(px_per_m=None, cues=[], source="none")
    L = np.sum(terms, axis=0)
    i = int(np.argmax(L))
    p = np.exp(L - L[i])
    p /= p.sum()
    cdf = np.cumsum(p)
    lo = float(theta[min(np.searchsorted(cdf, 0.025), len(theta) - 1)])
    hi = float(theta[min(np.searchsorted(cdf, 0.975), len(theta) - 1)])
    mu = float((p * theta).sum())
    sd = float(math.sqrt(max((p * (theta - mu) ** 2).sum(), 0.0)))
    return Estimate(px_per_m=float(math.exp(theta[i])), lo=math.exp(lo), hi=math.exp(hi), sd_log=sd, cues=used)


def estimate_scale(plan, use: tuple[str, ...] = CUES, pr: dict | None = None) -> Estimate:
    """Scale estimate of one record plan (an l5.state.Plan or its dict) from the cues in `use`.  Without any
    cue the model's reading is returned when present, else the builder's fallback (source says which)."""
    theta, ll, counts = cue_logliks(plan, pr)
    est = combine(theta, ll, use)
    est.counts = counts
    if est.px_per_m is None:
        sc = _get(plan, "scale")
        k_m = _get(sc, "px_per_m") if sc is not None else None
        est.px_per_m, est.source = (float(k_m), "model") if k_m else (FALLBACK_PX_PER_M, "fallback")
    return est


def estimate_all(plan, variants: dict[str, tuple[str, ...]], pr: dict | None = None) -> dict[str, Estimate]:
    """Several cue sets from one likelihood evaluation: {name: Estimate} (None px_per_m when no cue of the set)."""
    theta, ll, counts = cue_logliks(plan, pr)
    out = {}
    for name, use in variants.items():
        e = combine(theta, ll, use)
        e.counts = counts
        out[name] = e
    return out


# ------------------------------------------------------------------ the pipeline stage
REPLACE_BASES = ("doors", "none")         # bases whose delivered scale the stage replaces; scale bar, dimension
                                          # string and grid readings are kept (their likelihood term dominates)


def priors_sha1(path: str | Path | None = None) -> str:
    import hashlib
    return hashlib.sha1(Path(path or PRIORS_PATH).read_bytes()).hexdigest()


def apply_estimate(plan, pr: dict | None = None, bases: tuple[str, ...] = REPLACE_BASES):
    """A copy of the record plan whose scale is the combined estimate (every cue and the model's reading) when the
    model's basis is in `bases` and at least one cue gave an estimate; otherwise the delivered scale is kept. The
    basis and confidence stay as the model gave them; the note and plan.refinement['scale_estimate'] record the
    estimate, its 95 % interval, the cues used and the scale it replaced."""
    import copy
    out = copy.deepcopy(plan)
    sc = out.scale
    basis = (sc.basis if sc is not None else None) or "none"
    k_model = sc.px_per_m if sc is not None else None
    rec = {"basis": basis, "k_delivered_before": k_model, "replaced": False}
    if basis not in bases:
        rec["reason"] = f"basis {basis} kept"
    else:
        est = estimate_scale(out, CUES, pr)
        rec |= {"estimate": est.as_dict()}
        if est.source != "estimate" or not est.px_per_m:
            rec["reason"] = "no cue gave an estimate"
        else:
            rec |= {"replaced": True, "k_delivered": est.px_per_m}
            note = (f"scale estimated from {', '.join(est.cues)} (95 % interval {est.lo:.1f} to {est.hi:.1f} px/m); "
                    f"the model read {'%.2f px/m' % k_model if k_model else 'no scale'} from {basis}")
            out.scale.px_per_m = float(est.px_per_m)
            out.scale.note = note if not sc.note else f"{note}; {sc.note}"
    out.refinement = dict(out.refinement or {}, scale_estimate=rec)
    return out


def apply_to_state(state, pr: dict | None = None, bases: tuple[str, ...] = REPLACE_BASES):
    """apply_estimate on every plan of a geometry-v1 state; contract.scale_estimate records the priors' SHA-1,
    the bases replaced and the plans whose scale was replaced."""
    import copy
    out = copy.deepcopy(state)
    pr = pr or load_priors()
    out.plans = [apply_estimate(p, pr, bases) for p in state.plans]
    out.contract = dict(out.contract, scale_estimate={
        "priors_sha1": pr.get("_sha1") or priors_sha1(), "bases": list(bases),
        "replaced": [p.plan_id for p in out.plans if p.refinement["scale_estimate"]["replaced"]]})
    return out
