"""IFC-level scorer: a built IFC against the ground truth of the rendered sheet it was built from.

Frames and units
----------------
Geometry and scale are scored separately.  The wall match, axis offsets and thickness errors are
computed in the SHEET frame of the ground-truth sheet (pixels).  Built geometry reaches it through
the ``ModelToSheet`` affine that the build stored per storey (``l5.build.read_back``), so a wrong
scale does not move built elements on the sheet; the built thickness in pixels is the IFC thickness
mapped by the same affine.  The pixel values (``axis_offset_px``, ``thickness_err_px``) are then
converted twice:
  * true scale (the main columns ``axis_offset_mm``, ``thickness_err_mm``, ``placement_share``,
    ``thickness_share_within_tol`` and the geometry tests of ``fully_correct``): 1 px =
    1000 / px_per_m_gt mm, px_per_m_gt from the ground truth (map.json);
  * as delivered (``axis_offset_mm_delivered``, ``thickness_err_mm_delivered``,
    ``placement_delivered``, ``thickness_within_tol_delivered``): the axis offset in the built
    model's own metres (1 px = 1000 / px_per_m_built mm, px_per_m_built of the built wall's storey)
    and the thickness error = |built IFC thickness in metres - true thickness in metres|, the error
    a user of the delivered IFC sees.  The wall extent follows the same rule: an end-point error is a
    distance along the axis on the sheet, converted in the built model's own metres
    (``end_err_a_mm_delivered``, ``end_err_b_mm_delivered``), and the length error compares the
    built length in the model's metres with the true length (``length_err_mm_delivered``).
The scale itself is its own number: ``scale_error_pct`` = 100 (px_per_m_built / px_per_m_gt - 1).

Matching rules
--------------
Walls (greedy coverage, many-to-one): a ground-truth wall g and a built wall b are candidates when
their axes differ by at most ``angle_deg`` (10), the perpendicular distance of g's end points from
b's axis line is at most max(t_g, t_b), and the projection of g on b's axis overlaps b over at
least half of g's length (``cover``).  Each ground-truth wall takes the candidate with the smallest
offset (to 0.1 px; ties: a built wall of the same group first, judged from the build's ``Part``
property and kind, then the larger 1-D IoU of the two extents along the axis), so a parallel
neighbour within one thickness never wins over the wall on the same line, and of two collinear
built walls the one of the same extent wins.  A built wall may take several ground-truth walls (a joined run).  A
built wall is supported when the ground-truth walls it took, together with the ground-truth doors
and windows lying on its axis (within half its thickness plus 1 px), cover at least half of its
length (a wall drawn up to a door frame and continued over the door is one built wall).
  The match ranks candidates by the larger end-point distance (offset_end below), as before the length-weighted offset was introduced.
  * axis offset of g = the length-weighted perpendicular distance between
    the matched axes: the mean of |d(s)| over the matched overlap of b's axis (the projection of g on b,
    clipped to b), d(s) = signed distance of b's axis point s from g's axis line; d is linear in s, so
    the mean is (|d0| + |d1|) / 2 without a sign change and (d0^2 + d1^2) / (2 (|d0| + |d1|)) with one;
    in mm at the true scale.  For a straight wall it equals the midpoint distance when d keeps its sign;
  * offset_end of g (supplementary) = the larger perpendicular distance of g's two end points from b's
    axis, mm; skew of g = the unsigned angle between the two axes, degrees;
  * thickness error of g = |t_b - t_g| in mm, t_b from the built IFC in metres, t_g = t_g_px / k_gt;
  * placement share = share of ground-truth walls matched with axis offset <= tol_axis (per group).
Openings (per class, Hungarian on segment IoU): IoU = 1-D overlap / union of the two segments
projected on the ground-truth segment's direction, for pairs within ``angle_deg`` whose mid-point
distance across the ground-truth line is at most the ground-truth host's thickness (0.3 m when
there is no host); a pair counts at IoU >= 0.5.  Host accuracy = share of matched built openings
(with a ground-truth host) whose built host wall took the ground-truth host wall in the wall match;
``host_accuracy_all`` uses every ground-truth opening with a host as the denominator.
Spaces (Hungarian on polygon IoU, a pair counts at IoU >= 0.5): space IoU = mean IoU of matched
pairs; name accuracy over matched pairs whose ground-truth room has a printed name, after casefold
and whitespace normalisation, built name = LongName, else Name.
Extent of walls and openings (added keys ``wall_extent`` and ``opening_geometry``; every other key unchanged):
  * end-point error along the axis of a matched main-group wall g = the distance, along g's axis, between each
    end of the reference axis of g and the corresponding end of b's axis, both projected on g's axis, mm at the
    true scale (two values per wall); wall length error = |L_b - L_ref| in mm.  The reference axis is g's axis as
    the builder writes it from the ground-truth state (``extent_ref``, from ``reference_extent``): the builder
    trims and extends wall ends at junctions, so a built wall reproduces the ground-truth state's axis only up to
    that convention, and an exact build then has zero error.  Without ``extent_ref`` the reference is g's own
    axis (the convention difference, up to half the thickness of the joining wall, then counts as error).  Both are reported over the one-to-one matches only (b took g and no
    other ground-truth wall of any group), because a built wall that takes a joined run of several ground-truth
    walls has no end of its own at the joints; ``one_to_one_n`` and ``matched_n`` give the share;
  * opening-centre offset of a matched door or window = the distance between the mid-points of the two
    segments, and opening width error = |L_b - L_g|, both mm at the true scale.
Storeys: the number of built storeys that hold elements against the number of plans in the
ground truth (one per map.json).  Scale error = 100 (k_built / k_gt - 1) in percent.

Wall groups: ground-truth walls are scored in three groups.  ``main`` = ordinary cut walls; the
main wall numbers (``walls``) and ``fully_correct`` use this group only.  ``curtain`` = curtain
walls (the sheet draws them as mullions and panels) and ``below_cut`` = walls whose cut part is
below_cut (low walls such as parapets, drawn as thin outlines): a drawing reader cannot be expected
to reproduce them as walls of the drawn thickness, so they are reported in ``groups`` (curtain:
count, recall, axis offset and placement share, no thickness error; below-cut: count and recall)
and left out of the main denominators.  All groups take part in the match, so a built wall that
took only curtain or below-cut walls is counted in ``n_built_other_groups`` and is neither
supported nor unsupported for the main precision.

Tolerances (dict, defaults in ``default_tolerances``): ``axis_mm`` = max(25 mm, one sheet pixel in
mm), so 1:100 and 1:200 at 300 dpi use 25 mm and 1:300 uses 25.4 mm; ``thickness_mm`` = the same
max(25 mm, one pixel); ``scale_pct`` = 2.0 (percent); ``angle_deg`` = 10; ``opening_iou`` = 0.5;
``space_iou`` = 0.5.  ``fully_correct`` = every main-group wall placed within tol_axis with
thickness within tol_thickness, every built wall of the main group supported, opening F1 = 1 for
both classes, host accuracy = 1, space F1 = 1, name accuracy = 1, storey count equal and
|scale error| <= tol_scale (the geometry tests at the true scale AND the scale test).

Pooling across sheets: ``score_ifc`` scores one sheet and returns the counts behind each share
(``walls.n_gt``, ``walls.placed_n``, ``walls.thickness_within_tol_n``, ``host_ok``, ``host_scored``).
The pooled value of host accuracy, placement share and thickness-within-tolerance share is the sum
of the numerators over the sum of the denominators across sheets (counts pooled); the sheet mean is
the unweighted mean of the per-sheet shares over the sheets where the share is defined.  Each
per-sheet result carries both keys (``host_accuracy_pooled``, ``host_accuracy_sheet_mean``, equal on
one sheet), and ``pool_ifc_scores`` returns both conventions for a list of per-sheet results:
``host_accuracy_pooled``, ``host_accuracy_sheet_mean``, ``placement_share_pooled``,
``placement_share_sheet_mean``, ``thickness_share_within_tol_pooled``,
``thickness_share_within_tol_sheet_mean`` and ``fully_correct_share``.  For pooling over any group
of sheets each result also carries ``walls.supported_n`` (built main-group walls supported),
``walls.thickness_err_mm_length_sum`` (sum over matched main-group walls of |thickness error| in mm
times the ground-truth wall length in sheet px), ``walls.matched_length_px`` (the summed length it is
weighted over; their ratio is ``thickness_err_mm.length_weighted_mean``), ``spaces.iou_sum`` and
``spaces.names_ok``; each ground-truth wall row of ``per_element`` carries ``length_px`` (sheet px).

Completeness counts (main group): ``walls.unmatched_gt_n`` = ground-truth walls that no built wall took
(``n_gt - matched``), ``walls.extra_built_n`` = built walls that are not supported (``n_built - supported_n``).
``host_all_n`` = ground-truth doors and windows with a host wall (the denominator of ``host_accuracy_all``, the
correct-host recall); the denominator of ``host_accuracy`` is ``host_scored`` (matched built openings whose
ground-truth opening has a host).  Tolerance sensitivity: ``walls.tolerance_sweep`` holds, for each nominal
tolerance in ``SWEEP_MM`` (10, 25 and 50 mm), the applied tolerance max(tol, one sheet pixel) and the main-group
walls placed within it and with thickness error within it, at the true scale (the 25 mm entry equals
``placed_n`` and ``thickness_within_tol_n`` under the default tolerances).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from ..build import geom as G
from ..build.ifc_reader import read_back
from ..build.state_from_map import state_from_map
from ..state import State


WALL_GROUPS = ("main", "curtain", "below_cut")
SWEEP_MM = (10.0, 25.0, 50.0)       # tolerance sensitivity: each applied as max(tol, one sheet pixel)


def wall_group(kind: str, part: str | None) -> str:
    """Scoring group of a ground-truth wall: 'curtain' (kind curtain), 'below_cut' (cut part
    below_cut, a low wall drawn as a thin outline), else 'main' (ordinary cut walls)."""
    if kind == "curtain":
        return "curtain"
    if part and "below" in part:
        return "below_cut"
    return "main"


def default_tolerances(px_per_m: float, scale_denominator: float | None = None) -> dict:
    """Default tolerances; lengths in mm.  Axis and thickness: max(25 mm, one sheet pixel in mm), so
    1:100 and 1:200 at 300 dpi use 25 mm and 1:300 uses 25.4 mm.  Scale: |scale error| <= 2 %."""
    px_mm = 1000.0 / px_per_m
    return {"axis_mm": max(25.0, px_mm), "thickness_mm": max(25.0, px_mm), "scale_pct": 2.0, "angle_deg": 10.0,
            "opening_iou": 0.5, "space_iou": 0.5}


def _norm_name(s: str | None) -> str | None:
    if s is None:
        return None
    return " ".join(str(s).split()).casefold()


def _stats(x: list[float]) -> dict:
    if not x:
        return {"n": 0, "median": None, "p90": None, "max": None, "mean": None}
    a = np.asarray(x, float)
    return {"n": int(len(a)), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
            "max": float(a.max()), "mean": float(a.mean())}


# ------------------------------------------------------------------ walls
def match_walls(gt: list[dict], built: list[dict], angle_deg: float = 10.0,
                gt_openings: list[dict] | None = None) -> dict:
    """Greedy coverage match (module docstring).  gt/built: [{id, a, b, t}] in sheet px.

    Returns {gt_id: {built, cover, offset_px}} and the per-built covered share.
    """
    out: dict[str, dict] = {}
    for g in gt:
        ug, _, Lg = G.seg_frame(g["a"], g["b"])
        best = None
        for b in built:
            ub, _, Lb = G.seg_frame(b["a"], b["b"])
            if Lg < 1e-9 or Lb < 1e-9 or G.angle_between(ug, ub) > angle_deg:
                continue
            off = max(G.perp_dist(g["a"], b["a"], b["b"]), G.perp_dist(g["b"], b["a"], b["b"]))
            if off > max(g["t"], b["t"]):
                continue
            s = sorted((G.project_t(g["a"], b["a"], b["b"]), G.project_t(g["b"], b["a"], b["b"])))
            cover = G.interval_overlap((s[0], s[1]), (0.0, Lb)) / Lg
            if cover < 0.5:
                continue
            inter = G.interval_overlap((s[0], s[1]), (0.0, Lb))
            iou1 = inter / (max(s[1], Lb) - min(s[0], 0.0))
            key = (round(off, 1), b.get("group", "main") != g.get("group", "main"), -round(iou1, 4))
            if best is None or key < best[0]:
                best = (key, b["id"], cover, off, (max(s[0], 0.0), min(s[1], Lb)))
        if best is not None:
            out[g["id"]] = {"built": best[1], "cover": best[2], "offset_px": best[3], "interval": best[4]}
    covered = {}
    for b in built:
        ub, _, Lb = G.seg_frame(b["a"], b["b"])
        ivs = [m["interval"] for m in out.values() if m["built"] == b["id"]]
        for o in gt_openings or []:
            uo, _, Lo = G.seg_frame(o["a"], o["b"])
            if Lo < 1e-9 or G.angle_between(uo, ub) > angle_deg:
                continue
            if max(G.perp_dist(o["a"], b["a"], b["b"]), G.perp_dist(o["b"], b["a"], b["b"])) > 0.5 * b["t"] + 1.0:
                continue
            s = sorted((G.project_t(o["a"], b["a"], b["b"]), G.project_t(o["b"], b["a"], b["b"])))
            if s[1] > 0.0 and s[0] < Lb:
                ivs.append((max(s[0], 0.0), min(s[1], Lb)))
        ivs = sorted(ivs)
        tot, cur = 0.0, None
        for lo, hi in ivs:
            if cur is None or lo > cur[1]:
                if cur is not None:
                    tot += cur[1] - cur[0]
                cur = [lo, hi]
            else:
                cur[1] = max(cur[1], hi)
        if cur is not None:
            tot += cur[1] - cur[0]
        covered[b["id"]] = tot / Lb if Lb > 1e-9 else 0.0
    return {"gt": out, "built_cover": covered}


def mean_axis_offset(g: dict, b: dict, interval: tuple[float, float]) -> float:
    """Mean of |d(s)| (px) over the overlap `interval` of b's axis (coordinates along b from b['a']), d(s) the
    signed distance of b's axis point at s from g's axis line (module docstring)."""
    ub, _, _ = G.seg_frame(b["a"], b["b"])
    _, ng, _ = G.seg_frame(g["a"], g["b"])
    a0, ga = np.asarray(b["a"], float), np.asarray(g["a"], float)
    s0, s1 = float(interval[0]), float(interval[1])
    d0 = float((a0 + ub * s0 - ga) @ ng)
    d1 = float((a0 + ub * s1 - ga) @ ng)
    if s1 - s0 <= 1e-9:
        return abs(d0)
    if d0 * d1 >= 0.0:
        return 0.5 * (abs(d0) + abs(d1))
    return (d0 * d0 + d1 * d1) / (2.0 * (abs(d0) + abs(d1)))


# ------------------------------------------------------------------ openings and spaces
def _seg_iou(g: dict, b: dict, angle_deg: float, reach_px: float) -> float:
    ug, ng, Lg = G.seg_frame(g["a"], g["b"])
    ub, _, Lb = G.seg_frame(b["a"], b["b"])
    if Lg < 1e-9 or Lb < 1e-9 or G.angle_between(ug, ub) > angle_deg:
        return 0.0
    mid = 0.5 * (np.asarray(b["a"], float) + np.asarray(b["b"], float))
    if G.perp_dist(mid, g["a"], g["b"]) > reach_px:
        return 0.0
    s = sorted((G.project_t(b["a"], g["a"], g["b"]), G.project_t(b["b"], g["a"], g["b"])))
    inter = G.interval_overlap((0.0, Lg), (s[0], s[1]))
    union = max(Lg, s[1]) - min(0.0, s[0])
    return inter / union if union > 1e-9 else 0.0


def _hungarian(M: np.ndarray, thr: float) -> list[tuple[int, int, float]]:
    if M.size == 0:
        return []
    r, c = linear_sum_assignment(-M)
    return [(int(i), int(j), float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= thr]


def _prf(tp: int, n_pred: int, n_gt: int) -> dict:
    p = tp / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    r = tp / n_gt if n_gt else (1.0 if n_pred == 0 else 0.0)
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"tp": tp, "n_built": n_pred, "n_gt": n_gt, "precision": p, "recall": r, "f1": f}


def _poly(pts) -> Polygon:
    pg = Polygon(pts)
    return pg if pg.is_valid else pg.buffer(0)


# ------------------------------------------------------------------ entry point
def reference_extent(gt_state: State, workdir: str | Path) -> dict[str, tuple[list[float], list[float]]]:
    """{ground-truth wall id: (a_px, b_px)} of the walls that the builder writes from the ground-truth state itself
    (one IFC wall per ground-truth wall; a joined run of several ground-truth walls is left out), for the extent
    scores of score_ifc (``extent_ref``)."""
    from ..build import build_ifc
    rb = read_back(build_ifc(gt_state, Path(workdir) / "reference.ifc").ifc_path)
    out = {}
    for w in rb["walls"]:
        ids = w.get("member_ids") or [w.get("element_id")]
        if len(ids) == 1 and ids[0] is not None and w["a_px"] is not None:
            out[str(ids[0])] = (w["a_px"], w["b_px"])
    return out


def score_ifc(built_ifc: str | Path, gt_map_json: str | Path | dict, gt_ifc: str | Path | None = None,
              tolerances: dict | None = None, gt_state: State | None = None,
              room_ignore: np.ndarray | None = None,
              extent_ref: dict[str, tuple] | None = None) -> dict[str, Any]:
    """Score a built IFC against the ground truth of one rendered sheet (rules in the module docstring).

    ``gt_state`` may be passed to reuse an already constructed ground truth (``state_from_map``).
    ``room_ignore``: the sheet's room ignore mask on the 1024 canvas (l5.eval.ignore); built spaces with
    more than half of their canvas pixels inside it are left out of the space match, precision and F1
    (``spaces.ignored`` counts them).
    Distances in the result are in millimetres unless the key says ``_px``.  Shares come with their
    counts so that several sheets can be pooled (``pool_ifc_scores``); on one sheet
    ``host_accuracy_pooled`` and ``host_accuracy_sheet_mean`` both equal ``host_accuracy``.
    """
    gt = gt_state or state_from_map(gt_map_json, ifc_path=gt_ifc)
    gp = gt.plans[0]
    k_gt = float(gp.scale.px_per_m)
    den = gt.contract.get("scale_denominator")
    tol = default_tolerances(k_gt, den)
    if tolerances:
        tol.update(tolerances)
    px_mm = 1000.0 / k_gt
    rb = read_back(built_ifc)
    k_of_storey = {s["globalid"]: float(s["px_per_m"]) for s in rb["storeys"] if s.get("px_per_m")}

    # walls ------------------------------------------------------------------------------------
    info = (gt.contract.get("element_info") or {}).get(gp.plan_id, {})
    gw = [{"id": w.id, "a": w.a, "b": w.b, "t": w.thickness_px, "globalid": w.globalid,
           "group": wall_group(w.kind, getattr(w, "part", None) or (info.get(w.id) or {}).get("part"))} for w in gp.walls]
    bw = [{"id": w["globalid"], "a": w["a_px"], "b": w["b_px"], "t": w["thickness_px"] or 0.0,
           "t_m": w["thickness_m"], "k": k_of_storey.get(w["storey"], k_gt), "kind": w.get("kind"),
           "group": wall_group(w["kind"], w.get("part"))}
          for w in rb["walls"] if w["a_px"] is not None]
    bw_by = {b["id"]: b for b in bw}
    gop = [{"a": o.a, "b": o.b} for o in gp.doors + gp.windows]
    mw = match_walls(gw, bw, tol["angle_deg"], gop)
    gw_len = {g["id"]: G.seg_frame(g["a"], g["b"])[2] for g in gw}
    acc = {k: {"offs": [], "terrs": [], "tw": [], "placed": 0, "thick_ok": 0, "n": 0, "len": 0.0,
               "offs_px": [], "terrs_px": [], "offs_d": [], "terrs_d": [], "placed_d": 0, "thick_ok_d": 0,
               "offs_end": [], "skew": []}
           for k in WALL_GROUPS}
    rows = []
    for g in gw:
        A = acc[g["group"]]
        A["n"] += 1
        A["len"] += gw_len[g["id"]]
        m = mw["gt"].get(g["id"])
        row = {"class": "wall", "group": g["group"], "gt_id": g["id"], "gt_globalid": g["globalid"],
               "built_globalid": None, "matched": False, "axis_offset_mm": None, "thickness_err_mm": None,
               "axis_offset_px": None, "thickness_err_px": None, "axis_offset_mm_delivered": None,
               "thickness_err_mm_delivered": None, "iou": None, "host_ok": None, "name_ok": None,
               "length_px": round(gw_len[g["id"]], 3), "offset_end_mm": None, "skew_deg": None}
        if m is not None:
            b = bw_by[m["built"]]
            # geometry in sheet pixels; the built thickness in px comes through the build's own affine
            t_b_m = b["t_m"] if b["t_m"] is not None else b["t"] / b["k"]
            t_b_px = b["t"] if b["t"] else t_b_m * b["k"]
            off_end_px = float(m["offset_px"])                                # the match's end-point figure
            off_px = mean_axis_offset(g, b, m["interval"])                     # length-weighted axis offset
            skew = G.angle_between(G.seg_frame(g["a"], g["b"])[0], G.seg_frame(b["a"], b["b"])[0])
            terr_px = abs(t_b_px - g["t"])
            off, terr = off_px * px_mm, terr_px * px_mm                       # true scale
            off_d = off_px * 1000.0 / b["k"]                                   # as delivered
            terr_d = abs(t_b_m - g["t"] / k_gt) * 1000.0
            A["offs"].append(off)
            A["offs_end"].append(off_end_px * px_mm)
            A["skew"].append(skew)
            A["terrs"].append(terr)
            A["offs_px"].append(off_px)
            A["terrs_px"].append(terr_px)
            A["offs_d"].append(off_d)
            A["terrs_d"].append(terr_d)
            A["tw"].append(gw_len[g["id"]])
            A["placed"] += off <= tol["axis_mm"]
            A["thick_ok"] += terr <= tol["thickness_mm"]
            A["placed_d"] += off_d <= tol["axis_mm"]
            A["thick_ok_d"] += terr_d <= tol["thickness_mm"]
            main = g["group"] == "main"
            sa, sb = sorted((G.project_t(b["a"], g["a"], g["b"]), G.project_t(b["b"], g["a"], g["b"])))
            Lb = G.seg_frame(b["a"], b["b"])[2]
            if extent_ref is not None:
                ref = extent_ref.get(str(g["id"]))
                if ref is not None:
                    ra, rb_ = sorted((G.project_t(ref[0], g["a"], g["b"]), G.project_t(ref[1], g["a"], g["b"])))
                    Lr = G.seg_frame(ref[0], ref[1])[2]
                    row.update(end_err_a_mm=round(abs(sa - ra) * px_mm, 3), end_err_b_mm=round(abs(sb - rb_) * px_mm, 3),
                               length_err_mm=round(abs(Lb - Lr) * px_mm, 3),
                               end_err_a_mm_delivered=round(abs(sa - ra) * 1000.0 / b["k"], 3),
                               end_err_b_mm_delivered=round(abs(sb - rb_) * 1000.0 / b["k"], 3),
                               length_err_mm_delivered=round(abs(Lb / b["k"] - Lr / k_gt) * 1000.0, 3))
            else:
                L0 = gw_len[g["id"]]
                row.update(end_err_a_mm=round(abs(sa) * px_mm, 3),
                           end_err_b_mm=round(abs(sb - L0) * px_mm, 3),
                           length_err_mm=round(abs(Lb - L0) * px_mm, 3),
                           end_err_a_mm_delivered=round(abs(sa) * 1000.0 / b["k"], 3),
                           end_err_b_mm_delivered=round(abs(sb - L0) * 1000.0 / b["k"], 3),
                           length_err_mm_delivered=round(abs(Lb / b["k"] - L0 / k_gt) * 1000.0, 3))
            row.update(built_globalid=b["id"], matched=True, axis_offset_mm=round(off, 3),
                       thickness_err_mm=round(terr, 3) if main else None, axis_offset_px=round(off_px, 3),
                       thickness_err_px=round(terr_px, 3) if main else None,
                       axis_offset_mm_delivered=round(off_d, 3),
                       thickness_err_mm_delivered=round(terr_d, 3) if main else None, iou=round(m["cover"], 4),
                       offset_end_mm=round(off_end_px * px_mm, 3), skew_deg=round(skew, 4))
        rows.append(row)
    # built walls: supported (cover >= 0.5 and at least one main-group wall taken), other-group only
    # (taken only curtain or below-cut walls: outside the precision denominator), or unsupported
    grp_of = {g["id"]: g["group"] for g in gw}
    taken: dict[str, set] = {}
    for gid, m in mw["gt"].items():
        taken.setdefault(m["built"], set()).add(grp_of[gid])
    supported = other_only = 0
    other_by: dict[str, int] = {}
    for b in bw:
        cov = mw["built_cover"].get(b["id"], 0.0)
        gs = taken.get(b["id"], set())
        if gs and "main" not in gs:
            other_only += 1
            key = f"{b.get('kind') or 'wall'}:{'+'.join(sorted(gs))}"
            other_by[key] = other_by.get(key, 0) + 1
        elif cov >= 0.5:
            supported += 1
        else:
            rows.append({"class": "wall", "group": "main", "gt_id": None, "gt_globalid": None,
                         "built_globalid": b["id"], "matched": False, "axis_offset_mm": None,
                         "thickness_err_mm": None, "axis_offset_px": None, "thickness_err_px": None,
                         "axis_offset_mm_delivered": None, "thickness_err_mm_delivered": None,
                         "iou": round(cov, 4), "host_ok": None, "name_ok": None, "length_px": None})
    M_ = acc["main"]
    n_g = M_["n"]
    n_b = len(bw) - other_only
    lw_mean = float(np.average(M_["terrs"], weights=M_["tw"])) if M_["terrs"] else None
    lw_mean_d = float(np.average(M_["terrs_d"], weights=M_["tw"])) if M_["terrs_d"] else None
    walls = {"group": "main (ordinary cut walls)", "n_gt": n_g, "n_built": n_b, "n_built_other_groups": other_only,
             "n_built_all": len(bw), "n_built_other_by": other_by,
             "matched": len(M_["offs"]),
             "recall": len(M_["offs"]) / n_g if n_g else 1.0,
             "recall_length": (sum(M_["tw"]) / M_["len"]) if M_["len"] else 1.0,
             "precision": supported / n_b if n_b else (1.0 if n_g == 0 else 0.0),
             "axis_offset_mm": _stats(M_["offs"]),
             "axis_offset_end_mm": _stats(M_["offs_end"]), "skew_deg": _stats(M_["skew"]),
             "thickness_err_mm": {**_stats(M_["terrs"]), "length_weighted_mean": lw_mean},
             "thickness_share_within_tol": M_["thick_ok"] / n_g if n_g else 1.0,
             "placement_share": M_["placed"] / n_g if n_g else 1.0,
             "placed_n": M_["placed"], "thickness_within_tol_n": M_["thick_ok"],
             "axis_offset_px": _stats(M_["offs_px"]), "thickness_err_px": _stats(M_["terrs_px"]),
             "axis_offset_mm_delivered": _stats(M_["offs_d"]),
             "thickness_err_mm_delivered": {**_stats(M_["terrs_d"]), "length_weighted_mean": lw_mean_d},
             "placement_delivered": M_["placed_d"] / n_g if n_g else 1.0,
             "thickness_within_tol_delivered": M_["thick_ok_d"] / n_g if n_g else 1.0,
             "placed_delivered_n": M_["placed_d"], "thickness_within_tol_delivered_n": M_["thick_ok_d"],
             "supported_n": supported,
             "thickness_err_mm_length_sum": float(np.dot(M_["terrs"], M_["tw"])) if M_["terrs"] else 0.0,
             "matched_length_px": float(sum(M_["tw"])),
             "unmatched_gt_n": n_g - len(M_["offs"]), "extra_built_n": n_b - supported,
             "tolerance_sweep": {f"{t:g}": {"tol_mm": max(t, px_mm),
                                            "placed_n": int(sum(o <= max(t, px_mm) for o in M_["offs"])),
                                            "thickness_ok_n": int(sum(e <= max(t, px_mm) for e in M_["terrs"]))}
                                 for t in SWEEP_MM}}
    C, Bc = acc["curtain"], acc["below_cut"]
    groups = {"curtain": {"n_gt": C["n"], "matched": len(C["offs"]),
                          "recall": len(C["offs"]) / C["n"] if C["n"] else None,
                          "axis_offset_mm": _stats(C["offs"]), "axis_offset_px": _stats(C["offs_px"]),
                          "placement_share": C["placed"] / C["n"] if C["n"] else None},
              "below_cut": {"n_gt": Bc["n"], "matched": len(Bc["offs"]),
                            "recall": len(Bc["offs"]) / Bc["n"] if Bc["n"] else None}}
    gt_walls_of_built: dict[str, set] = {}
    for gid, m in mw["gt"].items():
        gt_walls_of_built.setdefault(m["built"], set()).add(gid)
    ends, lens, n_main_matched = [], [], 0
    for row in rows:
        if row.get("class") != "wall" or not row.get("matched") or row.get("group") != "main":
            continue
        n_main_matched += 1
        row["one_to_one"] = len(gt_walls_of_built.get(row["built_globalid"], ())) == 1
        if row["one_to_one"] and row.get("end_err_a_mm") is not None:
            ends += [row["end_err_a_mm"], row["end_err_b_mm"]]
            lens.append(row["length_err_mm"])
    wall_extent = {"matched_n": n_main_matched, "one_to_one_n": sum(bool(r.get("one_to_one")) for r in rows),
                   "scored_n": len(lens), "reference": "builder axis" if extent_ref is not None else "ground-truth axis",
                   "end_err_mm": _stats(ends),
                   "length_err_mm": _stats(lens), "end_err_sum_mm": float(sum(ends)),
                   "length_err_sum_mm": float(sum(lens))}

    # openings ---------------------------------------------------------------------------------
    t_of = {w.id: w.thickness_px for w in gp.walls}
    op_res, host_ok, host_n = {}, 0, 0
    centre_offs, width_errs = [], []
    host_all_n = 0
    for cls, key, items in (("IfcDoor", "door", gp.doors), ("IfcWindow", "window", gp.windows)):
        go = [{"id": o.id, "a": o.a, "b": o.b, "host": o.host_wall, "globalid": o.globalid} for o in items]
        bo = [o for o in rb["openings"] if o["ifc_class"] == cls and o["a_px"] is not None]
        bo = [{"id": o["globalid"], "a": o["a_px"], "b": o["b_px"], "host": o["host_globalid"]} for o in bo]
        M = np.zeros((len(go), len(bo)))
        for i, g in enumerate(go):
            reach = t_of.get(g["host"], 0.3 * k_gt) if g["host"] else 0.3 * k_gt
            for j, b in enumerate(bo):
                M[i, j] = _seg_iou(g, b, tol["angle_deg"], reach)
        pairs = _hungarian(M, tol["opening_iou"])
        op_res[key] = _prf(len(pairs), len(bo), len(go))
        host_all_n += sum(1 for g in go if g["host"])
        matched_g = set()
        for i, j, iou in pairs:
            g, b = go[i], bo[j]
            matched_g.add(i)
            mg = 0.5 * (np.asarray(g["a"], float) + np.asarray(g["b"], float))
            mb = 0.5 * (np.asarray(b["a"], float) + np.asarray(b["b"], float))
            c_off = float(np.linalg.norm(mg - mb)) * px_mm
            w_err = abs(G.seg_frame(b["a"], b["b"])[2] - G.seg_frame(g["a"], g["b"])[2]) * px_mm
            centre_offs.append(c_off)
            width_errs.append(w_err)
            ok = None
            if g["host"]:
                ok = b["host"] is not None and g["host"] in gt_walls_of_built.get(b["host"], set())
                host_n += 1
                host_ok += bool(ok)
            rows.append({"class": key, "gt_id": g["id"], "gt_globalid": g["globalid"], "built_globalid": b["id"],
                         "matched": True, "axis_offset_mm": None, "thickness_err_mm": None, "iou": round(iou, 4),
                         "host_ok": ok, "name_ok": None, "centre_offset_mm": round(c_off, 3),
                         "width_err_mm": round(w_err, 3)})
        for i, g in enumerate(go):
            if i not in matched_g:
                rows.append({"class": key, "gt_id": g["id"], "gt_globalid": g["globalid"], "built_globalid": None,
                             "matched": False, "axis_offset_mm": None, "thickness_err_mm": None, "iou": None,
                             "host_ok": False if g["host"] else None, "name_ok": None})
        used = {j for _, j, _ in pairs}
        for j, b in enumerate(bo):
            if j not in used:
                rows.append({"class": key, "gt_id": None, "gt_globalid": None, "built_globalid": b["id"],
                             "matched": False, "axis_offset_mm": None, "thickness_err_mm": None, "iou": None,
                             "host_ok": None, "name_ok": None})
    tp = op_res["door"]["tp"] + op_res["window"]["tp"]
    pooled = _prf(tp, op_res["door"]["n_built"] + op_res["window"]["n_built"],
                  op_res["door"]["n_gt"] + op_res["window"]["n_gt"])

    # spaces -----------------------------------------------------------------------------------
    gs = [(r.id, _poly(r.polygon), r.name, r.globalid) for r in gp.rooms]
    bs = [(s["globalid"], _poly(s["polygon_px"]), s["long_name"] or s["name"]) for s in rb["spaces"]
          if s["polygon_px"] is not None and len(s["polygon_px"]) >= 3]
    n_ign = 0
    if room_ignore is not None and bs:
        from shapely.affinity import scale as _scale
        from ..io import canvas_scale
        from ..raster import raster_centres
        from .ignore import IGNORE_SHARE, share_inside
        cs = canvas_scale(gt.sheet["size_px"])
        keep = [share_inside(raster_centres(_scale(pb, cs, cs, origin=(0, 0)), room_ignore.shape[::-1]),
                             room_ignore) <= IGNORE_SHARE for _, pb, _ in bs]
        n_ign = len(bs) - sum(keep)
        bs = [b for b, k in zip(bs, keep) if k]
    M = np.zeros((len(gs), len(bs)))
    for i, (_, pg, _, _) in enumerate(gs):
        for j, (_, pb, _) in enumerate(bs):
            if pg.intersects(pb):
                inter = pg.intersection(pb).area
                M[i, j] = inter / (pg.area + pb.area - inter) if inter > 0 else 0.0
    pairs = _hungarian(M, tol["space_iou"])
    ious = [iou for _, _, iou in pairs]
    name_n = name_ok = 0
    matched_g = set()
    for i, j, iou in pairs:
        matched_g.add(i)
        gname = gs[i][2]
        ok = None
        if gname is not None:
            ok = _norm_name(bs[j][2]) == _norm_name(gname)
            name_n += 1
            name_ok += bool(ok)
        rows.append({"class": "space", "gt_id": gs[i][0], "gt_globalid": gs[i][3], "built_globalid": bs[j][0],
                     "matched": True, "axis_offset_mm": None, "thickness_err_mm": None, "iou": round(iou, 4),
                     "host_ok": None, "name_ok": ok})
    for i, g in enumerate(gs):
        if i not in matched_g:
            rows.append({"class": "space", "gt_id": g[0], "gt_globalid": g[3], "built_globalid": None,
                         "matched": False, "axis_offset_mm": None, "thickness_err_mm": None, "iou": None,
                         "host_ok": None, "name_ok": False if g[2] is not None else None})
    spaces = {**_prf(len(pairs), len(bs), len(gs)), "iou": _stats(ious), "iou_sum": float(sum(ious)),
              "name_accuracy": name_ok / name_n if name_n else None, "names_scored": name_n, "names_ok": name_ok,
              "ignored": n_ign}

    # storeys and scale ------------------------------------------------------------------------
    used_storeys = {e["storey"] for e in rb["walls"] + rb["openings"] + rb["spaces"] + rb["columns"]} - {None}
    st_used = [s for s in rb["storeys"] if s["globalid"] in used_storeys] or rb["storeys"]
    k_b = [float(s["px_per_m"]) for s in st_used if s.get("px_per_m")]
    scale_err = [100.0 * (k / k_gt - 1.0) for k in k_b]
    scale_err_pct = max(scale_err, key=abs) if scale_err else None
    storeys = {"built": len(st_used), "gt": len(gt.plans), "ok": len(st_used) == len(gt.plans)}

    host_acc = host_ok / host_n if host_n else None
    fully = bool(
        walls["placement_share"] == 1.0 and walls["thickness_share_within_tol"] == 1.0 and walls["precision"] == 1.0
        and op_res["door"]["f1"] == 1.0 and op_res["window"]["f1"] == 1.0
        and (host_acc is None or host_acc == 1.0)
        and spaces["f1"] == 1.0 and (spaces["name_accuracy"] is None or spaces["name_accuracy"] == 1.0)
        and storeys["ok"] and scale_err_pct is not None and abs(scale_err_pct) <= tol["scale_pct"])
    return {"built_ifc": str(built_ifc), "gt_map_json": gt.contract.get("map_json"), "px_mm": px_mm,
            "tolerances": tol, "walls": walls, "groups": groups, "openings": {**op_res, "pooled": pooled},
            "host_accuracy": host_acc, "host_ok": host_ok, "host_scored": host_n,
            "host_accuracy_pooled": host_acc, "host_accuracy_sheet_mean": host_acc,
            "host_accuracy_all": host_ok / host_all_n if host_all_n else None, "host_all_n": host_all_n,
            "spaces": spaces, "storeys": storeys, "scale_error_pct": scale_err_pct,
            "fully_correct": fully, "per_element": rows, "wall_extent": wall_extent,
            "opening_geometry": {"matched_n": len(centre_offs), "centre_offset_mm": _stats(centre_offs),
                                 "width_err_mm": _stats(width_errs), "centre_offset_sum_mm": float(sum(centre_offs)),
                                 "width_err_sum_mm": float(sum(width_errs))}}


CSV_FIELDS = ["class", "group", "gt_id", "gt_globalid", "built_globalid", "matched", "axis_offset_mm",
              "thickness_err_mm", "axis_offset_px", "thickness_err_px", "axis_offset_mm_delivered",
              "thickness_err_mm_delivered", "iou", "host_ok", "name_ok"]


def pool_ifc_scores(scores: list[dict]) -> dict[str, Any]:
    """Pool per-sheet ``score_ifc`` results.  ``*_pooled`` = sum of numerators / sum of denominators
    across sheets (counts pooled); ``*_sheet_mean`` = unweighted mean of the per-sheet shares over the
    sheets where the share is defined (host accuracy is undefined on a sheet with no scored host).
    A value is None when no sheet defines it.  Main wall group only, as in ``score_ifc``."""
    def pooled(num, den):
        d = sum(den)
        return sum(num) / d if d else None

    def mean(x):
        x = [v for v in x if v is not None]
        return float(np.mean(x)) if x else None

    W = [s["walls"] for s in scores]
    return {"sheets": len(scores),
            "host_accuracy_pooled": pooled([s["host_ok"] for s in scores], [s["host_scored"] for s in scores]),
            "host_accuracy_sheet_mean": mean([s["host_accuracy"] for s in scores]),
            "host_ok": sum(s["host_ok"] for s in scores), "host_scored": sum(s["host_scored"] for s in scores),
            "placement_share_pooled": pooled([w["placed_n"] for w in W], [w["n_gt"] for w in W]),
            "placement_share_sheet_mean": mean([w["placement_share"] if w["n_gt"] else None for w in W]),
            "thickness_share_within_tol_pooled": pooled([w["thickness_within_tol_n"] for w in W], [w["n_gt"] for w in W]),
            "placement_delivered_pooled": pooled([w["placed_delivered_n"] for w in W], [w["n_gt"] for w in W]),
            "thickness_within_tol_delivered_pooled": pooled([w["thickness_within_tol_delivered_n"] for w in W],
                                                            [w["n_gt"] for w in W]),
            "thickness_share_within_tol_sheet_mean": mean([w["thickness_share_within_tol"] if w["n_gt"] else None
                                                           for w in W]),
            "walls_n_gt": sum(w["n_gt"] for w in W),
            "fully_correct_share": mean([float(s["fully_correct"]) for s in scores])}


def write_element_csv(score: dict, path: str | Path) -> None:
    """One row per ground-truth element and per unmatched built element (columns ``CSV_FIELDS``)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in score["per_element"]:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})


# ------------------------------------------------------------------ render-back wall mask
def wall_polygons_px(map_json: dict | str | Path, to_sheet: np.ndarray | None = None) -> list[Polygon]:
    """wall_outline polygons of a map.json (all parts), optionally mapped to another sheet frame.

    ``to_sheet``: 2 x 3 affine from this map's MODEL frame to the target sheet's pixels; the map's
    pixels are first taken to model metres with its ``px_to_model``.
    """
    m = json.loads(Path(map_json).read_text()) if not isinstance(map_json, dict) else map_json
    T = None
    if to_sheet is not None:
        A = np.asarray(m["sheet"]["px_to_model"], float)
        B = np.asarray(to_sheet, float)
        T = (A, B)
    out = []
    for p in m["primitives"]:
        if p["kind"] != "wall_outline":
            continue
        rings = [np.asarray(p["points_px"], float)] + [np.asarray(h, float) for h in p.get("holes_px") or []]
        if T is not None:
            A, B = T
            rings = [(r @ A[:, :2].T + A[:, 2]) @ B[:, :2].T + B[:, 2] for r in rings]
        out.append(Polygon(rings[0], rings[1:]))
    return out


def raster_iou(polys_a: list[Polygon], polys_b: list[Polygon], size: tuple[int, int]) -> dict:
    """Pixel IoU of two polygon sets rasterised on a W x H grid (pixel centres, cv2.fillPoly, 1/16 px)."""
    import cv2
    W, H = size

    def mask(polys):
        m = np.zeros((H, W), np.uint8)
        for pg in polys:
            for g in G.polys_of(pg if pg.is_valid else pg.buffer(0)):
                ext = np.round((np.asarray(g.exterior.coords) - 0.5) * 16).astype(np.int32)
                cv2.fillPoly(m, [ext], 1, lineType=cv2.LINE_8, shift=4)
                for h in g.interiors:
                    hh = np.round((np.asarray(h.coords) - 0.5) * 16).astype(np.int32)
                    cv2.fillPoly(m, [hh], 0, lineType=cv2.LINE_8, shift=4)
        return m.astype(bool)

    a, b = mask(polys_a), mask(polys_b)
    inter = int(np.logical_and(a, b).sum())
    uni = int(np.logical_or(a, b).sum())
    return {"iou": inter / uni if uni else 1.0, "gt_px": int(a.sum()), "re_px": int(b.sum()),
            "only_gt_px": int(np.logical_and(a, ~b).sum()), "only_re_px": int(np.logical_and(b, ~a).sum()),
            "masks": (a, b)}


def _main(argv: list[str] | None = None) -> int:
    """python -m l5.eval.ifc_level <built.ifc> <gt map.json> [--gt-ifc src.ifc] [--csv out.csv] [--json out.json]"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m l5.eval.ifc_level")
    ap.add_argument("built_ifc")
    ap.add_argument("gt_map_json")
    ap.add_argument("--gt-ifc")
    ap.add_argument("--tolerances", help="JSON file overriding the default tolerances")
    ap.add_argument("--csv")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    tol = json.loads(Path(a.tolerances).read_text()) if a.tolerances else None
    sc = score_ifc(a.built_ifc, a.gt_map_json, a.gt_ifc, tol)
    if a.csv:
        write_element_csv(sc, a.csv)
    summary = {k: v for k, v in sc.items() if k != "per_element"}
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
