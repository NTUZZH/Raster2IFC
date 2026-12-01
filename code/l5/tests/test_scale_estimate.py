"""Drawing-scale estimator from several cues (l5/measure/scale_estimate.py, scripts/scale_estimate_run.py)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from l5.measure import scale_estimate as se

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _wall(i, a, b, t_m, k, measured=True):
    t = t_m * k
    g = {"path": "measured", "t_measured_px": t} if measured else {"path": "fallback_ratio", "t_measured_px": 0.0}
    return {"id": f"w{i}", "a": a, "b": b, "thickness_px": t, "kind": "wall", "guard": g}


def synth_plan(k: float, door_m: float = 0.90, ext_m: float = 0.30, int_m: float = 0.12, basis: str = "none",
               k_read: float | None = None, extra_doors: list[float] = ()) -> dict:
    """A 12 m x 8 m storey drawn at k px/m: four exterior walls, three interior walls, six doors, four windows and
    four rooms; every wall carries a guard measurement equal to its drawn thickness."""
    W, H = 12.0 * k, 8.0 * k
    x0, y0 = 100.0, 100.0
    P = lambda x, y: [x0 + x * k, y0 + y * k]  # noqa: E731
    walls = [_wall(0, P(0, 0), P(12, 0), ext_m, k), _wall(1, P(12, 0), P(12, 8), ext_m, k),
             _wall(2, P(12, 8), P(0, 8), ext_m, k), _wall(3, P(0, 8), P(0, 0), ext_m, k),
             _wall(4, P(6, 0), P(6, 8), int_m, k), _wall(5, P(0, 4), P(6, 4), int_m, k),
             _wall(6, P(6, 4), P(12, 4), int_m, k)]
    doors = []
    for j, (x, y, horiz) in enumerate([(2, 4, True), (8, 4, True), (6, 2, False), (6, 6, False), (3, 8, True),
                                       (9, 0, True)]):
        a = P(x, y)
        b = P(x + door_m, y) if horiz else P(x, y + door_m)
        doors.append({"id": f"d{j}", "a": a, "b": b, "host_wall": None})
    for j, wm in enumerate(extra_doors):
        doors.append({"id": f"dx{j}", "a": P(1, 4), "b": P(1 + wm, 4), "host_wall": None})
    wins = [{"id": f"n{j}", "a": P(x, 0), "b": P(x + 1.6, 0), "host_wall": "w0"} for j, x in enumerate((1, 4, 7, 10))]
    rooms = [{"id": f"r{j}", "name": None, "outdoor": False,
              "polygon": [P(x, y), P(x + 6, y), P(x + 6, y + 4), P(x, y + 4)]} for j, (x, y) in
             enumerate([(0, 0), (6, 0), (0, 4), (6, 4)])]
    return {"plan_id": "p0", "building_box_px": [x0, y0, x0 + W, y0 + H], "storey_name": None,
            "scale": {"px_per_m": k_read, "basis": basis, "confidence": "none", "note": None},
            "walls": walls, "doors": doors, "windows": wins, "rooms": rooms, "columns": []}


def test_code_cues_recover_scale_and_scale_with_the_drawing():
    e1 = se.estimate_scale(synth_plan(60.0), use=("doors", "walls", "windows", "rooms"))
    e2 = se.estimate_scale(synth_plan(120.0), use=("doors", "walls", "windows", "rooms"))
    assert abs(e1.px_per_m / 60.0 - 1) < 0.10
    assert abs(e2.px_per_m / e1.px_per_m / 2.0 - 1) < 0.01       # a drawing twice as large gives twice the scale
    assert e1.lo < 60.0 < e1.hi and e1.source == "estimate"
    assert set(e1.cues) == {"doors", "walls", "windows", "rooms"}
    assert e1.counts["doors"] == 6 and e1.counts["walls"] == 7


def test_scale_bar_reading_dominates_and_door_reading_does_not():
    k = 59.055118
    sb = se.estimate_scale(synth_plan(k, door_m=1.10, basis="scalebar", k_read=k))
    assert abs(sb.px_per_m / k - 1) < 0.003
    # a door reading 2x off is overruled by the code cues
    dr = se.estimate_scale(synth_plan(k, basis="doors", k_read=2 * k))
    assert abs(dr.px_per_m / k - 1) < 0.15


def test_double_door_is_an_outlier():
    k = 80.0
    base = se.estimate_scale(synth_plan(k), use=("doors",)).px_per_m
    wide = se.estimate_scale(synth_plan(k, extra_doors=[1.8]), use=("doors",)).px_per_m
    assert abs(wide / base - 1) < 0.03


def test_no_cue_falls_back_to_model_then_builder_default():
    p = synth_plan(50.0, basis="doors", k_read=55.0)
    for key in ("doors", "windows", "rooms", "walls"):
        p[key] = []
    e = se.estimate_scale(p, use=("doors", "walls", "windows", "rooms"))
    assert e.source == "model" and e.px_per_m == 55.0
    p["scale"] = {"px_per_m": None, "basis": "none"}
    e = se.estimate_scale(p)
    assert e.source == "fallback" and e.px_per_m == pytest.approx(se.FALLBACK_PX_PER_M)
    assert se.model_loglik(55.0, "none", se.theta_grid(se.load_priors()), se.load_priors()) is None


def test_exterior_shares_find_the_perimeter():
    sh = se.exterior_shares(synth_plan(60.0))
    assert all(s >= 0.5 for s in sh[:4])
    assert all(s < 0.5 for s in sh[4:])


def test_unusable_guard_readings_are_ignored():
    p = synth_plan(60.0)
    p["walls"][4]["guard"] = {"path": "fallback_metres", "t_measured_px": 0.1}
    assert [i for i, _ in se.measured_walls(p)] == [0, 1, 2, 3, 5, 6]


def test_quantity_rescale_reproduces_delivered_and_true_columns():
    from scale_estimate_run import quantity_rows
    kt, kf = 59.055118, 70.0
    q = {"plan_id": "b_s1_tier0_200_clean", "building": "b", "tier": "tier0", "scale": "200",
         "spaces_complete": "True", "gt_envelope_length": "40", "px_per_m_true": str(kt), "px_per_m_file": str(kf)}
    for qk, d in (("area", 2), ("envelope_area", 1), ("envelope_thickness", 1), ("wall_length", 1),
                  ("interior_area", 1)):
        q[f"gt_{qk}"], q[f"built_{qk}_true"] = "10.0", "11.0"
        q[f"built_{qk}_delivered"] = str(11.0 * (kt / kf) ** d)
    est = {q["plan_id"]: {"k_combined": str(kt), "k_code": str(2 * kt), "k_model": str(kf)}}
    (r,) = quantity_rows([q], est)
    assert abs(r["rescale_check_area"]) < 1e-9 and abs(r["rescale_check_wall_length"]) < 1e-9
    assert r["err_area_combined"] == pytest.approx(r["err_area_true"])
    assert r["built_area_code"] == pytest.approx(11.0 / 4.0)
    assert r["built_wall_length_code"] == pytest.approx(11.0 / 2.0)
