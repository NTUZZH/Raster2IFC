"""Thickness guard (l5.measure) on synthetic sheets: solid bands (scan mode), renderer-style outlined and
hatched bands and cavity walls (drafting mode), the decision rule and the auto mode."""
import numpy as np
import pytest

from l5.measure import choose_mode, guard, load_params
from l5.state import validate_state

from synth_sheets import OUTLINE, blank, gray, outlined_band, plan_of, solid_band, state_of

P = load_params()


def _solid_sheet(t=20):
    im, d = blank()
    solid_band(d, 100, 540, 240, t)
    return gray(im)


def test_params_carry_notes_and_hash():
    import json
    from l5.measure import PARAMS_PATH
    raw = json.loads(PARAMS_PATH.read_text())
    for blk in ("raster", "scan", "drafting", "auto", "fallback"):
        for k, v in raw[blk].items():
            assert set(v) == {"value", "note"} and v["note"], (blk, k)
    assert len(P["_sha1"]) == 40


def test_scan_measures_solid_band_within_1px_and_keeps_model_inside_window():
    g = _solid_sheet(20)
    out = guard(plan_of(walls=[((100, 240), (540, 240), 18.0)]), g, "scan", P)
    w = out.walls[0]
    assert abs(w.guard["t_measured_px"] - 20.0) <= 1.0
    assert w.guard["path"] == "kept_ratio" and w.thickness_source == "model"
    assert w.thickness_px == 18.0 and w.thickness_model_px == 18.0
    assert w.guard["n_valid"] >= 5


def test_scan_replaces_model_outside_window():
    g = _solid_sheet(20)
    for t0 in (12.0, 45.0):                       # ratio 1.67 and 0.44
        out = guard(plan_of(walls=[((100, 240), (540, 240), t0)]), g, "scan", P)
        w = out.walls[0]
        assert w.guard["path"] == "measured", w.guard
        assert w.thickness_source == "measured" and abs(w.thickness_px - 20.0) <= 1.0
        assert w.thickness_model_px == t0
        assert w.a == [100.0, 240.0]              # scan mode never moves the axis


def test_scan_keeps_model_when_rest_of_band_holds_light_layer():
    im, d = blank()
    solid_band(d, 100, 540, 230, 8)               # hatched leaf
    for x in range(105, 540, 9):                  # light insulation layer: small circles beside the leaf
        d.ellipse([x, 237, x + 4, 241], outline=150)
    out = guard(plan_of(walls=[((100, 238), (540, 238), 24.0)]), gray(im), "scan", P)
    assert out.walls[0].thickness_source == "model", out.walls[0].guard


def test_scan_fallback_paths():
    g = _solid_sheet(20)
    out = guard(plan_of(walls=[((100, 240), (130, 240), 20.0), ((10, 10), (10, 10), 20.0),
                               ((100, 400), (540, 400), 20.0)]), g, "scan", P)
    paths = [w.guard["path"] for w in out.walls]
    assert paths[0] == "fallback_short"
    assert paths[1] == "fallback_degenerate"
    assert paths[2] == "fallback_few_stations"   # blank paper under the axis
    assert all(w.thickness_source == "model" for w in out.walls)


def test_drafting_measures_outlined_hatched_band_and_recentres():
    im, d = blank()
    outlined_band(d, 100, 540, 240, 20)
    g = gray(im)
    out = guard(plan_of(walls=[((100, 243), (540, 243), 30.0)]), g, "drafting", P)
    w = out.walls[0]
    assert w.guard["path"] == "measured" and w.thickness_source == "measured"
    assert abs(w.thickness_px - 20.0) <= 1.5, w.guard
    assert abs(w.guard["band_px"] - (20.0 + OUTLINE)) <= 1.5
    assert abs(w.a[1] - 240.0) <= 1.0 and abs(w.b[1] - 240.0) <= 1.0       # axis moved onto the band centre
    assert w.guard["axis_model"] == [[100.0, 243.0], [540.0, 243.0]]


def test_drafting_splits_cavity_wall_into_leaves():
    im, d = blank()
    outlined_band(d, 100, 540, 228, 12)
    outlined_band(d, 100, 540, 262, 12)
    g = gray(im)
    pl = plan_of(walls=[((100, 245), (540, 245), 46.0), ((40, 40), (40, 400), 10.0)])
    out = guard(pl, g, "drafting", P)
    assert len(out.walls) == 3
    w0, extra = out.walls[0], out.walls[2]
    assert w0.id == "w0" and extra.id == "w2" and extra.guard["split_from"] == "w0"
    assert w0.guard["path"] == "leaves" and w0.guard["n_leaves"] == 2
    ys = sorted([w0.a[1], extra.a[1]])
    assert abs(ys[0] - 228) <= 1.5 and abs(ys[1] - 262) <= 1.5
    assert abs(w0.thickness_px - 12) <= 1.5 and abs(extra.thickness_px - 12) <= 1.5
    validate_state(state_of(out))


def test_auto_mode():
    im, d = blank()
    outlined_band(d, 100, 540, 240, 20)
    mode, ev = choose_mode(gray(im), plan_of(walls=[((100, 240), (540, 240), 26.0)]), P)
    assert mode == "drafting", ev
    rng = np.random.default_rng(0)
    g = _solid_sheet(20).astype(float)
    g[300:420, 100:500] = 225                     # grey room fill of a coloured scan
    g = np.clip(g + rng.normal(0, 6, g.shape), 0, 255).astype(np.uint8)
    mode, ev = choose_mode(g, plan_of(walls=[((100, 240), (540, 240), 20.0)]), P)
    assert mode == "scan", ev
    out = guard(plan_of(walls=[((100, 240), (540, 240), 12.0)]), g, "auto", P)
    assert out.walls[0].guard["mode"] == "scan" and "auto" in out.walls[0].guard


def test_guard_does_not_modify_input_and_is_deterministic():
    g = _solid_sheet(20)
    pl = plan_of(walls=[((100, 240), (540, 240), 12.0)])
    a = guard(pl, g, "scan", P)
    b = guard(pl, g, "scan", P)
    assert pl.walls[0].thickness_px == 12.0 and pl.walls[0].guard is None
    assert a.walls[0].guard == b.walls[0].guard


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        guard(plan_of(walls=[((100, 240), (540, 240), 20.0)]), _solid_sheet(), "photo", P)


def test_guard_always_replaces_every_measurable_wall():
    """Ablation switch (Params.guard_always / always_replace): a wall the default rule keeps (inside the keep
    window in scan mode, under the dead band in drafting mode) takes its measurement; unmeasurable walls keep
    the model value; the default parameters are unchanged."""
    from l5.pipeline import Params
    assert "always_replace" not in P["scan"] and "always_replace" not in P["drafting"]
    PA = Params(guard_always=True).loaded()["guard"]
    assert PA["scan"]["always_replace"] and PA["drafting"]["always_replace"] and PA["_sha1"] != P["_sha1"]
    assert Params().loaded()["guard"]["_sha1"] == P["_sha1"]
    g = _solid_sheet(20)
    walls = [((100, 240), (540, 240), 18.0), ((100, 400), (540, 400), 20.0)]
    kept = guard(plan_of(walls=walls), g, "scan", P).walls
    out = guard(plan_of(walls=walls), g, "scan", PA).walls
    assert kept[0].guard["path"] == "kept_ratio" and kept[0].thickness_px == 18.0
    assert out[0].guard["path"] == "measured_always" and out[0].thickness_source == "measured"
    assert out[0].thickness_px == pytest.approx(kept[0].guard["t_measured_px"], abs=1.0)
    assert out[1].guard["path"] == "fallback_few_stations" and out[1].thickness_px == 20.0
    im, d = blank()
    outlined_band(d, 100, 540, 240, 20)
    t_meas = guard(plan_of(walls=[((100, 240), (540, 240), 30.0)]), gray(im), "drafting", P).walls[0].thickness_px
    w0 = ((100, 240), (540, 240), t_meas + 1.0)                     # 1 px off: under the 1.5 px dead band
    assert guard(plan_of(walls=[w0]), gray(im), "drafting", P).walls[0].guard["path"] == "kept_small_change"
    wa = guard(plan_of(walls=[w0]), gray(im), "drafting", PA).walls[0]
    assert wa.guard["path"] == "measured_always" and wa.thickness_px == pytest.approx(t_meas, abs=0.01)


def test_guard_off_and_always_from_the_command_line():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cli
    for g, off, always in (("default", False, False), ("off", True, False), ("always", False, True)):
        a = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--guard", g])
        p = cli._from_state_params(a)
        assert (p.guard_off, p.guard_always) == (off, always)


def test_guard_pools_a_collinear_run_with_one_unmeasured_piece(tmp_path):
    """A wall traced as three collinear pieces of one model thickness, the middle one over a window
    (no drawn band, so unmeasured). Without pooling the middle piece keeps the model value and the build writes
    three walls; with pooling every piece takes the measured thickness and axis shift and the build joins them."""
    from l5.build import build_ifc
    im, d = blank()
    outlined_band(d, 100, 250, 240, 20)
    outlined_band(d, 290, 540, 240, 20)
    g = gray(im)
    pl = plan_of(walls=[((100, 243), (250, 243), 30.0), ((250, 243), (290, 243), 30.0), ((290, 243), (540, 243), 30.0)],
                 windows=[((250, 243), (290, 243))])
    assert P["drafting"]["pool_runs"] and P["scan"]["pool_runs"]
    off = guard(pl, g, "drafting", load_params(overrides={"drafting": {"pool_runs": False}})).walls
    assert off[1].guard["path"] == "fallback_few_stations" and off[1].thickness_px == 30.0
    out = guard(pl, g, "drafting", P)
    assert pl.walls[1].thickness_px == 30.0 and pl.walls[1].a == [250, 243]          # input untouched
    w0, w1, w2 = out.walls
    assert w0.guard["path"] == "measured" and w2.guard["path"] == "measured" and "pool" not in w0.guard
    assert abs(w0.thickness_px - 20.0) <= 1.5
    assert w1.thickness_px == pytest.approx(w0.thickness_px) == pytest.approx(w2.thickness_px)
    assert w1.thickness_source == "measured"
    assert w1.guard["pool"]["t_before_px"] == 30.0 and w1.guard["pool"]["n_measured"] == 2
    assert w1.a[1] == pytest.approx(w0.a[1]) and w1.b[1] == pytest.approx(w2.a[1])   # same axis shift
    validate_state(state_of(out))
    n_off = build_ifc(state_of(_with_walls(pl, off)), tmp_path / "off.ifc")
    n_on = build_ifc(state_of(out), tmp_path / "on.ifc")
    assert n_off.report["plans"][0]["counts"]["walls_out"] == 3
    assert n_on.report["plans"][0]["counts"]["walls_out"] == 1


def _with_walls(plan, walls):
    import copy
    p = copy.deepcopy(plan)
    p.walls = walls
    return p


def test_drafting_never_returns_a_nonpositive_thickness_without_a_scale():
    """A band narrower than the stroke width gives thickness - stroke <= 0; without a scale the metres check cannot
    reject it, so the measurement itself must fall back."""
    from l5.measure import drafting
    im, d = blank()
    solid_band(d, 100, 540, 240, 5)                       # a 5 px band read with a 6 px stroke width
    dk = drafting.darkness(gray(im))
    rec = drafting.measure(dk, (100, 240), (540, 240), 6.0, None, 6.0, P["drafting"])
    assert not rec["measured"] and rec["t_raw"] < 0
    assert rec["t"] == 6.0 and rec["flag"] == "fallback_nonpositive"
