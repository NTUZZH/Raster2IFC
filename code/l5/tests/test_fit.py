"""Ink fit (l5.measure.fit): synthetic sheets drawn in the renderer's pixel-area convention (pixel (r, c) covers
[c, c + 1] x [r, r + 1]), so the true axis of every drawn wall is known to sub-pixel precision."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from l5.measure import fit
from l5.state import Opening, Plan, Scale, Crop, State, Wall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

W, H = 400, 300
WS = 5.9          # outline stroke width, px (0.50 mm at 300 dpi)


def _cover(lo: float, hi: float, n: int) -> np.ndarray:
    """Coverage of pixels 0..n-1 (pixel i spans [i, i + 1]) by the interval [lo, hi]."""
    i = np.arange(n, dtype=float)
    return np.clip(np.minimum(i + 1, hi) - np.maximum(i, lo), 0, 1)


def rect(img: np.ndarray, x0, x1, y0, y1, dark: float = 1.0):
    """Darken the axis-aligned rectangle [x0, x1] x [y0, y1] (sheet coordinates) with exact pixel coverage."""
    cy, cx = _cover(y0, y1, img.shape[0]), _cover(x0, x1, img.shape[1])
    img[:] = np.maximum(img, dark * np.outer(cy, cx))


def hwall(img, x0, x1, yc, t, hatch=True):
    """Horizontal cut wall: outline strokes of width WS centred on the faces yc +- t/2, hatched interior."""
    for f in (yc - t / 2, yc + t / 2):
        rect(img, x0 - WS / 2, x1 + WS / 2, f - WS / 2, f + WS / 2)
    for x in (x0, x1):
        rect(img, x - WS / 2, x + WS / 2, yc - t / 2 - WS / 2, yc + t / 2 + WS / 2)
    if hatch:
        for x in np.arange(x0 + 4, x1 - 2, 6.0):
            rect(img, x, x + 1.0, yc - t / 2, yc + t / 2, 0.6)


def vwall(img, y0, y1, xc, t, hatch=True):
    img2 = np.zeros((img.shape[1], img.shape[0]))
    hwall(img2, y0, y1, xc, t, hatch)
    img[:] = np.maximum(img, img2.T)


def gray_of(dk: np.ndarray) -> np.ndarray:
    return np.round(255 * (1 - dk)).astype(np.uint8)


def plan_of(walls, doors=()) -> Plan:
    return Plan(plan_id="p0", building_box_px=[0, 0, W, H], storey_name=None,
                scale=Scale(px_per_m=60.0, basis="ground_truth"), crop=Crop(0, 0, W, H, 1.0, [W, H]),
                walls=list(walls), doors=list(doors))


def guarded(id_, a, b, t, source="measured"):
    return Wall(id=id_, a=list(a), b=list(b), thickness_px=t, thickness_source=source,
                guard={"mode": "drafting", "path": "measured", "sheet": {"ws": WS}})


def P(**kw):
    return fit.load_params(overrides={"fit": kw} if kw else None)


def test_params_carry_notes_and_steps():
    raw = json.loads(fit.PARAMS_PATH.read_text())
    assert all("note" in v for v in raw["fit"].values())
    assert set(fit.load_params()["fit"]["steps"]) == set(fit.STEPS)


def test_recentre_lands_within_a_quarter_pixel_of_the_drawn_axis():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w = guarded("w0", [40, 151.2], [360, 151.2], 12.0)
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(), steps=["recentre"])
    y = out.walls[0].a[1]
    assert abs(y - 150.0) <= 0.25 and abs(out.walls[0].b[1] - 150.0) <= 0.25
    assert out.walls[0].guard["fit"]["recentre"]["shift_px"] == pytest.approx(-1.2, abs=0.3)
    assert w.a[1] == 151.2                       # the input is not modified


def test_without_the_pixel_centre_of_the_shared_readers_the_axis_is_half_a_pixel_off(monkeypatch):
    from l5.measure import scan
    monkeypatch.setattr(scan, "PIXEL_CENTRE", 0.0)
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w = guarded("w0", [40, 151.2], [360, 151.2], 12.0)
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(), steps=["recentre"])
    assert abs(out.walls[0].a[1] - 150.0) >= 0.3
    assert "half_pixel" not in fit.load_params()["fit"]      # the fit no longer shifts on its own


def test_recentre_does_not_move_an_axis_outside_the_band():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w = guarded("w0", [40, 160.0], [360, 160.0], 12.0)    # 10 px off: outside the drawn 17.9 px band's half
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(), steps=["recentre"])
    assert out.walls[0].a[1] == 160.0


def test_stations_in_an_opening_are_skipped():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    dk[130:171, 150:250] = 0.0                    # the wall is open over a door
    w = guarded("w0", [40, 151.0], [360, 151.0], 12.0)
    door = Opening(id="d0", a=[150.0, 151.0], b=[250.0, 151.0])
    out = fit.fit_plan(plan_of([w], [door]), gray_of(dk), "drafting", P(), steps=["recentre"])
    assert abs(out.walls[0].a[1] - 150.0) <= 0.25


def test_thickness_from_an_unhatched_outlined_wall_read_as_two_face_strokes():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 30.0, hatch=False)
    w = guarded("w0", [40, 150.0], [360, 150.0], 20.0, source="model")
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(), steps=["thickness"])
    assert out.walls[0].thickness_px == pytest.approx(30.0, abs=0.5)
    assert out.walls[0].thickness_source == "measured"
    assert out.walls[0].guard["fit"]["reading"]["kind"] == "pair"
    off = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(pairs=False), steps=["thickness"])
    assert off.walls[0].thickness_px == 20.0


def test_thickness_keeps_a_guard_value_that_agrees_and_respects_the_plausibility_window():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w = guarded("w0", [40, 150.0], [360, 150.0], 12.6)       # guard value within agree_px of the reading
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "drafting", P(), steps=["thickness"])
    assert out.walls[0].thickness_px == 12.6
    w2 = guarded("w0", [40, 150.0], [360, 150.0], 4.0, source="model")   # reading 3 times the record: rejected
    out2 = fit.fit_plan(plan_of([w2]), gray_of(dk), "drafting", P(reprobe=[]), steps=["thickness"])
    assert out2.walls[0].thickness_px == 4.0
    out3 = fit.fit_plan(plan_of([w2]), gray_of(dk), "drafting", P(), steps=["thickness"])   # read again at 2 t
    assert out3.walls[0].thickness_px == pytest.approx(12.0, abs=0.6)
    assert out3.walls[0].guard["fit"]["reading"]["reprobe"] == 2.0


def test_pool_gives_collinear_pieces_one_shift():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w0 = guarded("w0", [40, 151.0], [200, 151.0], 12.0)
    w1 = guarded("w1", [200, 151.0], [360, 151.0], 12.0)
    out = fit.fit_plan(plan_of([w0, w1]), gray_of(dk), "drafting", P(), steps=["recentre", "pool"])
    ys = [out.walls[0].a[1], out.walls[1].a[1]]
    assert ys[0] == pytest.approx(ys[1], abs=1e-9) and abs(ys[0] - 150.0) <= 0.25


def test_ends_close_an_inked_gap_and_leave_an_uninked_one():
    dk = np.zeros((H, W))
    vwall(dk, 40, 260, 100.0, 12.0)               # vertical wall x = 100
    hwall(dk, 100, 360, 150.0, 12.0)              # T junction: the horizontal wall meets it at x = 100
    v = guarded("v", [100, 40], [100, 260], 12.0)
    h = guarded("h", [112, 150], [360, 150], 12.0)  # stops 12 px short of the vertical axis, band drawn
    out = fit.fit_plan(plan_of([v, h]), gray_of(dk), "drafting", P(), steps=["ends"])
    assert out.walls[1].a[0] == pytest.approx(100.0, abs=1e-6)
    dk2 = np.zeros((H, W))
    vwall(dk2, 40, 260, 100.0, 12.0)
    hwall(dk2, 125, 360, 150.0, 12.0)            # the drawn wall stops before the junction: paper in the gap
    out2 = fit.fit_plan(plan_of([v, h]), gray_of(dk2), "drafting", P(), steps=["ends"])
    assert out2.walls[1].a[0] == 112


def test_angle_snaps_small_deviations_only():
    ws = [guarded("w0", [40, 100], [360, 100], 12.0), guarded("w1", [100, 40], [100, 260], 12.0),
          guarded("w2", [40, 200], [360, 205], 12.0),          # 0.9 degrees off horizontal
          guarded("w3", [150, 150], [300, 210], 12.0)]         # 21.8 degrees: kept
    out = fit.fit_plan(plan_of(ws), np.full((H, W), 255, np.uint8), "drafting", P(), steps=["angle"])
    a, b = np.asarray(out.walls[2].a), np.asarray(out.walls[2].b)
    assert a[1] == pytest.approx(b[1], abs=1e-6) and a[1] == pytest.approx(202.5, abs=1e-6)
    assert out.walls[3].a == [150, 150] and out.walls[3].b == [300, 210]


def test_fit_state_is_deterministic_and_records_its_steps():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    st = State(sheet={"path": "synthetic.png", "size_px": [W, H]}, plans=[plan_of([guarded("w0", [40, 151.2], [360, 151.2], 12.0)])],
               contract={})
    g = gray_of(dk)
    a = fit.fit_state(st, g, "drafting")
    b = fit.fit_state(st, g, "drafting")
    from l5.state import to_dict
    assert to_dict(a) == to_dict(b)
    assert a.plans[0].refinement["fit"]["steps"] and a.contract["fit"]["mode"] == "drafting"


def test_scan_mode_recentres_a_solid_band():
    dk = np.zeros((H, W))
    rect(dk, 40, 360, 144.0, 156.0)
    w = guarded("w0", [40, 151.0], [360, 151.0], 12.0)
    w.guard = {"mode": "scan", "path": "kept_ratio"}
    out = fit.fit_plan(plan_of([w]), gray_of(dk), "scan", P(), steps=["recentre"])
    assert abs(out.walls[0].a[1] - 150.0) <= 0.3


def test_fit_run_refuses_an_existing_run_and_fit_dev_refuses_test_sheets():
    import fit_dev
    import fit_run
    with pytest.raises(SystemExit, match="refusing"):
        fit_run.main(["--source-run", "r1_full", "--manifest", "/dev/null", "--run", "r2_full"])
    assert fit_dev.is_dev(str(fit_dev.ROOT / "data/rendered/bs_duplex/storey_1/tier0/100/clean/sheet.png"))
    assert not fit_dev.is_dev(str(fit_dev.ROOT / "data/rendered/auckland_fzk_haus/storey_0/tier0/100/clean/sheet.png"))


def test_fit_summary_pairs_pooled_ratios_with_a_shared_cluster_draw(tmp_path):
    import csv as _csv
    import fit_summary
    cols = ["plan_id", "ifc.walls_placed_n", "ifc.walls_gt_n"]
    rows_c = [["bA_s1_tier0_100_clean", 2, 10], ["bA_s1_tier0_200_clean", 3, 10], ["bB_s1_tier0_100_clean", 5, 10]]
    rows_f = [["bA_s1_tier0_100_clean", 4, 10], ["bA_s1_tier0_200_clean", 3, 10], ["bB_s1_tier0_100_clean", 6, 10]]
    for name, rows in (("c", rows_c), ("f", rows_f)):
        d = tmp_path / name
        d.mkdir()
        with open(d / "per_plan.csv", "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(cols)
            w.writerows(rows)
    r = fit_summary.compare(tmp_path / "c", tmp_path / "f", None)
    m = r["metrics"]["placement"]
    assert m["control"] == pytest.approx(10 / 30) and m["fit"] == pytest.approx(13 / 30)
    assert m["diff"] == pytest.approx(0.1) and m["n_clusters"] == 2 and r["cluster"] == "building"
    assert m["sheets_up"] == 2 and m["sheets_same"] == 1 and m["ci95"][0] <= 0.1 <= m["ci95"][1]


def test_pool_moves_a_piece_without_its_own_reading():
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    w0 = guarded("w0", [40, 151.0], [200, 151.0], 12.0)
    w1 = guarded("w1", [200, 151.0], [360, 151.0], 12.0)
    w1.guard = {"mode": "drafting", "path": "leaves"}          # not read by the fit, but joined by the build
    out = fit.fit_plan(plan_of([w0, w1]), gray_of(dk), "drafting", P(), steps=["recentre", "thickness", "pool"])
    assert out.walls[1].a[1] == pytest.approx(out.walls[0].a[1], abs=1e-9)
    assert "pool" in out.walls[1].guard["fit"]
