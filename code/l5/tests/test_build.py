"""Build step on synthetic plans: snapping, joining, corner closing, hosting, room clipping, the
IFC read-back, determinism, the separation of the reference-state constructor, and one scorer check.

Frames: every synthetic coordinate is in sheet pixels (x right, y down); 100 px per metre.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from l5.build import build_ifc, read_back
from l5.build import geom as G
from l5.build.ifc_writer import (BOpening, BWall, close_corners, host_openings, join_collinear, load_params,
                                 snap_corners, wall_body_px)
from l5.state import CANVAS_VERSION, Crop, Opening, Plan, Room, Scale, State, Wall, validate_state

PPM = 100.0


def _state(walls, doors=(), windows=(), rooms=(), box=(0, 0, 1000, 1000)) -> State:
    plan = Plan(plan_id="p0", building_box_px=list(box), storey_name="Test", scale=Scale(PPM, "scalebar", "high"),
                crop=Crop(box[0], box[1], box[2], box[3], 1.0, [box[2] - box[0], box[3] - box[1]]),
                walls=list(walls), doors=list(doors), windows=list(windows), rooms=list(rooms))
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [1000, 1000], "dpi": 300, "sha1": "synthetic"},
               plans=[plan], contract={"model": "none", "prompt_hashes": {}, "reasoning": {},
                                       "canvas_version": CANVAS_VERSION, "source": "model"})
    validate_state(st)
    return st


def _bw(i, a, b, t=20.0):
    return BWall(id=i, a=np.asarray(a, float), b=np.asarray(b, float), t=t, kind="wall",
                 thickness_source="model", globalid_src=None, members=[i])


def test_l_corner_snaps_and_closes():
    P = load_params()
    # traced style: both axes stop 6 px short of the axis intersection (100, 100)
    walls = [_bw("w0", (106, 100), (500, 100)), _bw("w1", (100, 106), (100, 500))]
    moves = snap_corners(walls, P, PPM)
    assert len(moves) == 2
    assert np.allclose(walls[0].a, (100, 100)) and np.allclose(walls[1].a, (100, 100))
    close_corners(walls, P)
    assert walls[0].ext_a == pytest.approx(10.0) and walls[1].ext_a == pytest.approx(10.0)
    body = unary_union([wall_body_px(w) for w in walls])
    assert body.contains(Point(91, 91))          # the outer corner square is filled


def test_t_junction_stem_reaches_through_axis():
    P = load_params()
    walls = [_bw("w0", (0, 100), (400, 100), t=30.0), _bw("w1", (200, 115), (200, 400), t=10.0)]
    snap_corners(walls, P, PPM)
    assert np.allclose(walls[1].a, (200, 100))   # stem end moved from the face to the through axis
    assert np.allclose(walls[0].a, (0, 100)) and np.allclose(walls[0].b, (400, 100))
    close_corners(walls, P)
    assert walls[1].ext_a == pytest.approx(15.0) and walls[0].ext_a == 0.0


def test_far_ends_do_not_snap():
    P = load_params()
    walls = [_bw("w0", (150, 100), (500, 100)), _bw("w1", (100, 160), (100, 500))]
    assert snap_corners(walls, P, PPM) == []


def test_collinear_join():
    P = load_params()
    walls = [_bw("w0", (0, 100), (200, 100)), _bw("w1", (200.5, 100.4), (400, 100.4)),
             _bw("w2", (400, 130), (600, 130))]
    out, joins = join_collinear(walls, P)
    assert len(out) == 2 and joins[0]["kept"] == "w0" and joins[0]["absorbed"] == "w1"
    w = next(x for x in out if x.id == "w0")
    assert w.members == ["w0", "w1"] and w.frame[2] == pytest.approx(400, abs=0.5)


def test_hosting_rules():
    P = load_params()
    walls = [_bw("w0", (0, 100), (400, 100)), _bw("w1", (500, 0), (500, 400))]
    ops = [BOpening("d0", "IfcDoor", np.array([100.0, 108.0]), np.array([180.0, 108.0]), None, None),   # on the face
           BOpening("n0", "IfcWindow", np.array([100.0, 160.0]), np.array([180.0, 160.0]), None, None),  # 60 px away
           BOpening("d1", "IfcDoor", np.array([390.0, 100.0]), np.array([470.0, 100.0]), "w1", None)]   # past the end
    notes = host_openings(ops, walls, P)
    assert ops[0].host == "w0" and np.allclose(ops[0].a, (100, 100))
    assert ops[1].host is None
    assert ops[2].host == "w0" and walls[0].b[0] == pytest.approx(470.0)
    assert any(n.get("opening") == "n0" and n["host"] is None for n in notes)
    assert any(n.get("opening") == "d1" and n.get("state_host") == "w1" for n in notes)


def _box_plan():
    # a 4 m x 3 m room with 20 px walls, a door and a window, and a room drawn to the axes
    W = [Wall("w0", [100, 100], [500, 100], 20.0), Wall("w1", [500, 100], [500, 400], 20.0),
         Wall("w2", [500, 400], [100, 400], 20.0), Wall("w3", [100, 400], [100, 100], 20.0)]
    D = [Opening("d0", [200, 400], [290, 400])]
    N = [Opening("n0", [500, 180], [500, 300])]
    R = [Room("r0", "Living  room", False, [[100, 100], [500, 100], [500, 400], [100, 400]])]
    return _state(W, D, N, R, box=(80, 80, 520, 420))


def test_build_read_back_and_clip(tmp_path):
    st = _box_plan()
    res = build_ifc(st, tmp_path / "model.ifc")
    rb = read_back(res.ifc_path)
    assert len(rb["storeys"]) == 1 and rb["storeys"][0]["px_per_m"] == PPM
    gid = res.id_map["p0"]
    by = {w["globalid"]: w for w in rb["walls"]}
    for w in st.plans[0].walls:
        b = by[gid[w.id]]
        assert max(G.perp_dist(w.a, b["a_px"], b["b_px"]), G.perp_dist(w.b, b["a_px"], b["b_px"])) < 1e-6
        assert b["thickness_px"] == pytest.approx(20.0, abs=1e-6)
        assert b["thickness_m"] == pytest.approx(0.2, abs=1e-9)
    ops = {o["globalid"]: o for o in rb["openings"]}
    assert ops[gid["d0"]]["host_globalid"] == gid["w2"] and ops[gid["n0"]]["host_globalid"] == gid["w1"]
    assert ops[gid["d0"]]["width_m"] == pytest.approx(0.9)
    sp = rb["spaces"][0]
    assert sp["name"] == "Living  room"
    # clipped to the inner faces: 380 x 280 px
    assert Polygon(sp["polygon_px"]).area == pytest.approx(380 * 280, rel=1e-6)
    # model frame: origin at the building box's lower-left corner, y up, metres
    a_m = by[gid["w0"]]["a_m"]
    assert a_m == pytest.approx([0.2, 3.2], abs=1e-9)
    bj = json.loads(Path(res.build_json).read_text())
    assert bj["plans"][0]["counts"]["unhosted"] == 0


def test_provenance_property_set_name(tmp_path):
    """The builder writes the provenance set as Raster2IFC_Source, and the reader also reads a
    file built before 2026-10-28, whose set carries the earlier name."""
    from l5.build.ifc_reader import SOURCE_PSETS
    from l5.build.ifc_writer import SOURCE_PSET
    assert SOURCE_PSET == "Raster2IFC_Source" == SOURCE_PSETS[0]
    st = _box_plan()
    res = build_ifc(st, tmp_path / "model.ifc")
    text = Path(res.ifc_path).read_text()
    assert "'Raster2IFC_Source'" in text and SOURCE_PSETS[1] not in text
    new = read_back(res.ifc_path)
    old_path = tmp_path / "old.ifc"
    old_path.write_text(text.replace("Raster2IFC_Source", SOURCE_PSETS[1]))
    old = read_back(old_path)
    ids = sorted(w["element_id"] for w in new["walls"])
    assert ids and ids == sorted(w["element_id"] for w in old["walls"])
    assert new["project"] == old["project"]


def test_build_is_deterministic(tmp_path):
    st = _box_plan()
    a = build_ifc(st, tmp_path / "a" / "model.ifc")
    b = build_ifc(st, tmp_path / "b" / "model.ifc")
    assert Path(a.ifc_path).read_bytes() == Path(b.ifc_path).read_bytes()


def test_writer_does_not_import_the_reference_constructor():
    pkg = Path(__file__).resolve().parents[1] / "l5" / "build"
    for name in ("ifc_writer.py", "ifc_reader.py", "geom.py", "__init__.py"):
        tree = ast.parse((pkg / name).read_text())
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert not any("state_from_map" in m for m in mods + names), name


from roundtrip_check import PROBE  # noqa: E402  (probe renders; $L5_PROBE_RENDERS overrides)

PROBE_MAP = PROBE / "bs_duplex" / "storey_1" / "map.json"


@pytest.mark.skipif(not PROBE_MAP.exists(), reason="probe render not available")
def test_scorer_sees_a_shifted_wall(tmp_path):
    from l5.build.state_from_map import state_from_map
    from l5.eval.ifc_level import score_ifc
    gt = state_from_map(PROBE_MAP)
    res = build_ifc(gt, tmp_path / "exact.ifc")
    s0 = score_ifc(res.ifc_path, PROBE_MAP, gt_state=gt)
    assert s0["fully_correct"] and s0["walls"]["axis_offset_mm"]["max"] < 1.0
    moved = state_from_map(PROBE_MAP)
    w = moved.plans[0].walls[0]                  # a vertical wall: shift it 4 px to the right
    w.a = [w.a[0] + 4.0, w.a[1]]
    w.b = [w.b[0] + 4.0, w.b[1]]
    res = build_ifc(moved, tmp_path / "moved.ifc")
    s1 = score_ifc(res.ifc_path, PROBE_MAP, gt_state=gt)
    px_mm = 1000.0 / gt.plans[0].scale.px_per_m
    assert s1["walls"]["axis_offset_mm"]["max"] == pytest.approx(4.0 * px_mm, abs=0.5)
    assert s1["walls"]["placement_share"] == pytest.approx(16 / 17)
    assert not s1["fully_correct"]


def test_two_plans_two_storeys(tmp_path):
    st = _box_plan()
    p1 = _box_plan().plans[0]
    p1.plan_id, p1.storey_name = "p1", None
    p1.building_box_px = [580, 80, 1020, 420]          # second plan drawn to the right on the same sheet
    for w in p1.walls:
        w.a, w.b = [w.a[0] + 500, w.a[1]], [w.b[0] + 500, w.b[1]]
    for o in p1.doors + p1.windows:
        o.a, o.b = [o.a[0] + 500, o.a[1]], [o.b[0] + 500, o.b[1]]
    for r in p1.rooms:
        r.polygon = [[x + 500, y] for x, y in r.polygon]
    st.plans.append(p1)
    res = build_ifc(st, tmp_path / "model.ifc")
    rb = read_back(res.ifc_path)
    el = sorted((s["elevation_m"], s["name"]) for s in rb["storeys"])
    assert el == [(0.0, "Test"), (3.0, "Storey 1")]
    # each storey has its own sheet affine: the second plan's walls read back at their own pixels
    w = next(x for x in rb["walls"] if x["plan_id"] == "p1" and x["element_id"] == "w0")
    assert w["a_px"] == pytest.approx([600, 100], abs=1e-6)
    assert w["a_m"] == pytest.approx([0.2, 3.2], abs=1e-9)


def test_pool_ifc_scores_counts_pooled_and_sheet_mean():
    """Pooled = sum over sum across sheets; sheet mean = mean of per-sheet shares where defined."""
    from l5.eval.ifc_level import default_tolerances, pool_ifc_scores
    assert default_tolerances(118.110236)["scale_pct"] == 2.0

    def sheet(ok, n, placed, thick, n_gt, fully):
        return {"host_ok": ok, "host_scored": n, "host_accuracy": ok / n if n else None, "fully_correct": fully,
                "walls": {"n_gt": n_gt, "placed_n": placed, "thickness_within_tol_n": thick,
                          "placed_delivered_n": placed, "thickness_within_tol_delivered_n": thick,
                          "placement_share": placed / n_gt if n_gt else 1.0,
                          "thickness_share_within_tol": thick / n_gt if n_gt else 1.0}}
    p = pool_ifc_scores([sheet(9, 10, 18, 20, 20, False), sheet(1, 2, 1, 1, 2, False), sheet(0, 0, 0, 0, 0, True)])
    assert p["host_accuracy_pooled"] == pytest.approx(10 / 12)
    assert p["host_accuracy_sheet_mean"] == pytest.approx((0.9 + 0.5) / 2)
    assert p["placement_share_pooled"] == pytest.approx(19 / 22)
    assert p["placement_share_sheet_mean"] == pytest.approx((0.9 + 0.5) / 2)
    assert p["thickness_share_within_tol_pooled"] == pytest.approx(21 / 22)
    assert p["fully_correct_share"] == pytest.approx(1 / 3)


@pytest.mark.skipif(not PROBE_MAP.exists(), reason="probe render not available")
def test_scorer_reports_wall_extent_and_opening_geometry(tmp_path):
    """An exact build has no end-point, length, opening-centre or width error; a wall lengthened along its own axis
    shows the extension as the end-point error of one end and as its length error."""
    from l5.build.state_from_map import state_from_map
    from l5.eval.ifc_level import reference_extent, score_ifc
    gt = state_from_map(PROBE_MAP)
    ref = reference_extent(gt, tmp_path)
    s0 = score_ifc(build_ifc(gt, tmp_path / "exact.ifc").ifc_path, PROBE_MAP, gt_state=gt, extent_ref=ref)
    we, og = s0["wall_extent"], s0["opening_geometry"]
    assert we["one_to_one_n"] == we["matched_n"] == we["scored_n"] > 0 and we["reference"] == "builder axis"
    assert we["end_err_mm"]["max"] < 1.0 and we["length_err_mm"]["max"] < 1.0
    assert og["matched_n"] > 0 and og["centre_offset_mm"]["max"] < 1.0 and og["width_err_mm"]["max"] < 1.0
    # every other key is unchanged by the added ones
    assert s0["fully_correct"] and s0["walls"]["placement_share"] == 1.0
    longer = state_from_map(PROBE_MAP)
    w = longer.plans[0].walls[0]
    u = [w.b[0] - w.a[0], w.b[1] - w.a[1]]
    L = (u[0] ** 2 + u[1] ** 2) ** 0.5
    w.b = [w.b[0] + 10.0 * u[0] / L, w.b[1] + 10.0 * u[1] / L]      # 10 px longer at its b end
    s1 = score_ifc(build_ifc(longer, tmp_path / "longer.ifc").ifc_path, PROBE_MAP, gt_state=gt, extent_ref=ref)
    px_mm = 1000.0 / gt.plans[0].scale.px_per_m
    row = next(r for r in s1["per_element"] if r["class"] == "wall" and r["gt_id"] == w.id)
    assert row["one_to_one"]
    assert row["length_err_mm"] == pytest.approx(10.0 * px_mm, abs=1.0)
    assert max(row["end_err_a_mm"], row["end_err_b_mm"]) == pytest.approx(10.0 * px_mm, abs=1.0)
    assert min(row["end_err_a_mm"], row["end_err_b_mm"]) < 1.0
