"""The independent rendered set (scripts/render_independent.py, data/rendered_independent, data/manifest_x1_independent.tsv):
the own cut and the SVG reader on known shapes, the serializer affine against the inverse the IFC library's drawing
module uses, the map.json schema against the benchmark's, the affines of every sheet, the manifest columns and the
index consistency."""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import render_independent as R  # noqa: E402
from l5.paths import DATA_DIR, RESULTS_DIR  # noqa: E402
from l5.render.noise import derive_seed  # noqa: E402

X1 = DATA_DIR / "rendered_independent"
MANIFEST = DATA_DIR / "manifest_x1_independent.tsv"
needs_data = pytest.mark.skipif(not (X1 / "index.jsonl").exists(), reason="independent set not generated")


def _box(x0, y0, x1, y1, z0, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return v, f


# ------------------------------------------------------------------ own cut
def test_slice_box_gives_its_footprint():
    v, f = _box(0, 0, 4.0, 0.2, 0, 3.0)
    g = R.slice_mesh(v, f, 1.2)
    assert g.area == pytest.approx(0.8, abs=1e-9)
    assert g.bounds == pytest.approx((0, 0, 4.0, 0.2), abs=1e-9)
    assert R.slice_mesh(v, f, 3.5) is None


def test_slice_two_shells_even_odd():
    """An outer box with an inner box (a void, as an opening leaves it) slices to a ring."""
    vo, fo = _box(0, 0, 4, 4, 0, 3)
    vi, fi = _box(1, 1, 3, 3, 0, 3)
    v = np.vstack([vo, vi])
    f = np.vstack([fo, fi + len(vo)])
    g = R.slice_mesh(v, f, 1.0)
    assert g.area == pytest.approx(16 - 4, abs=1e-9)


def test_long_axis_and_dominant_angle():
    v, f = _box(0, 0, 5.0, 0.3, 0, 3)
    g = R.slice_mesh(v, f, 1.2)
    u = R.long_axis(g)
    assert abs(abs(u[0]) - 1.0) < 1e-9
    from shapely import affinity
    cut = {"walls": [{"geom": affinity.rotate(g, 23.0, origin=(0, 0))}], "spaces": []}
    assert R.dominant_angle_deg(cut) == pytest.approx(23.0, abs=1e-3)


# ------------------------------------------------------------------ SVG reading
def test_parse_path_commands():
    sp = R.parse_path("M1,2 L3,2 L3,4 Z M10,10 l1,0 v2 h-1 z M0,0 L5,0")
    assert len(sp) == 3
    assert sp[0][1] and sp[1][1] and not sp[2][1]
    assert sp[1][0].tolist() == [[10, 10], [11, 10], [11, 12], [10, 12]]
    with pytest.raises(ValueError):
        R.parse_path("M0,0 C1,1 2,2 3,3")


def test_css_cascade_specificity_and_order():
    rules = R.parse_css("<![CDATA[ .cut path { stroke: #222222; fill: #444444; } .IfcDoor path, .Symbol path "
                        "{ fill: none; } path { stroke-width: 0.3; } ]]>")
    door = R.computed_style(rules, [("svg", set()), ("g", {"section"}), ("g", {"cut", "IfcDoor"}), ("path", set())])
    assert door["fill"] == "none" and door["stroke"] == "#222222" and door["stroke-width"] == "0.3"
    wall = R.computed_style(rules, [("svg", set()), ("g", {"IfcWall"}), ("path", set())])
    assert "fill" not in wall and "stroke" not in wall          # SVG defaults then apply: black fill, no stroke
    assert R.colour("#444444") == pytest.approx(68.0) and R.colour("none") is None and R.colour(None) == 0.0


def test_read_svg_adds_stroke_only_to_invisible_paths():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:ifc="http://www.ifcopenshell.org/ns" viewBox="0 0 10 10">'
           '<style>.IfcDoor path { fill: none; } path { stroke-width: 0.3; }</style>'
           '<g ifc:plane="[[1,0,0,0],[0,1,0,0],[0,0,1,1.2],[0,0,0,1]]" ifc:matrix3="[[10,0,5],[0,10,5],[0,0,1]]">'
           '<g class="IfcWall" ifc:guid="W"><path d="M0,0 L1,0 L1,1 Z"/></g>'
           '<g class="IfcDoor" ifc:guid="D"><path d="M0,0 L2,2"/></g>'
           '<g class="IfcSpace" ifc:guid="S"><text x="1" y="2"><tspan x="1" dy="-0.15em">Kitchen</tspan>'
           '<tspan x="1" dy="1em">101</tspan></text></g></g></svg>')
    r = R.read_svg(svg)
    wall, door, text = r["items"]
    assert wall["fill"] == 0.0 and wall["stroke"] is None and not wall["stroke_added"]
    assert door["fill"] is None and door["stroke_added"] and door["stroke"] == pytest.approx(34.0)
    assert [t[2] for t in text["lines"]] == ["Kitchen", "101"]


# ------------------------------------------------------------------ affine
@pytest.mark.parametrize("angle,factor", [(0.0, 1.0), (67.1, 1.0), (-23.0, 0.3048)])
def test_model_to_svg_inverts_the_drawing_module(angle, factor):
    """model_to_svg is the inverse of the svg -> world mapping of ifcopenshell.draw (inverse matrix3, negated y,
    then the plane), with world coordinates in kernel units = metres / factor; georeferenced magnitudes included."""
    z = 54.87
    P = R.drawing_plane(angle, z)
    m3 = np.array([[10.0 * factor, 0.0, -1.2e7], [0.0, 10.0 * factor, 2.8e7], [0, 0, 1]])
    A = R.model_to_svg(m3, P, factor)
    m44 = np.eye(4)
    m44[0][0:2], m44[1][0:2] = m3[0][0:2], m3[1][0:2]
    m44[0][3], m44[1][3] = m3[0][2], m3[1][2]
    m44 = np.linalg.inv(m44)
    for x, y in [(131270.4, 6175240.1), (131293.9, 6175268.0), (0.0, 0.0)]:
        sx, sy = R.apply(A, [x, y])[0]
        w = m44 @ np.array([sx, sy, 0.0, 1.0])
        w[1] *= -1.0
        world = P @ w
        assert world[0] * factor == pytest.approx(x, abs=1e-6)
        assert world[1] * factor == pytest.approx(y, abs=1e-6)
        assert world[2] == pytest.approx(z, abs=1e-9)
    assert math.hypot(A[0, 0], A[1, 0]) == pytest.approx(10.0, abs=1e-9)


def test_seed_rule_is_the_benchmarks():
    """The benchmark's seeding rule reproduces a holdout sheet's recorded seed."""
    n = json.loads((DATA_DIR / "rendered_holdout/tuwien_custom_escape_test/storey_1/tier0/200/clean/noise.json")
                   .read_text()) if (DATA_DIR / "rendered_holdout").exists() else None
    if n is None:
        pytest.skip("holdout set absent")
    assert derive_seed(0, "tuwien_custom_escape_test", 1, "tier0", 200, "clean") == n["seed"]


def test_no_drawing_code_shared_with_the_benchmark_renderer():
    src = (ROOT / "scripts" / "render_independent.py").read_text()
    for banned in ("code/renderer", "RENDERER_SCRIPT", "RENDER_BACK_SCRIPT", "section_view", "render_sheet",
                   "l5.render.sheet", "import render\n"):
        assert banned not in src.split('"""', 2)[2], banned


# ------------------------------------------------------------------ the generated set
def _index():
    return [json.loads(x) for x in (X1 / "index.jsonl").read_text().splitlines() if x.strip()]


@needs_data
def test_map_schema_matches_the_benchmark():
    ref = next((DATA_DIR / "rendered_holdout").glob("*/storey_*/tier1/*/clean/map.json"), None)
    kinds = {"wall_outline", "column", "door_leaf", "door_swing", "window", "room_name"}
    for r in _index():
        m = json.loads((X1 / r["path"] / "map.json").read_text())
        if ref is not None:
            missing = set(json.loads(ref.read_text())["sheet"]) - set(m["sheet"])
            assert not missing - {"origin_xy_m"}, missing
        assert {p["kind"] for p in m["primitives"]} <= kinds
        for p in m["primitives"]:
            assert p["globalid"] and p["points_px"]
            if p["kind"] == "wall_outline":
                assert p["part"] in ("cut", "curtain_cut") and p["closed"] and "holes_px" in p
            if p["kind"] == "window":
                assert p["part"] == "frame" and len(p["points_px"]) == 4
            if p["kind"] == "door_leaf":
                assert len(p["points_px"]) == 2
        assert m["sheet"]["image_size_px"] == [4961, 3508] and m["sheet"]["scale_denominator"] in (100, 200)
        assert m["sheet"]["style"] == r["tier"]


@needs_data
def test_affines_of_every_sheet():
    clean = {}
    for r in _index():
        d = X1 / r["path"]
        m = json.loads((d / "map.json").read_text())
        s = m["sheet"]
        A = np.asarray(s["model_to_px"])
        Ainv = np.asarray(s["px_to_model"])
        px = np.array([[0.0, 0.0], [4961.0, 0.0], [4961.0, 3508.0], [2480.5, 1754.0]])
        # georeferenced models put the affine's translation near 1e9 px, so the test runs on sheet points; the noise
        # step (identity for clean sheets) stores the affines to 9 decimals, which leaves up to about 0.003 px
        assert np.abs(R.apply(A, R.apply(Ainv, px)) - px).max() < 1e-2
        assert math.hypot(A[0, 0], A[1, 0]) == pytest.approx(s["px_per_m"], rel=1e-6)
        assert s["px_per_m"] == pytest.approx(R.MM * 1000.0 / s["scale_denominator"], rel=1e-7)
        key = (r["building"], r["storey_index"])
        if r["noise"] == "clean":
            q = R.apply(Ainv, px)
            B = R.compose(np.asarray(s["svg_to_px"]), np.asarray(s["model_to_svg"]))
            assert np.abs(R.apply(B, q) - px).max() < 1e-2
            clean[key] = (A, q)
    for r in _index():
        if r["noise"] == "clean":
            continue
        d = X1 / r["path"]
        s = json.loads((d / "map.json").read_text())["sheet"]
        n = json.loads((d / "noise.json").read_text())
        A0, q = clean[(r["building"], r["storey_index"])]
        expect = R.apply(np.asarray(n["affine_px"]), R.apply(A0, q))
        assert np.abs(R.apply(np.asarray(s["model_to_px"]), q) - expect).max() < 0.05
        assert n["seed"] == derive_seed(0, r["building"], r["storey_index"], r["tier"], r["scale"], r["noise"])


@needs_data
def test_manifest_columns_and_rows():
    ref = (DATA_DIR / "manifest_h1_rendered.tsv").read_text().splitlines()[0]
    rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    assert MANIFEST.read_text().splitlines()[0] == ref == "plan_id\timage\ttier\tscale\tgt_dir"
    assert len({r["plan_id"] for r in rows}) == len(rows) == len(_index())
    noisy = [r["plan_id"].endswith("_printscan") for r in rows]
    assert noisy == sorted(noisy)                                   # clean sheets first
    idx = {f"{r['building']}_s{r['storey_index']}_{r['tier']}_{r['scale']}_{r['noise']}": r for r in _index()}
    for r in rows:
        i = idx[r["plan_id"]]
        assert Path(r["image"]) == X1 / i["path"] / i["sheet_file"] and Path(r["image"]).exists()
        assert r["tier"] == i["tier"] and int(r["scale"]) == i["scale"]
        assert Path(r["gt_dir"]) == X1 / i["path"] / "gt" and (Path(r["gt_dir"]) / "meta.json").exists()


@needs_data
def test_index_consistency_and_folder_check():
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "check_rendered.py"), str(X1)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:]
    idx = _index()
    q = json.loads((X1 / "rendered_quality.json").read_text())["storeys"]
    assert {f"{r['building']}/storey_{r['storey_index']}" for r in idx} == set(q)
    src = json.loads((DATA_DIR / "independent_sources.json").read_text())
    by = {b["id"]: b for b in src["buildings"]}
    for r in idx:
        assert r["split"] == "independent" and r["ifc_sha1"] == by[r["building"]]["ifc_sha1"]
    assert sum(b["test_sheets"] for b in by.values()) == len(idx)


@needs_data
def test_ground_truth_is_independent_of_the_drawing():
    p = RESULTS_DIR / "independent_check.json"
    if not p.exists():
        pytest.skip("independent_check not run")
    s = json.loads(p.read_text())["summary"]
    assert s["walls"]["offset_mm_median"] < 1.0 and s["walls"]["offset_mm_p95"] < 5.0
    assert s["presence"]["doors"]["gt"] == s["presence"]["doors"]["both"]
    assert s["presence"]["windows"]["gt"] == s["presence"]["windows"]["both"]
