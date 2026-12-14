"""Built railings in the drafting-sheet verification, on a synthetic sheet.

The build writes a wall traced as a railing as an IfcRailing (1.0 m high, below the 1.2 m plan cut). The benchmark
renderer (code/renderer/render.py) draws no IfcRailing; the verification render-back (render_sheet with
draw_railings=True, code/renderer/render_back.py) draws it as a below-cut footprint outline, so verification screens
it with the wall tests at the thin outline weight. A railing the drawing shows is supported; a railing the drawing
does not show is unsupported; with the plain renderer both are absent from the rendered-back sheet.

Synthetic sheet: 1000 x 1000 px at 100 px per metre (sheet frame, x right, y down). A full-height wall (0.2 m)
drawn as a tier-0 cut section (thick outline), a railing (0.1 m) drawn as a thin footprint outline, and a second
railing on blank paper.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from l5 import paths
from l5.build import build_ifc
from l5.render.sheet import render_sheet
from l5.state import CANVAS_VERSION, Crop, Plan, Scale, State, Wall, validate_state
from l5.verify import load_params, verify
from l5.verify import checks as C

P = load_params()
PPM = 100.0
SIZE = 1000
FROZEN_RENDERER_SHA1 = "bea65192f0ab57c0b3a49cde94e12922ef1ff09c"


def _state() -> State:
    walls = [Wall(id="w0", a=[100.0, 200.0], b=[900.0, 200.0], thickness_px=20.0),
             Wall(id="w1", a=[200.0, 600.0], b=[800.0, 600.0], thickness_px=10.0, kind="railing"),
             Wall(id="w2", a=[200.0, 850.0], b=[800.0, 850.0], thickness_px=10.0, kind="railing")]
    plan = Plan(plan_id="p0", building_box_px=[50, 100, 950, 900], storey_name="Test",
                scale=Scale(PPM, "scalebar", "high"), crop=Crop(0, 0, SIZE, SIZE, 1.0, [SIZE, SIZE]),
                walls=walls, doors=[], windows=[], rooms=[])
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [SIZE, SIZE], "dpi": 300, "sha1": "synthetic"},
               plans=[plan], contract={"model": "none", "prompt_hashes": {}, "reasoning": {},
                                       "canvas_version": CANVAS_VERSION, "source": "model"})
    validate_state(st)
    return st


def _rect_outline(d, x0, x1, y0, y1, w):
    h = w / 2
    for y in (y0, y1):
        d.rectangle([x0 - h, y - h, x1 + h - 1, y + h - 1], fill=0)
    for x in (x0, x1):
        d.rectangle([x - h, y0 - h, x + h - 1, y1 + h - 1], fill=0)


def _sheet() -> np.ndarray:
    """The drawing: w0 as a cut section (0.5 mm outline, 6 px), w1 as a below-cut outline (0.18 mm, 2 px)."""
    im = Image.new("L", (SIZE, SIZE), 255)
    d = ImageDraw.Draw(im)
    _rect_outline(d, 100, 900, 190, 210, 6)
    _rect_outline(d, 200, 800, 595, 605, 2)
    return np.asarray(im, dtype=np.uint8).copy()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("railing")
    st = _state()
    res = build_ifc(st, tmp / "model.ifc")
    out = {}
    for name, flag in (("plain", False), ("railings", True)):
        render_sheet(res.ifc_path, 0, "tier0", 100, tmp / name, threads=1, draw_railings=flag)
        out[name] = json.loads((tmp / name / "map.json").read_text())
    return st, res, tmp, out


def _walls(m):
    return [p for p in m["primitives"] if p["kind"] == "wall_outline"]


def test_render_back_draws_railings_only_with_the_option(built):
    st, res, tmp, maps = built
    gid = res.id_map["p0"]
    plain, rail = _walls(maps["plain"]), _walls(maps["railings"])
    assert {p["globalid"] for p in plain} == {gid["w0"]}                  # render.py: no IfcRailing
    by = {p["globalid"]: p for p in rail}
    assert set(by) == {gid["w0"], gid["w1"], gid["w2"]}
    for w in ("w1", "w2"):
        assert by[gid[w]]["ifc_class"] == "IfcRailing" and by[gid[w]]["part"] == "below_cut"
    assert by[gid["w0"]]["part"] == "cut"
    assert maps["railings"]["stats"]["walls_below_cut"] == 2 and maps["plain"]["stats"]["walls_below_cut"] == 0
    # the full-height wall is drawn the same way by both (same outline in model metres)
    to_m = [np.asarray(m["sheet"]["px_to_model"]) for m in (maps["plain"], maps["railings"])]
    pts = [np.c_[np.asarray(p["points_px"]), np.ones(len(p["points_px"]))] @ A.T
           for p, A in zip((plain[0], by[gid["w0"]]), to_m)]
    assert np.allclose(pts[0], pts[1], atol=1e-3)


def test_benchmark_renderer_is_unchanged():
    """The benchmark's renderer is the frozen render.py (its SHA-1 is in every render.json); the railing option
    lives in a separate script that only the verification render-back runs."""
    assert hashlib.sha1(paths.RENDERER_SCRIPT.read_bytes()).hexdigest() == FROZEN_RENDERER_SHA1
    assert paths.RENDER_BACK_SCRIPT != paths.RENDERER_SCRIPT and paths.RENDER_BACK_SCRIPT.exists()


def test_railing_is_screened_as_a_thin_band(built):
    st, res, tmp, maps = built
    rb = {"map": tmp / "railings" / "map.json", "build_json": res.build_json}
    rep = verify(st, _sheet(), "drafting", P, rendered_back=rb)
    el = {e["id"]: e for e in rep["elements"]}
    assert rep["summary"]["absent_from_rendered_back"] == []
    assert el["w0"]["verdict"] == "supported" and el["w0"]["kind"] == "wall"
    assert el["w1"]["kind"] == "railing" and el["w1"]["verdict"] == "supported", el["w1"]["evidence"]
    assert el["w2"]["kind"] == "railing" and el["w2"]["verdict"] == "unsupported"   # not on the drawing
    assert el["w2"]["evidence"].get("reason") != "absent from the rendered-back sheet"
    # the drawn band of a railing is its thickness plus the thin outline, as for a wall below the cut
    ctx = {"mode": "drafting", "outline": 6.0, "outline_thin": 2.0}
    assert C.wall_outline({"kind": "railing", "part": "cut"}, ctx) == 2.0
    assert C.wall_outline({"kind": "wall", "part": "below_cut"}, ctx) == 2.0
    assert C.wall_outline({"kind": "wall", "part": "cut"}, ctx) == 6.0


def test_without_the_option_railings_are_absent_and_unsupported(built):
    st, res, tmp, maps = built
    rb = {"map": tmp / "plain" / "map.json", "build_json": res.build_json}
    rep = verify(st, _sheet(), "drafting", P, rendered_back=rb)
    el = {e["id"]: e for e in rep["elements"]}
    assert sorted(rep["summary"]["absent_from_rendered_back"]) == ["w1", "w2"]
    for w in ("w1", "w2"):
        assert el[w]["verdict"] == "unsupported" and el[w]["score"] == 0.0
        assert el[w]["evidence"]["reason"] == "absent from the rendered-back sheet"


def test_render_back_with_a_reused_frame_adds_only_the_railings(built, tmp_path):
    """Re-verification renders back with the stored drawing's frame (renderer --reuse): the railings are added and
    every other primitive keeps its pixel coordinates."""
    from l5.pipeline import _render_back
    st, res, tmp, maps = built
    _render_back(Path(res.ifc_path), 0, "tier0", 100, tmp_path / "again", 1, reuse=tmp / "plain" / "map.json")
    m = json.loads((tmp_path / "again" / "map.json").read_text())
    for k in ("scale_denominator", "rotation_deg", "origin_xy_m", "model_to_px"):
        assert m["sheet"][k] == maps["plain"]["sheet"][k]
    strip = lambda ps: [{k: v for k, v in p.items() if k != "id"} for p in ps]
    rest = [p for p in m["primitives"] if p.get("ifc_class") != "IfcRailing"]
    assert strip(rest) == strip(maps["plain"]["primitives"])
    assert sum(p.get("ifc_class") == "IfcRailing" for p in m["primitives"]) == 2
