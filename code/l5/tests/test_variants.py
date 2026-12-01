"""The representation ablation (R4): the 'polygon' and 'onecall' variants.

Parsers on hand-written replies (an outline with a notch, a degenerate 3-point outline, a closed ring, a
two-plan one-call reply), the rasteriser drawing a returned outline instead of its derived band, the variant
parameters and prompt hashes, and both variants end to end on a synthetic sheet with a scripted model.
"""
import json

import numpy as np
import pytest
from PIL import Image

from l5.pipeline import Params, run_sheet as run_pipeline
from l5.raster import rasterise_state
from l5.state import Crop, Plan, Scale, Wall, assign_ids, load_state, save_state, to_dict
from l5.trace import load_params, prompt_hashes
from l5.trace.detect import PlanSeed
from l5.trace.frames import SentFrame
from l5.trace.onecall import plans_from_onecall
from l5.trace.parse import clean_wall_polygons, wall_from_polygon
from l5.trace.prompts import PARAMS_PATH, PROMPT_DIR
from l5.trace.tracing import plan_from_reply
from test_trace import ScriptedModel

RECT = [[0, 0], [100, 0], [100, 10], [0, 10]]
NOTCH = [[0, 0], [40, 0], [40, 4], [60, 4], [60, 0], [100, 0], [100, 10], [0, 10]]   # notch 20 wide, 4 deep


def test_rectangle_to_axis_and_thickness():
    w = wall_from_polygon(RECT)
    assert w["thickness_px"] == pytest.approx(10.0)
    assert w["a"] == pytest.approx([0.0, 5.0]) and w["b"] == pytest.approx([100.0, 5.0])


def test_outline_with_a_notch():
    """The median width ignores the notch (it covers 20 % of the length) and the axis stays on the full band."""
    w = wall_from_polygon(NOTCH)
    assert w["thickness_px"] == pytest.approx(10.0)
    assert w["a"][1] == pytest.approx(5.0) and w["b"][1] == pytest.approx(5.0)
    assert w["a"][0] == pytest.approx(0.0) and w["b"][0] == pytest.approx(100.0)


def test_clean_wall_polygons():
    out = clean_wall_polygons([
        {"polygon": NOTCH, "kind": "railing"},
        {"polygon": [[0, 0], [10, 0], [5, 8]], "kind": "wall"},                 # 3 points: dropped
        {"polygon": RECT + [RECT[0]], "kind": "door"},                         # closed ring: closing point dropped
        {"polygon": [[0, 0], [10, 0], [10, 0], [0, 0]]},                       # 2 distinct points: dropped
        {"polygon": [[0, 0], [10, 0], [20, 0], [30, 0]]},                      # zero area: dropped
        {"polygon": "x"}, {"kind": "wall"},
    ])
    assert len(out) == 2
    assert out[0]["kind"] == "railing" and out[0]["polygon"] == [[float(x), float(y)] for x, y in NOTCH]
    assert out[1]["kind"] == "wall" and len(out[1]["polygon"]) == 4 and out[1]["thickness_px"] == pytest.approx(10)


def test_polygon_plan_in_sheet_frame_and_rasterised_as_returned():
    """Frame: crop at (100, 50), scale 0.5 (sheet = sent / 0.5 + offset). The wall keeps its outline (sheet px); the label shows the notch."""
    fr = SentFrame(100, 50, 1124, 1074, 0.5, [512, 512])
    seed = PlanSeed("p0", [100, 50, 1124, 1074])
    reply = {"walls": [{"polygon": [[x + 100, y + 100] for x, y in NOTCH], "kind": "wall"}],
             "rooms": [], "doors": [], "windows": [], "columns": []}
    plan = plan_from_reply(reply, seed, fr, "polygon")
    w = plan.walls[0]
    assert w.polygon[0] == [300.0, 250.0] and w.thickness_px == pytest.approx(20.0)
    assert w.a == pytest.approx([300.0, 260.0]) and w.b == pytest.approx([500.0, 260.0])
    lab = rasterise_state(plan, [1024, 1024])
    assert int((lab == 1).sum()) == 200 * 20 - 40 * 8          # the outline minus the notch, not the full band
    plan.walls[0].polygon = None
    assert int((rasterise_state(plan, [1024, 1024]) == 1).sum()) == 200 * 20


def test_polygon_survives_the_state_file_and_default_states_have_none(tmp_path):
    from l5.state import State
    p = Plan("p0", [0, 0, 10, 10], None, Scale(None), Crop(0, 0, 10, 10, 1.0, [10, 10]),
             walls=[Wall("", [0, 5], [10, 5], 2.0), Wall("", [0, 1], [10, 1], 2.0, polygon=[[0, 0], [10, 0], [10, 2], [0, 2]])])
    assign_ids(p)
    st = State({"path": "/x.png", "size_px": [10, 10]}, [p], {"model": "m", "prompt_hashes": {}, "reasoning": {},
                                                              "canvas_version": "canvas-1024-v1"})
    d = to_dict(st)
    assert "polygon" not in d["plans"][0]["walls"][0] and d["plans"][0]["walls"][1]["polygon"][2] == [10, 2]
    save_state(st, tmp_path / "s.json")
    assert load_state(tmp_path / "s.json").plans[0].walls[1].polygon == [[0, 0], [10, 0], [10, 2], [0, 2]]


def test_onecall_reply_to_plans():
    fr = SentFrame(0, 0, 2000, 1000, 0.5, [1000, 500])
    one = {"building_box": [10, 20, 410, 320], "storey_name": "1. KRS", "px_per_m": 50, "scale_basis": "dimension",
           "scale_note": "10 500 mm string", "walls": [{"a": [10, 20], "b": [410, 20], "thickness_px": 6, "kind": "wall"}],
           "columns": [], "rooms": [{"name": "OH", "outdoor": False, "polygon": [[20, 30], [200, 30], [200, 300]]}],
           "doors": [{"a": [100, 20], "b": [140, 20]}], "windows": []}
    [p] = plans_from_onecall(one, fr)
    assert p.building_box_px == [20.0, 40.0, 820.0, 640.0] and p.storey_name == "1. KRS"
    assert p.scale.px_per_m == 100.0 and p.scale.basis == "dimension" and p.scale.confidence == "medium"
    assert p.walls[0].a == [20.0, 40.0] and p.walls[0].thickness_px == 12.0 and p.doors[0].id == "d0"
    assert p.crop.scale == 0.5 and p.rooms[0].name == "OH"
    two = plans_from_onecall({"plans": [dict(one), {"walls": [], "px_per_m": None, "scale_basis": "nonsense"}]}, fr)
    assert [x.plan_id for x in two] == ["p0", "p1"]
    assert two[1].building_box_px == [0.0, 0.0, 2000.0, 1000.0] and two[1].scale.px_per_m is None
    assert two[1].scale.basis == "none" and "nonsense" in two[1].scale.note
    assert plans_from_onecall(None, fr) == [] and plans_from_onecall("x", fr) == []


def test_variant_params_and_hashes():
    assert load_params() == json.loads(PARAMS_PATH.read_text())          # default: exactly params.json
    pp = load_params(variant="polygon")
    assert pp["trace"]["prompt"] == "trace_polygon" and pp["refine"]["fix_prompt"] == "fix_polygon"
    assert pp["guard"] is False and pp["trace"]["wall_format"] == "polygon"
    oc = load_params(variant="onecall")
    assert oc["onecall"]["max_edge"] == 3000 and oc["guard"] is False
    assert set(prompt_hashes()) == {"detect", "trace", "focus", "fix"}
    assert set(prompt_hashes("polygon")) == {"detect", "trace_polygon", "focus", "fix_polygon"}
    assert set(prompt_hashes("onecall")) == {"onecall"}
    t, tp = (PROMPT_DIR / "trace.txt").read_text(), (PROMPT_DIR / "trace_polygon.txt").read_text()
    for part in ("- columns:", "- rooms:", "- doors:", "- windows:", "Drafting conventions"):
        assert t[t.index(part):].split("\n")[0] == tp[tp.index(part):].split("\n")[0]
    with pytest.raises(ValueError):
        load_params(variant="nope")


def _sheet(tmp_path):
    arr = np.full((300, 400), 255, np.uint8)
    arr[145:155, 50:350] = 0
    img = tmp_path / "s.png"
    Image.fromarray(arr).save(img)
    return img


def test_polygon_variant_end_to_end(tmp_path):
    img = _sheet(tmp_path)
    m = ScriptedModel({
        "detect": json.dumps({"building_box": [0, 0, 2048, 1536], "px_per_m": None, "scale_basis": "none"}),
        "trace": json.dumps({"walls": [{"polygon": [[50, 148], [350, 148], [350, 152], [50, 152]], "kind": "wall"}],
                             "columns": [], "rooms": [], "doors": [], "windows": []}),
        "refine1_focus": json.dumps({"focus": [{"sign": "+", "box": [40, 130, 360, 170], "reason": "too thin"}]}),
        "refine1_fix": json.dumps({"walls": [{"polygon": [[50, 145], [350, 145], [350, 155], [50, 155]], "kind": "wall"}]}),
        "refine2_focus": json.dumps({"focus": []}),
    })
    s = run_pipeline(img, tmp_path / "run", "syn", m, {"detect", "trace", "refine", "guard"}, Params(variant="polygon"),
                     "scan")
    assert s["stages"]["model"]["states"] == ["trace", "refine1", "refine2"]
    fix_prompt = dict(m.seen)["refine1_fix"]
    assert "- polygon [[50, 148], [350, 148], [350, 152], [50, 152]] wall" in fix_prompt
    st = load_state(tmp_path / "run" / "state" / "syn" / "refine2.json")
    w = st.plans[0].walls[0]
    assert w.polygon[0] == [50.0, 145.0] and w.thickness_px == pytest.approx(10.0)
    assert st.contract["pipeline_version"].endswith("+polygon") and "trace_polygon" in st.contract["prompt_hashes"]
    g = load_state(tmp_path / "run" / "state" / "syn" / "guarded.json")
    assert g.contract["guard"]["mode"] == "off" and g.plans[0].walls[0].thickness_px == w.thickness_px


def test_onecall_variant_end_to_end(tmp_path):
    img = _sheet(tmp_path)
    m = ScriptedModel({"onecall": json.dumps({
        "building_box": [40, 140, 360, 160], "storey_name": None, "px_per_m": 50, "scale_basis": "doors",
        "walls": [{"a": [50, 150], "b": [350, 150], "thickness_px": 10, "kind": "wall"}], "columns": [], "rooms": [],
        "doors": [], "windows": []})})
    s = run_pipeline(img, tmp_path / "run", "syn", m, {"detect", "trace", "refine", "guard"}, Params(variant="onecall"),
                     "scan")
    assert [x[0] for x in m.seen] == ["onecall"] and s["stages"]["model"]["states"] == ["trace"]
    st = load_state(tmp_path / "run" / "state" / "syn" / "trace.json")
    assert st.contract["prompt_hashes"] == prompt_hashes("onecall") and st.plans[0].scale.px_per_m == 50.0
    assert st.contract["reasoning"] == {"onecall": "medium"}
    assert (tmp_path / "run" / "raw" / "syn" / "onecall.json").exists()
    lines = [json.loads(l) for l in (tmp_path / "run" / "timing.jsonl").read_text().splitlines()]
    assert next(l for l in lines if l["stage"] == "trace")["n_calls"] == 1
    assert load_state(tmp_path / "run" / "state" / "syn" / "guarded.json").contract["guard"]["mode"] == "off"


def test_effort_by_arm():
    """The per-arm effort word replaces every stage's word for that arm only; the other arms keep params.json."""
    base = json.loads(PARAMS_PATH.read_text())
    w = base["effort_by_arm"]["anthropic"]
    from l5.trace.pipeline import reasoning
    assert set(reasoning(load_params(arm="anthropic")).values()) == {w}
    assert load_params(arm="anthropic")["effort_override"] == {"arm": "anthropic", "effort": w}
    assert load_params(arm="openai") == base and load_params() == base
    assert load_params(variant="onecall", arm="anthropic")["onecall"]["effort"] == w
