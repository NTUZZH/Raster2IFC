"""Scale-bar-only ablation (scripts/make_scalebar_variant.py) on a synthetic two-storey state, with no run folder.

Storey p0 reads its scale from a scale bar and keeps it; storey p1 reads it from doors and takes the build's
no-scale fallback (1:100 at 300 dpi). Geometry stays in sheet pixels and is untouched; the built IFC carries the
kept scale on p0 and the fallback on p1.
"""
import copy
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

from l5.build import build_ifc
from l5.build.ifc_writer import load_params as load_build_params
from l5.state import CANVAS_VERSION, Crop, Opening, Plan, Room, Scale, State, Wall, save_state, to_dict, validate_state

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_scalebar_variant.py"


def _module():
    spec = importlib.util.spec_from_file_location("make_scalebar_variant", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _plan(pid: str, dx: float, scale: Scale) -> Plan:
    W = [Wall("w0", [100 + dx, 100], [500 + dx, 100], 20.0), Wall("w1", [500 + dx, 100], [500 + dx, 400], 20.0),
         Wall("w2", [500 + dx, 400], [100 + dx, 400], 20.0), Wall("w3", [100 + dx, 400], [100 + dx, 100], 20.0)]
    D = [Opening("d0", [200 + dx, 400], [290 + dx, 400])]
    R = [Room("r0", "Living", False, [[100 + dx, 100], [500 + dx, 100], [500 + dx, 400], [100 + dx, 400]])]
    box = [80 + dx, 80, 520 + dx, 420]
    return Plan(plan_id=pid, building_box_px=box, storey_name=None, scale=scale,
                crop=Crop(box[0], box[1], box[2], box[3], 1.0, [440, 340]), walls=W, doors=D, rooms=R)


def _state() -> State:
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [1200, 500], "dpi": 300, "sha1": "synthetic"},
               plans=[_plan("p0", 0.0, Scale(50.0, "scalebar", "high", "bar of 5 m")),
                      _plan("p1", 600.0, Scale(70.0, "doors", "medium", "doors at 0.85 m"))],
               contract={"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": CANVAS_VERSION,
                         "source": "model"})
    validate_state(st)
    return st


def test_scale_bar_kept_other_basis_replaced(tmp_path):
    m = _module()
    fb = float(load_build_params()["fallback_px_per_m"])
    assert fb == pytest.approx(118.110236)
    st = _state()
    before = copy.deepcopy(to_dict(st))
    out, recs = m.scalebar_only(st, fb)
    validate_state(out)
    assert to_dict(st) == before                                     # the input state is not modified
    p0, p1 = out.plans
    assert (p0.scale.px_per_m, p0.scale.basis, p0.scale.confidence) == (50.0, "scalebar", "high")
    assert (p1.scale.px_per_m, p1.scale.basis, p1.scale.confidence) == (fb, "none", "none")
    for a, b in zip(st.plans, out.plans):                            # every traced element kept as it was
        assert [to_dict(State(st.sheet, [a], st.contract))["plans"][0][k] for k in ("walls", "doors", "rooms")] == \
               [to_dict(State(st.sheet, [b], st.contract))["plans"][0][k] for k in ("walls", "doors", "rooms")]
    r0, r1 = recs
    assert r0["action"] == "kept" and r0["build_px_per_m"] == 50.0
    assert r1["action"] == "replaced" and r1["original"] == {"px_per_m": 70.0, "basis": "doors",
                                                             "confidence": "medium", "note": "doors at 0.85 m"}
    assert r1["state_px_per_m"] == fb and r1["build_px_per_m"] == fb
    assert out.contract["scale_rule"]["replaced"] == ["p1"]

    res = build_ifc(out, tmp_path / "model.ifc")                     # the unchanged build step
    built = {p["plan_id"]: p["px_per_m"] for p in json.loads(Path(res.build_json).read_text())["plans"]}
    assert built == {"p0": pytest.approx(50.0), "p1": pytest.approx(fb)}


def test_source_input_needs_a_final_item(tmp_path):
    m = _module()
    src = tmp_path / "src"
    d = src / "state" / "k1"
    d.mkdir(parents=True)
    assert m.source_input(src, "k1")[0] is None                      # no guarded state yet
    st = _state()
    save_state(st, d / "refine2.json")
    g = copy.deepcopy(st)
    g.contract = dict(g.contract, guard={"mode": "scan", "params_sha1": "x", "input": "refine2.json"})
    save_state(g, d / "guarded.json")
    p, why = m.source_input(src, "k1")
    assert p == d / "refine2.json" and why == "ok"
    later = time.time() + 5                                          # input rewritten after the guard ran
    os.utime(d / "refine2.json", (later, later))
    p, why = m.source_input(src, "k1")
    assert p is None and "not final" in why
