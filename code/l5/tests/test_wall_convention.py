"""Wall convention (l5.measure.wallconv), the entry points of the two algorithms (l5.algorithms.dgwm, dgca) and the
ablation switch of the measurement (environment variable L5_ABLATION), on synthetic drafting sheets: four parallel
horizontal walls of true thickness T, drawn either as solid bands (the filled convention) or as outlined section
polygons with hatching (the benchmark renderer's convention, strokes of OUTLINE px centred on the faces)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG))

from synth_sheets import OUTLINE, blank, outlined_band, plan_of, solid_band, state_of  # noqa: E402

from l5.algorithms import dgca, dgwm  # noqa: E402
from l5.io import load_sheet  # noqa: E402
from l5.measure import load_params as guard_params  # noqa: E402
from l5.measure import wallconv as WC  # noqa: E402
from l5.pipeline import Params, SheetJob, run_sheet  # noqa: E402
from l5.state import load_state, save_state  # noqa: E402

T = 24.0                              # true wall thickness, px
YS = (80.0, 170.0, 260.0, 350.0)      # wall axes
X0, X1 = 100.0, 540.0


def _sheet(tmp_path: Path, style: str) -> Path:
    im, d = blank()
    for y in YS:
        if style == "filled":
            solid_band(d, X0, X1, y, T)
        elif style == "outlined":
            outlined_band(d, X0, X1, y, T)                  # hatched interior (renderer tier 1)
    p = tmp_path / f"{style}.png"
    im.save(p, dpi=(300, 300))
    return p


def _state(img: Path, t0: float = 18.0):
    return state_of(plan_of(walls=[((X0, y), (X1, y), t0) for y in YS]), path=str(img))


def _t(st) -> list[float]:
    return [round(float(w.thickness_px), 2) for w in st.plans[0].walls]


# ------------------------------------------------------------------ wallconv module
def test_filled_block_changes_only_the_filled_flag_the_band_minimum_and_the_lower_bound():
    gp, wp = guard_params()["drafting"], WC.load_params()
    fb = WC.filled_block(gp, wp)
    assert fb["filled"] is True and fb["filled_min_run_px"] == 1.0 and fb["ratio_lo"] == 0.25
    assert {k: v for k, v in fb.items() if k not in ("filled", "filled_min_run_px", "ratio_lo")} == \
        {k: v for k, v in gp.items() if k != "ratio_lo"}


def test_the_frozen_constants_are_the_ones_of_the_paper():
    assert WC.load_params()["_sha1"].startswith("c2c1c193")


def test_a_stated_convention_applies_to_every_plan_and_an_unknown_one_is_refused():
    st = _state(Path("x.png"))
    conv, rec = WC.resolve("filled", None, st.plans, guard_params(), WC.load_params())
    assert conv == {"p0": "filled"} and rec == {"stated": "filled", "plans": {"p0": "filled"}}
    with pytest.raises(ValueError):
        WC.resolve("hatched", None, st.plans, guard_params(), WC.load_params())


@pytest.mark.parametrize("style,expected", [("filled", "filled"), ("outlined", "outlined"), ("blank", "none")])
def test_auto_decides_the_convention_from_the_drawing(tmp_path, style, expected):
    img = _sheet(tmp_path, style)
    sheet = load_sheet(img)
    ev = WC.decide(sheet.gray, _state(img).plans[0], guard_params(), WC.load_params(), sheet.dpi)
    assert ev["decision"] == expected
    conv, rec = WC.resolve("auto", sheet.gray, _state(img).plans, guard_params(), WC.load_params(), sheet.dpi)
    assert conv == {"p0": "filled" if expected == "filled" else "outlined"} and rec["stated"] == "auto"


# ------------------------------------------------------------------ DGWM on the two conventions
def test_dgwm_measures_a_solid_band_as_the_wall_thickness_under_the_filled_convention(tmp_path):
    img = _sheet(tmp_path, "filled")
    g, rec = dgwm(_state(img), load_sheet(img), "drafting", "filled", fit=False)
    assert all(abs(t - T) <= 1.0 for t in _t(g)), _t(g)
    assert rec["plans"] == {"p0": "filled"} and g.contract["wall_convention"]["stated"] == "filled"


def test_dgwm_subtracts_the_stroke_on_an_outlined_drawing_and_writes_no_convention_record(tmp_path):
    img = _sheet(tmp_path, "outlined")
    g, rec = dgwm(_state(img), load_sheet(img), "drafting", None, fit=False)
    assert all(abs(t - T) <= 1.5 for t in _t(g)), _t(g)
    assert rec is None and "wall_convention" not in g.contract
    g2, rec2 = dgwm(_state(img), load_sheet(img), "drafting", "outlined", fit=False)
    assert _t(g2) == _t(g) and rec2["plans"] == {"p0": "outlined"} and "wall_convention" not in g2.contract


def test_dgwm_equals_the_guard_stage_of_the_pipeline(tmp_path):
    """The entry point and the pipeline's guard stage (with the ink fit) write the same measured IR."""
    for style, conv in (("filled", "filled"), ("outlined", None)):
        img = _sheet(tmp_path, style)
        st = _state(img)
        sf = tmp_path / f"{style}_in.json"
        save_state(st, sf)
        run_sheet(img, tmp_path / f"run_{style}", "s", None, {"guard"},
                  Params(fit=True, wall_convention=conv), "drafting", SheetJob("s", str(img)), sf)
        piped = (tmp_path / f"run_{style}" / "state" / "s" / "guarded.json").read_text()
        g, _ = dgwm(load_state(sf), load_sheet(img), "drafting", conv, fit=True, input_name=sf.name)
        save_state(g, tmp_path / f"{style}_dgwm.json")
        assert (tmp_path / f"{style}_dgwm.json").read_text() == piped


def test_guard_off_copies_the_ir_and_records_the_mode(tmp_path):
    img = _sheet(tmp_path, "filled")
    g, rec = dgwm(_state(img), load_sheet(img), "drafting", "filled", fit=False, guard_off=True)
    assert _t(g) == [18.0] * 4 and rec is None and g.contract["guard"]["mode"] == "off"


# ------------------------------------------------------------------ DGCA
def test_dgca_equals_the_verify_stage_of_the_pipeline(tmp_path):
    img = _sheet(tmp_path, "filled")
    sf = tmp_path / "in.json"
    save_state(_state(img), sf)
    run = tmp_path / "run"
    run_sheet(img, run, "s", None, {"guard", "build", "verify"}, Params(), "scan", SheetJob("s", str(img)), sf)
    out = dgca(run / "state" / "s" / "guarded.json", load_sheet(img), run / "ifc" / "s" / "model.ifc",
               tmp_path / "audit", "scan")
    assert len(out) == 1 and out[0]["plan_id"] == "p0" and out[0]["rendered_back"] is None
    assert (tmp_path / "audit" / "report.json").read_text() == (run / "verify" / "s" / "report.json").read_text()
    rep = json.loads((tmp_path / "audit" / "report.json").read_text())
    assert out[0]["review_list_length"] == rep["summary"]["review_list_length"]


def test_the_command_line_entry_points_run(tmp_path):
    img = _sheet(tmp_path, "filled")
    sf = tmp_path / "ir.json"
    save_state(_state(img), sf)
    r = subprocess.run([sys.executable, "-B", str(PKG / "cli.py"), "dgwm", "--state-file", str(sf), "--image", str(img),
                        "--out", str(tmp_path / "m.json"), "--mode", "drafting", "--wall-convention", "filled",
                        "--no-fit"], capture_output=True, text=True, cwd=PKG)
    assert r.returncode == 0, r.stderr
    summ = json.loads(r.stdout.strip().splitlines()[-1])
    assert summ["walls"] == 4 and summ["wall_convention"] == {"p0": "filled"}
    assert all(abs(t - T) <= 1.0 for t in _t(load_state(tmp_path / "m.json")))
    assert (tmp_path / "m_wallconv.json").exists()
    a = __import__("cli").parser().parse_args(["dgca", "--state-file", "s.json", "--image", "i.png", "--ifc", "m.ifc",
                                               "--out", "o", "--tier", "tier1", "--scale", "100"])
    assert a.tier == "tier1" and a.scale == 100 and a.detect is None


# ------------------------------------------------------------------ ablation switch
_PROBE = """
import json, sys
sys.path.insert(0, {pkg!r})
from l5.algorithms import dgwm
from l5.io import load_sheet
from l5.measure import drafting
from l5.state import load_state
g, _ = dgwm(load_state({state!r}), load_sheet({img!r}), "drafting", None, fit=False)
print(json.dumps({{"abl": sorted(drafting.ABL), "ws_sub": drafting._ws_sub(5.0),
                  "median": drafting._AGG is __import__("numpy").median,
                  "t": [round(float(w.thickness_px), 2) for w in g.plans[0].walls]}}))
"""


def _probe(tmp_path, img, value):
    sf = tmp_path / "ir.json"
    save_state(_state(img), sf)
    env = {k: v for k, v in os.environ.items() if k != "L5_ABLATION"}
    if value is not None:
        env["L5_ABLATION"] = value
    r = subprocess.run([sys.executable, "-B", "-c", _PROBE.format(pkg=str(PKG), state=str(sf), img=str(img))],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_without_the_ablation_switch_the_measurement_is_the_published_one(tmp_path):
    img = _sheet(tmp_path, "outlined")
    p = _probe(tmp_path, img, None)
    assert p["abl"] == [] and p["ws_sub"] == 5.0 and p["median"]
    g, _ = dgwm(_state(img), load_sheet(img), "drafting", None, fit=False)
    assert p["t"] == _t(g)


def test_the_ablation_without_stroke_subtraction_measures_the_drawn_band(tmp_path):
    img = _sheet(tmp_path, "outlined")
    base, abl = _probe(tmp_path, img, None), _probe(tmp_path, img, "sigma0")
    assert abl["abl"] == ["sigma0"] and abl["ws_sub"] == 0.0 and abl["median"]
    assert all(abs((a - b) - OUTLINE) <= 1.5 for a, b in zip(abl["t"], base["t"])), (abl["t"], base["t"])


def test_the_ablation_switch_takes_a_comma_list(tmp_path):
    img = _sheet(tmp_path, "outlined")
    p = _probe(tmp_path, img, "mean,nogate")
    assert p["abl"] == ["mean", "nogate"] and not p["median"] and p["ws_sub"] == 5.0
