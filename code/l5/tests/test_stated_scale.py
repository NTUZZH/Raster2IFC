"""A scale stated by the user (`cli.py run|pipeline-from-state --stated-scale N [--stated-resolution D]`, manifest
columns stated_scale and stated_resolution, l5.measure.stated_scale): the input and its conversion, the order of the
resolution and the refusal without one, the source of the delivered scale named in the record, the IFC file and the
verification report, the comparisons with a scale bar and with a recorded resolution, the lengths of a built model at
the true scale, and the rejection of a value that is not a scale or a resolution."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from l5.measure import stated_scale as ss
from l5.pipeline import Params, SheetJob, run_sheet
from l5.state import State, from_dict, load_state, save_state

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_scale_estimate import synth_plan  # noqa: E402

ROOT = HERE.parents[2]
CONTRACT = {"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": "canvas-1024-v1"}
DEV_KEY = "bs_duplex_s1_tier0_100_clean"                     # a development sheet (data/split_ids.json), no scale bar
DEV_DIR = ROOT / "data/rendered/bs_duplex/storey_1/tier0/100/clean"
K_TRUE = 118.110236                                           # 1:100 at 300 dpi, the sheet's ground-truth record


# ------------------------------------------------------------------ helpers
def _sheet(tmp_path: Path, name: str = "sheet.png", dpi: float | None = 300) -> Path:
    p = tmp_path / name
    im = Image.fromarray(np.full((700, 1000), 255, np.uint8))
    im.save(p, **({"dpi": (dpi, dpi)} if dpi else {}))
    return p


def _state(img: Path, basis: str, k_read) -> State:
    d = synth_plan(60.0, basis=basis, k_read=k_read)
    d["crop"] = {"x0": 0, "y0": 0, "x1": 1000, "y1": 700, "scale": 1.0, "sent_size": [1000, 700]}
    return from_dict({"sheet": {"path": str(img), "size_px": [1000, 700]}, "contract": dict(CONTRACT), "plans": [d],
                      "version": "geometry-v1"})


def _run(tmp_path: Path, name: str, img: Path, state: State, params: Params, stated=None,
         stages=("guard", "build", "verify"), mode: str = "scan", stated_dpi=None) -> tuple[State, dict | None]:
    sf = tmp_path / f"{name}_in.json"
    save_state(state, sf)
    run_sheet(img, tmp_path / name, "s", None, set(stages), params, mode,
              SheetJob("s", str(img), stated_scale=stated, stated_resolution=stated_dpi), sf)
    g = load_state(tmp_path / name / "state" / "s" / "guarded.json")
    rp = tmp_path / name / "verify" / "s" / "report.json"
    return g, (json.loads(rp.read_text()) if rp.exists() else None)


def _plan(basis: str, k, refinement=None):
    st = _state(Path("/nonexistent.png"), basis, k)
    st.plans[0].refinement = refinement
    return st.plans[0]


# ------------------------------------------------------------------ input and conversion
def test_the_input_is_a_denominator_given_as_n_or_1_to_n_and_converts_with_the_sheet_resolution():
    assert ss.parse_denominator("100") == 100.0 and ss.parse_denominator(" 1:50 ") == 50.0
    assert ss.parse_denominator(200) == 200.0 and ss.parse_denominator("1:62.5") == 62.5
    assert abs(ss.px_per_m(100, 300) - K_TRUE) < 1e-6 and abs(ss.px_per_m(200, 300) - 59.055118) < 1e-6
    assert abs(ss.px_per_m(100, 600) / ss.px_per_m(100, 300) - 2.0) < 1e-12
    assert ss.fmt_scale(100.0) == "1:100" and ss.fmt_scale(62.5) == "1:62.5"
    assert ss.parse_resolution("300") == 300.0 and ss.parse_resolution("600 dpi") == 600.0
    assert ss.display_dpi(200, 300) == 200.0 and ss.display_dpi(None, 300) == 300.0
    assert ss.display_dpi(None, None) == 300.0 and ss.display_dpi(299.9994, None) == 300.0


@pytest.mark.parametrize("bad", ["0", "-100", "1:0", "1:-5", "abc", "1:abc", "2:100", "", "nan", "inf", "-inf"])
def test_a_value_that_is_not_a_scale_is_rejected(bad):
    with pytest.raises(ValueError):
        ss.parse_denominator(bad)
    import cli
    for cmd in (["pipeline-from-state", "--run", "x"], ["run", "--manifest", "m.tsv", "--run", "x"]):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(cmd + ["--stated-scale", bad])


@pytest.mark.parametrize("bad", ["0", "-300", "abc", "", "nan", "inf", "dpi", "300 px"])
def test_a_value_that_is_not_a_resolution_is_rejected(bad):
    with pytest.raises(ValueError):
        ss.parse_resolution(bad)
    import cli
    for cmd in (["pipeline-from-state", "--run", "x"], ["run", "--manifest", "m.tsv", "--run", "x"]):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(cmd + ["--stated-scale", "100", "--stated-resolution", bad])


def test_the_option_belongs_to_the_building_commands_only():
    import cli
    a = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--stated-scale", "1:100"])
    assert a.stated_scale == 100.0 and cli._from_state_params(a).stated_scale
    assert cli.parser().parse_args(["run", "--manifest", "m", "--run", "x", "--stated-scale", "50"]).stated_scale == 50
    for cmd in (["dry", "--manifest", "m", "--run", "x"], ["verify", "--manifest", "m", "--run", "x"]):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(cmd + ["--stated-scale", "100"])
    b = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--scale", "100"])
    assert b.stated_scale is None and not cli._from_state_params(b).stated_scale
    keys = set(cli._local_config(b))                       # configs of runs without the input are unchanged
    assert keys == {"mode", "tier", "scale", "guard_params_sha1", "build_params_sha1", "verify_thresholds_sha1"}
    c = cli._local_config(a)
    assert c["stated_scale"] == 100.0 and c["stated_scale_column"] is False and c["stated_resolution"] is None
    d = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--stated-scale", "100", "--stated-resolution",
                                 "200"])
    assert d.stated_resolution == 200.0 and cli._local_config(d)["stated_resolution"] == 200.0
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["dry", "--manifest", "m", "--run", "x", "--stated-resolution", "300"])
    e = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--state-file", "s.json", "--key", "k",
                                 "--stated-resolution", "300"])
    with pytest.raises(SystemExit, match="used only with a stated scale"):
        cli._check_stated(e, [])


def test_the_scale_limit_is_the_one_of_the_sheet_criterion():
    from l5.eval.ifc_level import default_tolerances
    assert ss.LIMIT_PCT == default_tolerances(K_TRUE)["scale_pct"]
    from l5.build import load_params
    assert ss.FALLBACK_PX_PER_M == load_params()["fallback_px_per_m"]


# ------------------------------------------------------------------ the sources of the delivered scale
def test_the_source_of_the_delivered_scale_is_named():
    k = ss.px_per_m(200, 300)
    stated = ss.apply_to_plan(_plan("doors", 78.0), 200, ss.stated_resolution(None, 300, None))
    r = ss.delivered_scale(stated)
    assert r["source"] == "scale stated by the user" and r["px_per_m"] == k and r["scale"] == "1:200"
    assert r["interval_px_per_m"] is None and r["warning"] is None
    bar = ss.delivered_scale(_plan("scalebar", 62.0), 300)
    assert bar["source"] == "scale bar" and bar["px_per_m"] == 62.0 and bar["interval_px_per_m"] is None
    est = {"replaced": True, "estimate": {"lo": 55.0, "hi": 66.0, "cues": ["doors", "walls"]}}
    e = ss.delivered_scale(_plan("doors", 60.5, {"scale_estimate": est}), 300)
    assert e["source"] == "estimated scale" and e["interval_px_per_m"] == [55.0, 66.0]
    assert e["detail"] == "combined estimate from doors, walls"
    d = ss.delivered_scale(_plan("doors", 78.0), 300)
    assert d["source"] == "estimated scale" and d["interval_px_per_m"] is None and "door openings" in d["detail"]
    f = ss.delivered_scale(_plan("none", None), 300)
    assert f["source"] == "estimated scale" and f["px_per_m"] == ss.FALLBACK_PX_PER_M and f["scale"] == "1:100"
    dim = ss.delivered_scale(_plan("dimension", 59.0), 300)
    assert dim["source"] == "dimension string"


def test_the_three_sources_in_the_reports_of_one_run_with_a_stated_scale_column(tmp_path):
    """pipeline-from-state over a manifest whose stated_scale column holds a value for one sheet only: that sheet is
    built at the stated scale, the other sheets keep the scale bar or the estimate, and every report names its source."""
    import cli
    img = _sheet(tmp_path)
    src = tmp_path / "root" / "src"
    recs = {"a": ("doors", 78.0), "b": ("scalebar", 62.0), "c": ("doors", 78.0)}
    for key, (basis, k) in recs.items():
        save_state(_state(img, basis, k), src / "state" / key / "refine2.json")
    man = tmp_path / "m.tsv"
    man.write_text("plan_id\timage\ttier\tscale\tgt_dir\tstated_scale\n"
                   f"a\t{img}\t\t\t\t1:200\nb\t{img}\t\t\t\t\nc\t{img}\t\t\t\t\n")
    # in a subprocess started in this package: the batch's worker processes import `cli` by name, and in the whole
    # suite another test puts a different copy of the package first on sys.path
    p = subprocess.run([sys.executable, "-B", "cli.py", "pipeline-from-state", "--source-run", "src", "--manifest",
                        str(man), "--run", "v", "--mode", "scan", "--guard", "off", "--scale-estimate", "--workers", "1",
                        "--runs-root", str(tmp_path / "root")], cwd=HERE.parent, capture_output=True, text=True)
    assert p.returncode == 0 and "3 of 3 plans built" in p.stdout, p.stderr[-2000:]
    out = tmp_path / "root" / "v"
    rep = {k: json.loads((out / "verify" / k / "report.json").read_text())["summary"]["delivered_scale"] for k in recs}
    g = {k: load_state(out / "state" / k / "guarded.json") for k in recs}
    assert rep["a"]["source"] == "scale stated by the user" and rep["a"]["scale"] == "1:200"
    assert g["a"].plans[0].scale.px_per_m == ss.px_per_m(200, 300) == rep["a"]["px_per_m"]
    assert "scale_estimate" not in g["a"].contract and "scale_estimate" not in (g["a"].plans[0].refinement or {})
    assert g["a"].contract["scale_stated"]["scale_estimate"] == "not applied: the scale is stated by the user"
    assert rep["b"]["source"] == "scale bar" and g["b"].plans[0].scale.px_per_m == 62.0
    assert rep["c"]["source"] == "estimated scale" and rep["c"]["interval_px_per_m"] is not None
    lo, hi = rep["c"]["interval_px_per_m"]
    assert lo < g["c"].plans[0].scale.px_per_m < hi and g["c"].plans[0].scale.px_per_m != 78.0
    assert g["b"].contract["scale_stated"] == {"denominator": None, "note": "no scale stated for this sheet"}
    cfg = json.loads((out / "config.json").read_text())["pipeline_from_state"]
    assert cfg["stated_scale"] is None and cfg["stated_scale_column"] is True
    assert json.loads((out / "summary" / "a.json").read_text())["stated_scale"] == 200.0
    from l5.build import read_back
    st = read_back(out / "ifc" / "a" / "model.ifc")["storeys"][0]
    assert st["px_per_m"] == ss.px_per_m(200, 300) and st["scale_basis"] == "doors"
    import ifcopenshell
    import ifcopenshell.util.element as ue
    for e in ifcopenshell.open(str(out / "ifc" / "a" / "model.ifc")).by_type("IfcBuildingStorey"):
        note = ue.get_psets(e)["Raster2IFC_Source"]["ScaleNote"]
        assert note.startswith("scale stated by the user: 1:200 (59.06 px/m at 300 dpi, resolution recorded in the "
                               "image file);")
    # re-verification of the stored run keeps naming the sources
    for key in recs:
        assert cli.reverify_sheet(out, key)["status"] == "ok"
        assert json.loads((out / "verify" / key / "report.json").read_text())["summary"]["delivered_scale"] == rep[key]


def test_the_run_command_takes_the_option_and_the_column(tmp_path):
    """`cli.py run` with the local stages only over records already in the run folder: the option gives every sheet
    its scale, a manifest cell overrides it for its sheet."""
    import cli
    img = _sheet(tmp_path)
    root = tmp_path / "root"
    for key in ("a", "b"):
        save_state(_state(img, "doors", 78.0), root / "r" / "state" / key / "refine2.json")
    man = tmp_path / "m.tsv"
    man.write_text(f"plan_id\timage\tstated_scale\na\t{img}\t\nb\t{img}\t1:100\n")
    assert cli.main(["run", "--manifest", str(man), "--run", "r", "--stages", "guard,build,verify", "--mode", "scan",
                     "--workers", "1", "--stated-scale", "200", "--runs-root", str(root)]) == 0
    k = {key: load_state(root / "r" / "state" / key / "guarded.json").plans[0].scale.px_per_m for key in ("a", "b")}
    assert k == {"a": ss.px_per_m(200, 300), "b": ss.px_per_m(100, 300)}
    cfg = json.loads((root / "r" / "config.json").read_text())
    assert cfg["stated_scale"] == 200.0 and cfg["stated_scale_column"] is True


def test_a_run_without_the_input_writes_no_source_and_no_record(tmp_path):
    img = _sheet(tmp_path)
    g, rep = _run(tmp_path, "off", img, _state(img, "doors", 78.0), Params(guard_off=True), stated=150.0)
    assert g.plans[0].scale.px_per_m == 78.0 and "scale_stated" not in g.contract     # a job value alone is not used
    assert "scale_stated" not in (g.plans[0].refinement or {}) and "delivered_scale" not in rep["summary"]


def test_the_stated_scale_reaches_the_guard_and_the_verification(tmp_path, monkeypatch):
    """The stated scale enters the record before the guard (the guard reads the plan's scale for its limits in
    metres), and the verification report's px_per_m is the stated value."""
    import l5.algorithms as alg      # the pipeline's guard stage measures through l5.algorithms.dgwm
    seen, real = [], alg.guard_state

    def spy(st, *a, **kw):
        seen.append([p.scale.px_per_m for p in st.plans])
        return real(st, *a, **kw)
    monkeypatch.setattr(alg, "guard_state", spy)
    img = _sheet(tmp_path)
    g, rep = _run(tmp_path, "on", img, _state(img, "doors", 78.0), Params(stated_scale=True), stated=200.0,
                  mode="scan")
    k = ss.px_per_m(200, 300)
    assert seen == [[k]]
    assert g.contract["guard"]["mode"] == "scan" and g.plans[0].scale.px_per_m == k
    assert rep["summary"]["px_per_m"] == k and rep["summary"]["delivered_scale"]["source"] == "scale stated by the user"
    assert g.contract["scale_stated"]["dpi_source"] == "recorded in the image file"
    assert g.plans[0].scale.note.startswith("scale stated by the user: 1:200 (59.06 px/m at 300 dpi, resolution "
                                            "recorded in the image file)")
    assert "the reading model read 78.00 px/m from the door openings" in g.plans[0].scale.note


# ------------------------------------------------------------------ comparison with a scale bar
def test_a_scale_bar_that_differs_by_more_than_2_percent_gives_a_warning_and_the_stated_scale_decides(tmp_path):
    img = _sheet(tmp_path)
    bar = 118.7                                    # a scale-bar reading of a 1:100 sheet (+0.50 % against the truth)
    ok, rep_ok = _run(tmp_path, "ok", img, _state(img, "scalebar", bar), Params(guard_off=True, stated_scale=True),
                      stated=100.0)
    rec = ok.plans[0].refinement["scale_stated"]
    assert rec["scale_bar_px_per_m"] == bar and abs(rec["difference_pct"] - (100 * (K_TRUE / bar - 1))) < 1e-3
    assert rec["warning"] is None and ok.contract["scale_stated"]["warnings"] == []
    assert rep_ok["summary"]["delivered_scale"]["warning"] is None
    assert "scale bar -0.5 %" in rep_ok["summary"]["delivered_scale"]["detail"]
    off, rep = _run(tmp_path, "off", img, _state(img, "scalebar", bar), Params(guard_off=True, stated_scale=True),
                    stated=95.0)
    k95 = ss.px_per_m(95, 300)
    w = rep["summary"]["delivered_scale"]["warning"]
    assert off.plans[0].scale.px_per_m == k95 == rep["summary"]["delivered_scale"]["px_per_m"]
    assert w == ("The scale stated by the user (1:95) differs from the scale bar (1:99.5) by +4.7 %, more than the "
                 "2 % limit; the stated scale is used.")
    assert off.contract["scale_stated"]["warnings"] == ["p0"]
    from l5.build import read_back
    assert read_back(tmp_path / "off" / "ifc" / "s" / "model.ifc")["storeys"][0]["px_per_m"] == k95
    # the limit itself: 1.99 % passes, 2.01 % warns; a sheet without a scale-bar reading is not compared
    assert ss.compare_with_scale_bar(bar * 1.0199, bar, 300)["warning"] is None
    assert ss.compare_with_scale_bar(bar * 1.0201, bar, 300)["warning"] is not None
    assert ss.compare_with_scale_bar(bar * 0.9801, bar, 300)["warning"] is None
    assert ss.compare_with_scale_bar(bar * 0.9799, bar, 300)["warning"] is not None
    doors = ss.apply_to_plan(_plan("doors", 140.0), 100, ss.stated_resolution(300, None, None)).refinement["scale_stated"]
    assert doors["scale_bar_px_per_m"] is None and doors["difference_pct"] is None and doors["warning"] is None


def test_a_manifest_cell_that_is_not_a_scale_stops_the_command_before_any_build(tmp_path):
    import cli
    img = _sheet(tmp_path)
    save_state(_state(img, "doors", 78.0), tmp_path / "root" / "src" / "state" / "a" / "refine2.json")
    man = tmp_path / "m.tsv"
    man.write_text(f"plan_id\timage\tstated_scale\na\t{img}\t1:0\n")
    with pytest.raises(SystemExit, match="manifest row a"):
        cli.main(["pipeline-from-state", "--source-run", "src", "--manifest", str(man), "--run", "v", "--mode", "scan",
                  "--runs-root", str(tmp_path / "root")])
    assert not (tmp_path / "root" / "v" / "state").exists() and not (tmp_path / "root" / "v" / "config.json").exists()


# ------------------------------------------------------------------ the resolution under a stated scale
def test_the_resolution_is_stated_else_recorded_in_the_file_else_from_the_record_else_the_sheet_is_refused():
    r = ss.stated_resolution(300, 200, 250)
    assert (r["dpi"], r["dpi_source"], r["recorded_dpi"], r["recorded_dpi_source"]) == \
        (300.0, "stated by the user", 200.0, "recorded in the image file")
    assert r["resolution_difference_pct"] == 50.0 and "differs from the resolution recorded in the image file (200 " \
        "dpi) by +50.0 %, more than the 1 % limit; the stated resolution is used." in r["resolution_warning"]
    assert ss.stated_resolution(None, 299.9994, 250)["dpi"] == 300.0                  # PNG pixels per metre
    assert ss.stated_resolution(None, 200, 250)["dpi_source"] == "recorded in the image file"
    assert ss.stated_resolution(None, 200, None, pdf=True)["dpi_source"] == "set when the PDF page was rasterised"
    r = ss.stated_resolution(None, None, 250)
    assert (r["dpi"], r["dpi_source"], r["resolution_warning"]) == (250.0, "from the geometry record", None)
    r = ss.stated_resolution(300, None, None)
    assert (r["dpi_source"], r["recorded_dpi"], r["resolution_difference_pct"]) == ("stated by the user", None, None)
    assert ss.stated_resolution(300, None, 297.1)["resolution_warning"] is None        # +0.98 %
    assert ss.stated_resolution(300, None, 296.9)["resolution_warning"] is not None    # +1.04 %
    assert ss.stated_resolution(300, 303.0, None)["resolution_warning"] is None        # -0.99 %
    assert ss.stated_resolution(300, 303.1, None)["resolution_warning"] is not None    # -1.02 %
    with pytest.raises(ss.ResolutionMissing, match="--stated-resolution D or in the manifest column stated_resolution"):
        ss.stated_resolution(None, None, None, key="s1")


def test_a_stated_resolution_decides_and_warns_when_the_file_records_another(tmp_path):
    img = _sheet(tmp_path, dpi=200)                       # a scan whose file says 200 dpi; the user states 300
    g, rep = _run(tmp_path, "r", img, _state(img, "doors", 78.0), Params(guard_off=True, stated_scale=True),
                  stated=100.0, stated_dpi=300.0)
    rec = g.plans[0].refinement["scale_stated"]
    assert g.plans[0].scale.px_per_m == ss.px_per_m(100, 300) == rep["summary"]["delivered_scale"]["px_per_m"]
    assert (rec["dpi"], rec["dpi_source"], rec["recorded_dpi"]) == (300.0, "stated by the user", 200.0)
    w = rep["summary"]["delivered_scale"]["resolution_warning"]
    assert w == ("The resolution stated by the user (300 dpi) differs from the resolution recorded in the image file "
                 "(200 dpi) by +50.0 %, more than the 1 % limit; the stated resolution is used.")
    assert g.contract["scale_stated"]["resolution_warning"] == w
    assert "(118.11 px/m at 300 dpi, resolution stated by the user)" in g.plans[0].scale.note
    assert rep["summary"]["delivered_scale"]["detail"] == "1:100 at 300 dpi (resolution stated by the user)"
    same, rep2 = _run(tmp_path, "s", _sheet(tmp_path, "s.png", dpi=300), _state(img, "doors", 78.0),
                      Params(guard_off=True, stated_scale=True), stated=100.0, stated_dpi=302.0)
    assert rep2["summary"]["delivered_scale"]["resolution_warning"] is None           # +0.67 %
    assert same.plans[0].scale.px_per_m == ss.px_per_m(100, 302)


def test_a_sheet_without_any_resolution_is_refused_and_the_others_are_built(tmp_path):
    import cli
    img = _sheet(tmp_path, dpi=None)                      # neither the file nor the record holds a resolution
    st = _state(img, "doors", 78.0)
    assert st.sheet.get("dpi") is None
    with pytest.raises(ss.ResolutionMissing):
        _run(tmp_path, "x", img, st, Params(guard_off=True, stated_scale=True), stated=100.0)
    assert not (tmp_path / "x" / "state" / "s" / "guarded.json").exists()
    sf = tmp_path / "in.json"
    save_state(st, sf)
    root = tmp_path / "root"
    with pytest.raises(SystemExit, match="refused: sheet k: a stated scale needs the resolution of the raster"):
        cli.main(["pipeline-from-state", "--state-file", str(sf), "--run", "one", "--key", "k", "--mode", "scan",
                  "--guard", "off", "--stated-scale", "100", "--runs-root", str(root)])
    assert not (root / "one" / "state" / "k" / "guarded.json").exists()
    # without a stated scale the same sheet is built as before (no resolution needed)
    assert cli.main(["pipeline-from-state", "--state-file", str(sf), "--run", "plain", "--key", "k", "--mode", "scan",
                     "--guard", "off", "--runs-root", str(root)]) == 0
    assert load_state(root / "plain" / "state" / "k" / "guarded.json").plans[0].scale.px_per_m == 78.0
    # a batch: the sheet with a stated resolution is built, the sheet without one is refused
    for key in ("a", "b"):
        save_state(st, root / "src" / "state" / key / "refine2.json")
    man = tmp_path / "m.tsv"
    man.write_text(f"plan_id\timage\tstated_scale\tstated_resolution\na\t{img}\t100\t300\nb\t{img}\t100\t\n")
    p = subprocess.run([sys.executable, "-B", "cli.py", "pipeline-from-state", "--source-run", "src", "--manifest",
                        str(man), "--run", "v", "--mode", "scan", "--guard", "off", "--workers", "1",
                        "--runs-root", str(root)], cwd=HERE.parent, capture_output=True, text=True)
    assert p.returncode == 1, p.stderr[-2000:]
    assert "refused: sheet b: a stated scale needs the resolution of the raster" in p.stdout
    assert "1 of 2 plans built" in p.stdout and "1 refused for want of a resolution" in p.stdout
    a = load_state(root / "v" / "state" / "a" / "guarded.json")
    assert a.plans[0].scale.px_per_m == ss.px_per_m(100, 300)
    assert a.plans[0].refinement["scale_stated"]["dpi_source"] == "stated by the user"
    assert not (root / "v" / "state" / "b" / "guarded.json").exists()
    cfg = json.loads((root / "v" / "config.json").read_text())["pipeline_from_state"]
    assert cfg["stated_scale_column"] is True and cfg["stated_resolution_column"] is True


def test_a_resolution_cell_needs_a_scale_and_must_be_a_resolution(tmp_path):
    import cli
    img = _sheet(tmp_path)
    save_state(_state(img, "doors", 78.0), tmp_path / "root" / "src" / "state" / "a" / "refine2.json")
    for body, msg in ((f"a\t{img}\t\t300\n", "stated_resolution is used only with a stated scale"),
                      (f"a\t{img}\t100\tabc\n", "manifest row a: resolution 'abc'")):
        man = tmp_path / "m.tsv"
        man.write_text("plan_id\timage\tstated_scale\tstated_resolution\n" + body)
        with pytest.raises(SystemExit, match=msg):
            cli.main(["pipeline-from-state", "--source-run", "src", "--manifest", str(man), "--run", "v",
                      "--mode", "scan", "--runs-root", str(tmp_path / "root")])
        assert not (tmp_path / "root" / "v" / "state").exists()
    man.write_text(f"plan_id\timage\tstated_scale\na\t{img}\t\n")             # the option alone, with no scale
    with pytest.raises(SystemExit, match="used only with a stated scale"):
        cli.main(["pipeline-from-state", "--source-run", "src", "--manifest", str(man), "--run", "w", "--mode", "scan",
                  "--stated-resolution", "300", "--runs-root", str(tmp_path / "root")])


# ------------------------------------------------------------------ lengths at the true scale
@pytest.mark.skipif(not (DEV_DIR / "gt" / "state.json").exists(), reason="development sheet not on disk")
def test_a_stated_scale_equal_to_the_true_scale_gives_the_true_lengths_of_the_record(tmp_path):
    """The ground-truth record of a development sheet with its scale replaced by a wrong door reading (105.37 px/m,
    the reading model's value on this sheet): stated as 1:100, the built model has the lengths, thicknesses, opening
    widths and space outlines of the model built from the record at its own true scale, and every wall length equals
    its length in sheet pixels divided by the true scale."""
    from l5.build import build_ifc, read_back
    gt = load_state(DEV_DIR / "gt" / "state.json")
    assert abs(gt.plans[0].scale.px_per_m - K_TRUE) < 1e-9 and gt.sheet["dpi"] == 300
    wrong = load_state(DEV_DIR / "gt" / "state.json")
    wrong.plans[0].scale.px_per_m, wrong.plans[0].scale.basis = 105.372802734375, "doors"
    img = DEV_DIR / "sheet.png"
    g, _ = _run(tmp_path, "stated", img, wrong, Params(guard_off=True, stated_scale=True), stated=100.0,
                stages=("guard", "build"))
    assert g.contract["scale_stated"]["dpi_source"] == "from the geometry record"
    A = read_back(tmp_path / "stated" / "ifc" / "s" / "model.ifc")
    B = read_back(build_ifc(gt, tmp_path / "true.ifc").ifc_path)
    assert abs(A["storeys"][0]["px_per_m"] / K_TRUE - 1) < 1e-8
    assert len(A["walls"]) == len(B["walls"]) > 0 and len(A["spaces"]) == len(B["spaces"]) > 0
    for wa, wb in zip(sorted(A["walls"], key=lambda w: w["globalid"]), sorted(B["walls"], key=lambda w: w["globalid"])):
        assert wa["globalid"] == wb["globalid"]
        assert abs(wa["length_m"] - wb["length_m"]) < 1e-6 and abs(wa["thickness_m"] - wb["thickness_m"]) < 1e-6
        L_px = math.dist(wa["a_px"], wa["b_px"])
        assert abs(wa["length_m"] - L_px / K_TRUE) < 1e-6
    for oa, ob in zip(sorted(A["openings"], key=lambda o: o["globalid"]),
                      sorted(B["openings"], key=lambda o: o["globalid"])):
        assert abs(oa["width_m"] - ob["width_m"]) < 1e-6
    for sa, sb in zip(sorted(A["spaces"], key=lambda s: s["globalid"]), sorted(B["spaces"], key=lambda s: s["globalid"])):
        assert np.allclose(sa["polygon_m"], sb["polygon_m"], atol=1e-6)
    # without the input the same record is built at the door reading: every length is 12 % longer
    _run(tmp_path, "door", img, wrong, Params(guard_off=True), stages=("guard", "build"))
    C = {w["globalid"]: w for w in read_back(tmp_path / "door" / "ifc" / "s" / "model.ifc")["walls"]}
    ratio = [C[w["globalid"]]["length_m"] / w["length_m"] for w in B["walls"] if w["globalid"] in C]
    assert len(ratio) > 0.8 * len(B["walls"]) and abs(np.median(ratio) - K_TRUE / 105.372802734375) < 1e-3
