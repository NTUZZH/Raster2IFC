"""The inference layer as optional stages of the pipeline (l5.pipeline Params.fit and Params.scale_estimate,
`cli.py pipeline-from-state --fit --scale-estimate`): each flag on one synthetic sheet, and the flags-off path
byte-identical to the pipeline of the stored runs on one stored state."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from l5.pipeline import Params, SheetJob, run_sheet
from l5.state import Crop, State, from_dict, load_state, save_state

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_fit import H, W, gray_of, guarded, hwall, plan_of  # noqa: E402
from test_scale_estimate import synth_plan  # noqa: E402

ROOT = HERE.parents[2]
KEY = "auckland_office_cv2_s0_tier0_300_photocopy"           # a small stored sheet of the 100-sheet subset
CONTRACT = {"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": "canvas-1024-v1"}


def _sheet(tmp_path: Path, gray: np.ndarray) -> Path:
    p = tmp_path / "sheet.png"
    Image.fromarray(gray).save(p, dpi=(300, 300))
    return p


def _run(tmp_path: Path, name: str, img: Path, state: State, params: Params, mode: str = "drafting") -> State:
    sf = tmp_path / f"{name}_in.json"
    save_state(state, sf)
    run_sheet(img, tmp_path / name, "s", None, {"guard"}, params, mode, SheetJob("s", str(img)), sf)
    return load_state(tmp_path / name / "state" / "s" / "guarded.json")


def _fit_state(img: Path) -> State:
    return State(sheet={"path": str(img), "size_px": [W, H]}, contract=dict(CONTRACT),
                 plans=[plan_of([guarded("w0", [40, 151.2], [360, 151.2], 12.0)])])


def test_fit_flag_moves_the_wall_onto_its_band_and_records_the_fit(tmp_path):
    dk = np.zeros((H, W))
    hwall(dk, 40, 360, 150.0, 12.0)
    img = _sheet(tmp_path, gray_of(dk))
    off = _run(tmp_path, "off", img, _fit_state(img), Params(guard_off=True))
    on = _run(tmp_path, "on", img, _fit_state(img), Params(guard_off=True, fit=True))
    assert off.plans[0].walls[0].a[1] == 151.2 and "fit" not in off.contract and off.contract["guard"]["mode"] == "off"
    assert abs(on.plans[0].walls[0].a[1] - 150.0) <= 0.25
    from l5.measure import fit
    assert on.contract["fit"] == {"mode": "drafting", "params_sha1": fit.load_params()["_sha1"],
                                  "steps": [s for s in fit.STEPS if fit.load_params()["fit"]["steps"][s]]}
    one = _run(tmp_path, "one", img, _fit_state(img), Params(guard_off=True, fit=True, fit_steps=("thickness",)))
    assert one.plans[0].walls[0].a[1] == 151.2 and one.contract["fit"]["steps"] == ["thickness"]
    scan = _run(tmp_path, "scan", img, _fit_state(img), Params(guard_off=True, fit=True), mode="scan")
    assert scan.plans[0].walls == off.plans[0].walls          # scan sheets: the fit is not applied
    assert scan.contract["fit"]["steps"] == [] and "drafting sheets only" in scan.contract["fit"]["note"]


def _scale_state(img: Path, basis: str, k_read) -> State:
    d = synth_plan(60.0, basis=basis, k_read=k_read)
    d["crop"] = {"x0": 0, "y0": 0, "x1": 1000, "y1": 700, "scale": 1.0, "sent_size": [1000, 700]}
    return from_dict({"sheet": {"path": str(img), "size_px": [1000, 700]}, "contract": dict(CONTRACT), "plans": [d],
                      "version": "geometry-v1"})


def test_scale_flag_replaces_a_door_or_missing_scale_and_keeps_a_scale_bar(tmp_path):
    from l5.measure import scale_estimate as se
    img = _sheet(tmp_path, np.full((700, 1000), 255, np.uint8))
    off = _run(tmp_path, "off", img, _scale_state(img, "doors", 78.0), Params(guard_off=True))
    assert off.plans[0].scale.px_per_m == 78.0 and "scale_estimate" not in off.contract
    on = _run(tmp_path, "on", img, _scale_state(img, "doors", 78.0), Params(guard_off=True, scale_estimate=True))
    k = on.plans[0].scale.px_per_m
    assert abs(k / 60.0 - 1) < 0.10 and on.plans[0].scale.basis == "doors"
    rec = on.plans[0].refinement["scale_estimate"]
    assert rec["replaced"] and rec["k_delivered_before"] == 78.0 and rec["k_delivered"] == k
    assert "model read 78.00 px/m from doors" in on.plans[0].scale.note
    assert on.contract["scale_estimate"] == {"priors_sha1": se.priors_sha1(), "bases": ["doors", "none"],
                                             "replaced": ["p0"]}
    none = _run(tmp_path, "none", img, _scale_state(img, "none", None), Params(guard_off=True, scale_estimate=True))
    assert abs(none.plans[0].scale.px_per_m / 60.0 - 1) < 0.10
    bar = _run(tmp_path, "bar", img, _scale_state(img, "scalebar", 62.0), Params(guard_off=True, scale_estimate=True))
    assert bar.plans[0].scale.px_per_m == 62.0 and bar.contract["scale_estimate"]["replaced"] == []
    assert bar.plans[0].refinement["scale_estimate"] == {"basis": "scalebar", "k_delivered_before": 62.0,
                                                         "replaced": False, "reason": "basis scalebar kept"}
    both = _run(tmp_path, "both", img, _scale_state(img, "doors", 78.0),
                Params(guard_off=True, fit=True, scale_estimate=True))
    assert list(both.contract)[-2:] == ["fit", "scale_estimate"]       # the fit first, then the scale


def test_cli_records_the_flags_and_the_parameter_hashes_and_rejects_unknown_steps():
    import cli
    from l5.measure import fit
    from l5.measure import scale_estimate as se
    a = argparse.Namespace(fit=True, fit_steps="thickness,recentre", scale_estimate=True)
    c = cli._layer_config(a)
    assert c == {"fit": True, "fit_steps": ["recentre", "thickness"], "fit_params_sha1": fit.load_params()["_sha1"],
                 "scale_estimate": True, "scale_replace_bases": ["doors", "none"],
                 "scale_priors_sha1": se.priors_sha1()}
    assert cli._layer_config(argparse.Namespace()) == {"fit": False, "fit_steps": [], "fit_params_sha1": None,
                                                       "scale_estimate": False, "scale_replace_bases": [],
                                                       "scale_priors_sha1": None}
    p = cli.parser().parse_args(["pipeline-from-state", "--run", "x", "--fit", "--scale-estimate"])
    q = cli._from_state_params(p)
    assert q.fit and q.scale_estimate and q.fit_steps is None
    with pytest.raises(SystemExit):
        cli._fit_steps("recentre,wobble")


def _ifc_norm(text: str) -> list[str]:
    """IFC lines with the members of the unordered aggregates (SET attributes) sorted: the related objects of the
    relationship entities, the units of IfcUnitAssignment and the properties and quantities of a property set or an
    element quantity, which ifcopenshell writes in an arbitrary order. Ordered
    lists (points, loops, layers) are compared as written."""
    out = []
    for ln in text.splitlines():
        if ln.startswith("#") and any(t in ln for t in ("=IFCREL", "=IFCUNITASSIGNMENT(", "=IFCPROPERTYSET(",
                                                        "=IFCELEMENTQUANTITY(")):
            ln = re.sub(r"\((#\d+(?:,#\d+)+)\)", lambda m: "(" + ",".join(sorted(m.group(1).split(","))) + ")", ln)
        out.append(ln)
    return out


@pytest.mark.skipif(not (ROOT / "runs/r2_full_pxfix/state" / KEY / "guarded.json").exists()
                    or not (ROOT / "runs/r2_full/state" / KEY / "refine2.json").exists(),
                    reason="stored run r2_full_pxfix (built by the pipeline without the inference layer) not on disk")
def test_flags_off_path_is_byte_identical_to_the_stored_pipeline_output(tmp_path):
    import cli
    ref = ROOT / "runs/r2_full_pxfix"
    row = next(ln.split("\t") for ln in (ROOT / "data/manifest_r3_d2a100.tsv").read_text().splitlines()
               if ln.startswith(KEY + "\t"))
    (tmp_path / "v" / "raw" / KEY).mkdir(parents=True)
    (tmp_path / "v" / "raw" / KEY / "detect.json").symlink_to(ROOT / "runs/r2_full/raw" / KEY / "detect.json")
    assert cli.main(["pipeline-from-state", "--state-file", str(ROOT / "runs/r2_full/state" / KEY / "refine2.json"),
                     "--run", "v", "--key", KEY, "--image", row[1], "--tier", row[2], "--scale", row[3],
                     "--mode", "drafting", "--render-threads", "1", "--runs-root", str(tmp_path)]) == 0
    out = tmp_path / "v"
    assert (out / "state" / KEY / "guarded.json").read_bytes() == (ref / "state" / KEY / "guarded.json").read_bytes()

    def rd(p: Path) -> bytes:
        return gzip.decompress(p.with_name(p.name + ".gz").read_bytes()) if not p.exists() else p.read_bytes()
    assert (out / "verify" / KEY / "report.json").read_bytes() == rd(ref / "verify" / KEY / "report.json")
    bj = json.loads((out / "ifc" / KEY / "build.json").read_text())
    bref = json.loads((ref / "ifc" / KEY / "build.json").read_text())
    assert {k: v for k, v in bj.items() if k != "ifc_path"} == {k: v for k, v in bref.items() if k != "ifc_path"}
    assert _ifc_norm((out / "ifc" / KEY / "model.ifc").read_text()) == _ifc_norm(rd(ref / "ifc" / KEY / "model.ifc").decode())
    cfg = json.loads((out / "config.json").read_text())["pipeline_from_state"]
    assert cfg["fit"] is False and cfg["scale_estimate"] is False and cfg["fit_params_sha1"] is None
