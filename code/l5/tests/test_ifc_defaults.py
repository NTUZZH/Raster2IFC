"""The builder marks the values the drawing cannot show (storey elevations and every height) as defaults in its
property set: the default values and a plain-text note on the project, ElevationIsDefault on each storey,
HeightIsDefault on each wall-type element, column, space, door and window, SillIsDefault on each window.

Frames: synthetic coordinates in sheet pixels (x right, y down), 100 px per metre.
"""
from pathlib import Path

import ifcopenshell
import ifcopenshell.util.element as ue
import pytest

from l5.build import build_ifc, load_params
from l5.build.ifc_writer import DEFAULT_FIELDS, SOURCE_PSET
from l5.paths import RUNS_DIR
from l5.state import (CANVAS_VERSION, Column, Crop, Opening, Plan, Room, Scale, State, Wall, load_state,
                      validate_state)

FLAGGED = {"IfcWall": {"HeightIsDefault"}, "IfcCurtainWall": {"HeightIsDefault"}, "IfcRailing": {"HeightIsDefault"},
           "IfcColumn": {"HeightIsDefault"}, "IfcSpace": {"HeightIsDefault"}, "IfcDoor": {"HeightIsDefault"},
           "IfcWindow": {"HeightIsDefault", "SillIsDefault"}, "IfcBuildingStorey": {"ElevationIsDefault"}}


def _plan(pid: str) -> Plan:
    box = (0, 0, 1000, 1000)
    W = [Wall("w0", [100, 100], [500, 100], 20.0), Wall("w1", [500, 100], [500, 400], 20.0),
         Wall("w2", [500, 400], [100, 400], 20.0), Wall("w3", [100, 400], [100, 100], 20.0, kind="curtain"),
         Wall("w4", [600, 100], [900, 100], 5.0, kind="railing")]
    return Plan(plan_id=pid, building_box_px=list(box), storey_name=None, scale=Scale(100.0, "scalebar", "high"),
                crop=Crop(0, 0, 1000, 1000, 1.0, [1000, 1000]), walls=W,
                doors=[Opening("d0", [200, 400], [290, 400])], windows=[Opening("n0", [500, 180], [500, 300])],
                rooms=[Room("r0", "KITCHEN", False, [[110, 110], [490, 110], [490, 390], [110, 390]])],
                columns=[Column("c0", [[700, 300], [730, 300], [730, 330], [700, 330]])])


def _check(path: Path, P: dict) -> dict:
    f = ifcopenshell.open(str(path))
    proj = ue.get_psets(f.by_type("IfcProject")[0])[SOURCE_PSET]
    for name, key in DEFAULT_FIELDS:
        assert proj[name] == pytest.approx(P[key])
    assert {"DefaultWallHeight_m", "DefaultDoorHeight_m", "DefaultWindowSill_m", "DefaultWindowHeight_m",
            "DefaultLowWallHeight_m", "DefaultStoreyStep_m"} <= set(proj)
    assert "not read from the drawing" in proj["DefaultValues"]
    seen = {}
    for cls, flags in FLAGGED.items():
        for e in f.by_type(cls):
            if cls == "IfcWall" and e.is_a() != "IfcWall":
                continue                                 # by_type includes subtypes
            ps = ue.get_psets(e)[SOURCE_PSET]
            for fl in flags:
                assert ps[fl] is True, (cls, e.GlobalId, fl)
            seen[cls] = seen.get(cls, 0) + 1
    for e in f.by_type("IfcDoor"):
        assert "SillIsDefault" not in ue.get_psets(e)[SOURCE_PSET]
    return seen


def test_defaults_marked_on_every_element(tmp_path):
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [1000, 1000], "dpi": 300, "sha1": "synthetic"},
               plans=[_plan("p0"), _plan("p1")],
               contract={"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": CANVAS_VERSION,
                         "source": "model"})
    validate_state(st)
    P = load_params()
    seen = _check(Path(build_ifc(st, tmp_path / "model.ifc").ifc_path), P)
    assert set(seen) == set(FLAGGED)
    assert seen["IfcBuildingStorey"] == 2
    # existing provenance fields stay
    f = ifcopenshell.open(str(tmp_path / "model.ifc"))
    w = [e for e in f.by_type("IfcWall") if e.is_a() == "IfcWall"][0]
    ps = ue.get_psets(w)[SOURCE_PSET]
    assert {"ElementId", "PlanId", "ThicknessSource", "SheetGeometry", "Kind", "Part"} <= set(ps)
    proj = ue.get_psets(f.by_type("IfcProject")[0])[SOURCE_PSET]
    assert {"ScaleBasis", "PxPerM", "ParamsSha1", "SheetToModel"} <= set(proj)


def _stored_state():
    for run in ("r1_full", "r2_full"):
        for p in sorted((RUNS_DIR / run / "state").glob("*/guarded.json"))[:1]:
            return p
    return None


@pytest.mark.skipif(_stored_state() is None, reason="no stored run state on this machine")
def test_defaults_marked_on_a_stored_state(tmp_path):
    sp = _stored_state()
    P = load_params()
    seen = _check(Path(build_ifc(load_state(sp), tmp_path / "model.ifc").ifc_path), P)
    assert seen.get("IfcWall", 0) > 0 and seen.get("IfcBuildingStorey", 0) >= 1


def test_build_stays_deterministic_with_defaults(tmp_path):
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [1000, 1000], "dpi": 300, "sha1": "synthetic"},
               plans=[_plan("p0")], contract={"model": "none", "prompt_hashes": {}, "reasoning": {},
                                              "canvas_version": CANVAS_VERSION, "source": "model"})
    a = Path(build_ifc(st, tmp_path / "a" / "model.ifc").ifc_path)
    b = Path(build_ifc(st, tmp_path / "b" / "model.ifc").ifc_path)
    assert a.read_bytes() == b.read_bytes()
