"""Room ignore regions (l5/eval/ignore.py) and their use by the canvas, instance, verification and
IFC-level scorers; the rule reproduces the interior areas of data/rendered_quality.json."""
import json

import numpy as np
import pytest
from PIL import Image

from l5.eval import ignore as IG
from l5.eval.fourclass import FourClass, read_label
from l5.eval.instances import Instances
from l5.eval.verification import GroundTruth, score_verification
from l5.paths import DATA_DIR
from shapely.geometry import box


def _label():
    """A 600 x 400 px building drawn with 10 px walls; its left half is a ground-truth room, the right half
    is drawn but carries no space."""
    lab = np.zeros((1024, 1024), np.uint8)
    lab[100:110, 100:710] = 1
    lab[490:500, 100:710] = 1
    lab[100:500, 100:110] = 1
    lab[100:500, 700:710] = 1
    lab[100:500, 400:410] = 1
    lab[110:490, 110:400] = 4
    return lab


def test_mask_is_the_unlabelled_interior():
    """Interior = closing of the ink (seal by 25 px, flood the outside, grow it back by 25 px) minus the ink: it
    reaches the walls, so the mask is exactly the unlabelled half, 380 x 290 px, up to the wall faces."""
    lab = _label()
    m = IG.ignore_mask(lab)
    assert not m[300, 250] and m[300, 555] and not m[50, 50] and not m[300, 405]
    assert m[110, 410] and m[489, 699] and not m[109, 410] and not m[300, 700]
    assert int(m.sum()) == 380 * 290
    it = IG.interior(lab)
    assert it[300, 250] and it[300, 555] and not it[600, 600] and not it[105, 300]
    assert int(it.sum()) == 2 * 380 * 290
    assert m.sum() == (it & (lab != 4)).sum()


def test_storey_key_and_quality_file():
    g = DATA_DIR / "rendered" / "schependomlaan" / "storey_2" / "tier0" / "100" / "clean" / "gt"
    assert IG.storey_key(g) == "schependomlaan/storey_2" and IG.storey_key("/x/colorful/11395") is None
    inc = IG.incomplete_storeys()
    if not inc:
        pytest.skip("no quality file")
    assert "schependomlaan/storey_2" in inc and "gni_project_4/storey_2" in inc and len(inc) == 9
    q = json.loads(IG.QUALITY_FILE.read_text())["storeys"]
    for k in ("schependomlaan/storey_1", "gni_project_4/storey_2"):
        lab = read_label(DATA_DIR / "rendered" / k / "tier0" / "100" / "clean" / "gt" / "label.png")
        if lab is None:
            pytest.skip("rendered sheets absent")
        it = IG.interior(lab)
        assert int(it.sum()) == q[k]["interior_px"]
        assert round(float((it & (lab == 4)).sum() / it.sum()), 3) == q[k]["coverage"]
    full = DATA_DIR / "rendered" / "auckland_digitalhub" / "storey_1" / "tier0" / "100" / "clean" / "gt"
    assert IG.room_ignore_for(full) is None


def test_canvas_and_instances_leave_the_region_out():
    lab = _label()
    m = IG.ignore_mask(lab)
    pred = lab.copy()
    pred[110:490, 410:700] = 4                          # the model fills the unlabelled half as a room
    a, b = FourClass(), FourClass()
    r0, r1 = a.add("p", lab, pred), b.add("p", lab, pred, room_ignore=m)
    assert r0["room_iou"] == 0.5 and r1["room_iou"] == 1.0
    assert r1["room_union"] == r0["room_union"] - int(((pred == 4) & m).sum()) and r1["room_inter"] == r0["room_inter"]
    assert all(r0[f"{c}_inter"] == r1[f"{c}_inter"] for c in ("boundary", "door", "window"))
    gt_rooms = {"rooms": [{"polygon": [[110, 110], [400, 110], [400, 490], [110, 490]]}]}
    pr_rooms = {"rooms": [{"polygon": [[110, 110], [400, 110], [400, 490], [110, 490]]},
                          {"polygon": [[410, 110], [700, 110], [700, 490], [410, 490]]}]}
    x, y = Instances(), Instances()
    rx, ry = x.add("p", gt_rooms, pr_rooms), y.add("p", gt_rooms, pr_rooms, room_ignore=m)
    assert (rx["rooms_pred"], rx["rooms_tp"], rx["rooms_ignored"]) == (2, 1, 0)
    assert (ry["rooms_pred"], ry["rooms_tp"], ry["rooms_ignored"]) == (1, 1, 1)
    assert y.result()["room"]["precision"] == 1.0


def test_verification_tags_rooms_in_the_region():
    lab = _label()
    gt = GroundTruth(label=lab, rooms_in=[box(110, 110, 400, 490)], source="state", room_ignore=IG.ignore_mask(lab))
    els = [{"id": f"r{i}", "class": "room", "verdict": v, "score": s,
            "evidence": {"geom": {"polygon": pg}, "hard_fail": False}}
           for i, (pg, v, s) in enumerate((([[110, 110], [400, 110], [400, 490], [110, 490]], "supported", 0.9),
                                           ([[410, 110], [700, 110], [700, 490], [410, 490]], "suspect_position", 0.3)))]
    rep = {"version": "report-v1", "sheet_path": "x", "plan_id": "p0", "geometry_sha1": "0", "thresholds_sha1": "0",
           "mode": "drafting", "elements": els, "missed": [], "review_list": ["r1"],
           "summary": {"sheet_size_px": [1024, 1024], "building_box_px": [0, 0, 1024, 1024],
                       "thresholds": {"wall": 0.7, "door": 0.5, "window": 0.5, "room": 0.6, "column": 0.5},
                       "sweep": {"wall": [0.6, 0.8], "door": [0.3, 0.7], "window": [0.3, 0.7], "room": [0.5, 0.7],
                                 "column": [0.3, 0.7]}}}
    res = score_verification([rep], [gt])
    rows = {r["id"]: r for r in res["rows"]}
    assert rows["r1"]["group"] == "drawn_unlabelled" and rows["r1"]["wrong"] is None
    assert res["classes"]["room"]["frozen"]["n"] == 1 and res["classes"]["room"]["frozen"]["flagged"] == 0
    assert res["rooms_groups"]["drawn_unlabelled"] == {"n": 1, "flagged": 1, "sheets": 1}
    assert res["review"]["wrong_total"] == 0 and res["per_plan"][0]["rooms_ignored"] == 1
