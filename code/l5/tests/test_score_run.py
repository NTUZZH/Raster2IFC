"""scripts/score_run.py and scripts/compare_runs.py: name normalisation, key resolution, missing plans, cost
from the ledger, the bootstrap rules, and the no-model ceiling reproduced on three development sheets."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import compare_runs as C  # noqa: E402
import score_run as S  # noqa: E402
from l5.paths import DATA_DIR, RENDERED_DIR, RUNS_DIR  # noqa: E402

CLEAN = RENDERED_DIR / "bs_duplex" / "storey_1" / "tier1"          # tier 1 prints the room names


def test_normalise_label_reproduces_the_printed_label_file():
    p = DATA_DIR / "cubicasa_printed_labels.json"
    if not p.exists():
        pytest.skip("no printed-label file")
    n = 0
    for rooms in json.loads(p.read_text())["plans"].values():
        for e in rooms:
            if e["label"] is not None:
                assert S.normalise_label(e["label"]) == e["normalised"], e
                n += 1
    assert n > 4000
    assert S.normalise_label("KPH/WC") == "KPH+WC" and S.normalise_label("Tekn.") == "TEKN"
    assert S.normalise_label("MH1") == "MH" and S.normalise_label("Keittiö") == "KEITTIO"
    assert S.normalise_label(" undefined ") is None and S.normalise_label("") is None


def test_bootstrap_rules():
    I = np.array([[9, 1, 1, 9], [8, 1, 1, 8], [10, 2, 2, 10]], float)
    U = np.array([[10, 2, 2, 10]] * 3, float)
    assert S.bootstrap_miou(I, U) == S.bootstrap_miou(I, U)           # fixed seed
    assert S.bootstrap_miou(I[:1], U[:1]) != S.bootstrap_miou(I[:1], U[:1])   # NaN pair below two plans
    a = {f"p{i}": {"m": 0.5} for i in range(12)}
    b = {f"p{i}": {"m": 0.5 + 0.01 * (i % 3)} for i in range(12)}
    r = C.paired(a, b, "m")
    assert r["n"] == 12 and r["mean_diff"] == pytest.approx(0.01) and r["verdict"] == "higher"
    r = C.paired(dict(list(a.items())[:9]), b, "m")
    assert r["n"] == 9 and r["ci95"] is None and r["verdict"] is None
    assert C.paired(a, {k: {"m": 0.5} for k in a}, "m")["verdict"] == "not distinguishable"


def _fake_run(tmp: Path) -> tuple[Path, Path]:
    """A run in which the first of two manifest plans was written under another key (found through the sheet
    path in its state file) from its ground truth, and the second has nothing."""
    from l5.raster import write_pred
    from l5.state import load_state
    run = tmp / "runs" / "r1"
    rows = []
    for i, sc in enumerate((100, 200)):
        d = CLEAN / str(sc) / "clean"
        rows.append(f"plan{i}\t{d / 'sheet.png'}\ttier1\t{sc}\t{d / 'gt'}")
    man = tmp / "m.tsv"
    man.write_text("plan_id\timage\ttier\tscale\tgt_dir\n" + "\n".join(rows) + "\n")
    st = load_state(CLEAN / "100" / "clean" / "gt" / "state.json", validate=False)
    (run / "state" / "other_key").mkdir(parents=True)
    shutil.copy(CLEAN / "100" / "clean" / "gt" / "state.json", run / "state" / "other_key" / "guarded.json")
    from PIL import Image
    write_pred(st.plans, np.asarray(Image.open(CLEAN / "100" / "clean" / "sheet.png").convert("L")),
               run / "pred" / "other_key" / "guarded")
    (run / "cost_ledger.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"plan": "other_key", "stage": "detect", "cost_usd": 0.01, "seconds": 2.0},
        {"plan": "other_key", "stage": "refine1_fix", "cost_usd": 0.02, "seconds": 3.0},
        {"plan": "plan1", "stage": "detect", "cost_usd": 0.05, "seconds": 3.0})) + "\n")
    (run / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"plan": "other_key", "stage": "detect", "api_s": 2.0, "local_s": None, "reused": False},
        {"plan": "other_key", "stage": "guard", "api_s": 0.0, "local_s": 4.0, "reused": False},
        {"plan": "other_key", "stage": "guard", "api_s": 0.0, "local_s": 9.0, "reused": True})) + "\n")
    return run, man


def test_score_run_on_a_fake_run(tmp_path):
    run, man = _fake_run(tmp_path)
    out = tmp_path / "res"
    R = S.score_run("r1", man, ["trace", "guarded"], tmp_path / "runs", out)
    g = R["pooled"]["guarded"]
    assert g["n"] == 1 and g["missing"] == ["plan1"] and g["miou"] == pytest.approx(1.0)
    assert g["name_accuracy"] == 1.0 and g["names_compared"] == 10 and R["label_source"] == "gt/rooms.json names"
    assert R["pooled"]["trace"]["n"] == 0
    assert R["per_plan"]["plan0"]["key"] == "other_key"
    miss = (out / "missing.txt").read_text().splitlines()
    assert miss[0] == "plan0\tstate trace, ifc, verification report"
    assert miss[1] == "plan1\tstate trace, state guarded, ifc, verification report"
    # plan0 is incomplete (no trace, no IFC), so no per-plan cost; the ledger total counts every call
    assert R["cost"]["ledger_total_usd"] == pytest.approx(0.08) and R["cost"]["sheets"] == 0
    c, cp = S.cost_time(S.read_manifest(man), {"plan0": "other_key", "plan1": None}, run)
    assert cp["plan0"]["usd_detect"] == pytest.approx(0.01) and cp["plan0"]["usd_refine"] == pytest.approx(0.02)
    assert cp["plan0"]["minutes"] == pytest.approx(6.0 / 60) and "plan1" not in cp
    for f in ("summary.json", "summary.md", "per_plan.csv"):
        assert (out / f).exists()
    md, res = C.compare([str(out), str(out)], tmp_path)
    assert "No plans in common" not in md and res["paired"]["r1"]["guarded.miou"]["mean_diff"] == 0.0


def test_ceiling_reproduced_on_three_sheets(tmp_path):
    """The ground-truth ceiling run with the fixed guard: IoU 1 and every sheet fully correct at the IFC level."""
    run = RUNS_DIR / "_dev_verify" / "ceiling_guardfix"
    if not (run / "ifc").exists():
        pytest.skip("no ceiling run on this machine")
    rows = [l for l in (DATA_DIR / "manifest_p1_rendered.tsv").read_text().splitlines()]
    man = tmp_path / "m.tsv"
    man.write_text("\n".join([rows[0], rows[1], rows[13], rows[17]]) + "\n")
    R = S.score_run("ceiling_guardfix", man, ["guarded"], run.parent, tmp_path / "out")
    g = R["pooled"]["guarded"]
    assert g["n"] == 3 and all(v == pytest.approx(1.0) for v in g["iou"].values())
    assert R["ifc"]["n"] == 3 and R["ifc"]["fully_correct"] == 3 and R["ifc"]["placement_share"] == 1.0
    assert R["missing"] == {} and R["verification"]["review"]["review_list_total"] == 0
    import csv
    with open(tmp_path / "out" / "per_plan.csv", newline="") as fh:
        P = list(csv.DictReader(fh))
    assert all(r["ifc.walls_placed_n"] == r["ifc.walls_gt_n"] == r["ifc.walls_matched_n"] for r in P)
    assert all(float(r["ifc.thickness_abserr_length_sum"]) == 0.0 for r in P)
    assert all(r["ifc.space_tp"] == r["ifc.space_n_gt"] for r in P)
    with open(tmp_path / "out" / "per_wall.csv", newline="") as fh:
        W = list(csv.DictReader(fh))
    assert tuple(W[0]) == S.PER_WALL_FIELDS and {w["plan_id"] for w in W} == {r["plan_id"] for r in P}
    assert sum(w["group"] == "main" for w in W) == sum(int(r["ifc.walls_matched_n"]) for r in P)


def test_parse_failures_from_ledger_and_reply_files(tmp_path):
    """An attempt-2 ledger record counts one failed attempt 1; a reply file with no parsed object adds the
    failed last attempt; a plan without a key is absent."""
    run = tmp_path / "run"
    (run / "raw" / "k0").mkdir(parents=True)
    (run / "cost_ledger.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"plan": "k0", "stage": "detect", "attempt": 1}, {"plan": "k0", "stage": "trace", "attempt": 1},
        {"plan": "k0", "stage": "trace", "attempt": 2}, {"plan": "k0", "stage": "refine1_fix", "attempt": 1},
        {"plan": "k0", "stage": "refine1_fix", "attempt": 2}, {"plan": "k1", "stage": "detect", "attempt": 1})) + "\n")
    (run / "raw" / "k0" / "trace.json").write_text(json.dumps({"parsed": {"walls": []}, "calls": [{}, {}]}))
    (run / "raw" / "k0" / "refine1_fix.json").write_text(json.dumps({"parsed": None, "calls": [{}, {}]}))
    assert S.parse_failures({"p0": "k0", "p1": "k1", "p2": None}, run) == {"p0": 3, "p1": 0}


def test_noisy_ceiling_is_exact(tmp_path):
    """The ground-truth state of a print-scan and a photocopy sheet (walls skewed by the scan rotation) built
    with the guard off scores placement 1 with every axis offset under one sheet pixel: the IFC-level scorer
    and the noisy ground truth agree, rotation included."""
    from l5.eval.ifc_level import score_ifc
    from l5.pipeline import Params, SheetJob, run_sheet
    from l5.state import load_state
    from l5.paths import RENDERED_DIR
    for rel in ("bs_duplex/storey_1/tier0/200/printscan", "bs_duplex/storey_1/tier1/300/photocopy"):
        d = RENDERED_DIR / rel
        if not (d / "gt" / "state.json").exists():
            pytest.skip("rendered development sheets absent")
        sheet = next(p for p in (d / "sheet.png", d / "sheet.jpg") if p.exists())
        rot = json.loads((d / "noise.json").read_text())["drawn"]["rotation_deg"]
        assert abs(rot) > 0.05
        key = rel.replace("/", "_")
        tier, scale = rel.split("/")[2], int(rel.split("/")[3])
        run_sheet(sheet, tmp_path, key, None, {"guard", "build"}, Params(guard_off=True, render_threads=1), "drafting",
                  SheetJob(key, str(sheet), tier, scale), d / "gt" / "state.json", {"guard", "build"})
        gst = load_state(d / "gt" / "state.json", validate=False)
        s = score_ifc(tmp_path / "ifc" / key / "model.ifc", d / "gt" / "map.json", gt_state=gst)
        w = s["walls"]
        assert w["placement_share"] == 1.0 and w["recall"] == 1.0 and w["thickness_share_within_tol"] == 1.0
        assert w["axis_offset_px"]["max"] < 1.0, w["axis_offset_px"]


def test_axis_offset_is_the_mean_distance_along_the_overlap():
    """A built wall skewed by 0.5 degrees over 400 px, its midpoint 3 px off the ground-truth axis:
    the axis offset is the midpoint distance (3 px), the end-point figure 3 + 200 sin 0.5 deg; with the
    midpoint on the axis, |d| changes sign and the mean is the exact integral (200 sin 0.5 deg / 2)."""
    import math
    from l5.eval.ifc_level import match_walls, mean_axis_offset
    th, h = math.radians(0.5), 200.0
    g = {"id": "g", "a": [100.0, 500.0], "b": [500.0, 500.0], "t": 20.0}
    for shift, want in ((3.0, 3.0), (0.0, h * math.sin(th) / 2)):
        c = (300.0, 500.0 + shift)
        b = {"id": "b", "a": [c[0] - h * math.cos(th), c[1] - h * math.sin(th)],
             "b": [c[0] + h * math.cos(th), c[1] + h * math.sin(th)], "t": 20.0}
        m = match_walls([g], [b], 10.0)["gt"]["g"]
        assert mean_axis_offset(g, b, m["interval"]) == pytest.approx(want, abs=1e-3)
        end = max(abs((shift + s * h * math.sin(th)) * math.cos(th)) for s in (-1, 1))
        assert m["offset_px"] == pytest.approx(end, abs=0.02)
    assert m["offset_px"] == pytest.approx(h * math.sin(th) * math.cos(th), abs=0.02)


def test_plan_without_ground_truth_space_is_left_out_of_the_room_class(tmp_path):
    """A plan whose label lists no space (rooms.json without a polygon) is left out of the pooled room IoU,
    room F1 and name accuracy; its boundary pixels still count and its per-plan mean IoU averages the other three
    classes. The rule reads the label only."""
    from PIL import Image
    from l5.eval.fourclass import rooms_unscorable
    run = tmp_path / "runs" / "r"
    rows = []
    sq = [[100, 100], [400, 100], [400, 400], [100, 400]]
    for pid, has_room in (("withroom", True), ("noroom", False)):
        g = tmp_path / "gt" / pid
        g.mkdir(parents=True)
        lab = np.zeros((1024, 1024), np.uint8)
        lab[90:100, 90:410] = 1                                     # a wall band (boundary)
        if has_room:
            lab[100:400, 100:400] = 4
        Image.fromarray(lab).save(g / "label.png")
        (g / "rooms.json").write_text(json.dumps({"rooms": [{"id": "r0", "polygon": sq, "name": "A"}] if has_room
                                                  else []}))
        pd = run / "pred" / pid / "guarded"
        pd.mkdir(parents=True)
        pl = np.zeros((1024, 1024), np.uint8)
        pl[90:100, 90:410] = 1
        pl[100:400, 100:400] = 4                                    # the prediction draws a room on both plans
        Image.fromarray(pl).save(pd / "pred_label.png")
        (pd / "pred_rooms.json").write_text(json.dumps({"rooms": [{"id": "p0", "polygon": sq, "name": "A"}]}))
        (run / "state" / pid).mkdir(parents=True)
        rows.append({"plan_id": pid, "image": "", "gt_dir": str(g)})
    assert rooms_unscorable(tmp_path / "gt" / "noroom" / "rooms.json")
    assert not rooms_unscorable(tmp_path / "gt" / "withroom" / "rooms.json")
    p, per = S.score_state(rows, {r["plan_id"]: r["plan_id"] for r in rows}, run, "guarded", None, tmp_path / "c")
    assert p["n"] == 2 and p["rooms_unscorable"] == 1
    assert p["iou"]["room"] == pytest.approx(1.0) and p["iou"]["boundary"] == pytest.approx(1.0)
    assert p["miou"] == pytest.approx(1.0)                        # the unscorable plan adds no room union
    assert p["room"]["gt"] == 1 and p["room"]["pred"] == 1 and p["room"]["f1"] == pytest.approx(1.0)
    assert p["names_compared"] == 1
    assert per["noroom"]["rooms_unscorable"] == 1 and per["noroom"]["room_union"] == 0
    assert per["noroom"]["miou"] == pytest.approx(1.0)            # boundary only (door, window absent)
    assert np.isnan(per["noroom"]["room_f1"]) and np.isnan(per["noroom"]["name_acc"])
    assert per["withroom"]["rooms_unscorable"] == 0


def test_as_delivered_columns_follow_the_scale_in_the_ifc(tmp_path):
    """The ground-truth state of a clean sheet built with its scale 15 % too large keeps every wall on the
    sheet (true-scale offsets under one pixel, placement and thickness 1), while the as-delivered columns convert with
    the scale the IFC carries: each main wall's delivered thickness error is t (1 - 1/1.15) in true metres, the thick
    walls fall outside the 25 mm tolerance, and the earlier columns and keys come first and are unchanged."""
    import csv
    from l5.pipeline import Params, SheetJob, run_sheet
    d = CLEAN / "100" / "clean"
    if not (d / "gt" / "state.json").exists():
        pytest.skip("rendered development sheets absent")
    st = json.loads((d / "gt" / "state.json").read_text())
    k_gt = st["plans"][0]["scale"]["px_per_m"]
    st["plans"][0]["scale"]["px_per_m"] = k_gt * 1.15
    src = tmp_path / "state_wrong_scale.json"
    src.write_text(json.dumps(st))
    runs = tmp_path / "runs"
    run_sheet(d / "sheet.png", runs / "r", "p0", None, {"guard", "build"}, Params(guard_off=True, render_threads=1),
              "drafting", SheetJob("p0", str(d / "sheet.png"), "tier1", 100), src, {"guard", "build"})
    man = tmp_path / "m.tsv"
    man.write_text(f"plan_id\timage\ttier\tscale\tgt_dir\np0\t{d / 'sheet.png'}\ttier1\t100\t{d / 'gt'}\n")
    out = tmp_path / "out"
    R = S.score_run("r", man, ["guarded"], runs, out)
    q = R["ifc"]
    assert q["n"] == 1 and q["placement_share"] == 1.0 and q["thickness_within_tol"] == 1.0
    assert abs(q["scale_error_abs_pct_median"] - 15.0) < 0.01
    k = list(q)                         # the as-delivered keys follow the earlier keys; completeness keys come after
    i = k.index("axis_offset_mm_delivered")
    assert k[i:i + 3] == ["axis_offset_mm_delivered", "placement_delivered", "thickness_within_tol_delivered"]
    assert k[i + 3] == "walls_gt_n" and k[-1] == "tolerance_sweep"
    assert q["placement_delivered"] == 1.0 and q["axis_offset_mm_delivered"]["p90"] < 25.0
    with open(out / "per_wall.csv", newline="") as fh:
        W = [w for w in csv.DictReader(fh) if w["group"] == "main"]
    assert tuple(W[0])[-2:] == ("offset_mm_delivered", "thickness_err_mm_delivered")
    t_gt_mm = {w["id"]: w["thickness_px"] * 1000.0 / k_gt for w in st["plans"][0]["walls"]}
    ok = 0
    for w in W:
        want = t_gt_mm[w["gt_wall_id"]] * (1 - 1 / 1.15)
        assert float(w["thickness_err_mm_delivered"]) == pytest.approx(want, abs=0.5)
        assert float(w["offset_mm_delivered"]) == pytest.approx(float(w["offset_mm"]) / 1.15, abs=0.01)
        ok += want <= 25.0
    assert 0 < ok < len(W)                           # thin walls stay within tolerance, thick walls do not
    assert q["thickness_within_tol_delivered"] == pytest.approx(ok / len(W))
    with open(out / "per_plan.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    h = rows[0]                         # the as-delivered columns come right before the completeness columns
    i = h.index("ifc.walls_placed_delivered_n")
    assert h[i:i + 3] == ["ifc.walls_placed_delivered_n", "ifc.walls_thickness_ok_delivered_n", "ifc.walls_unmatched_gt_n"]
    P = dict(zip(rows[0], rows[1]))
    assert int(P["ifc.walls_placed_delivered_n"]) == int(P["ifc.walls_gt_n"]) == len(W)
    assert int(P["ifc.walls_thickness_ok_delivered_n"]) == ok


def test_labelled_wall_group_at_the_three_thresholds():
    """verification.walls_labelled: the wall rates over the walls not tagged drawn but unlabelled at the frozen
    threshold and the two sweep values; its frozen entry equals walls_groups.without_unlabelled."""
    def row(group, wrong, score):
        return {"class": "wall", "group": group, "wrong": wrong, "flag": score < 0.7,
                "flag@0.6": score < 0.6, "flag@0.8": score < 0.8}
    rows = [row("ok", False, 0.9), row("ok", True, 0.65), row("ok", False, 0.75), row("ok", True, 0.5),
            row("drawn_unlabelled", True, 0.55), row("drawn_unlabelled", True, 0.95)]
    from l5.eval.verification import rates
    res = {"rows": rows, "classes": {"wall": {"thresholds": [0.7, 0.6, 0.8]}},
           "walls_groups": {"without_unlabelled": rates(rows[:4])}}
    g = S.walls_labelled(res)
    assert g["thresholds"] == [0.7, 0.6, 0.8]
    assert (g["frozen"]["n"], g["frozen"]["wrong"], g["frozen"]["flagged"], g["frozen"]["tp"]) == (4, 2, 2, 2)
    assert (g["lo"]["flagged"], g["lo"]["tp"], g["lo"]["recall"]) == (1, 1, 0.5)
    assert (g["hi"]["flagged"], g["hi"]["tp"], g["hi"]["fp"], g["hi"]["false_flag_rate"]) == (3, 2, 1, 0.5)


def test_minutes_use_the_stored_reply_seconds(tmp_path):
    """A sheet resumed from stored replies (model-stage timing records marked reused, model_local api_s 0) gets the
    seconds of its stored calls; the model_local record never adds its api_s on top of the model stages; a stage
    whose reply did not parse does not count."""
    run = tmp_path / "run"
    for key, secs in (("fresh", (8.0, 40.0)), ("resumed", (6.0, 50.0))):
        (run / "raw" / key).mkdir(parents=True)
        for st, sec in zip(("detect", "trace"), secs):
            (run / "raw" / key / f"{st}.json").write_text(json.dumps({"parsed": {}, "calls": [{"seconds": sec}]}))
    (run / "raw" / "resumed" / "refine1_fix.json").write_text(json.dumps({"parsed": None, "calls": [{"seconds": 30.0}]}))
    T = [{"plan": "fresh", "stage": "detect", "api_s": 8.0, "reused": False},
         {"plan": "fresh", "stage": "trace", "api_s": 40.0, "reused": False},
         {"plan": "fresh", "stage": "model_local", "api_s": 48.0, "local_s": 1.0, "reused": False},
         {"plan": "fresh", "stage": "guard", "api_s": 0.0, "local_s": 2.0, "reused": False},
         {"plan": "resumed", "stage": "detect", "api_s": 0.0, "reused": True},
         {"plan": "resumed", "stage": "model_local", "api_s": 0.0, "local_s": 1.0, "reused": False},
         {"plan": "resumed", "stage": "guard", "api_s": 0.0, "local_s": 3.0, "reused": False}]
    (run / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in T) + "\n")
    rows = [{"plan_id": "fresh"}, {"plan_id": "resumed"}]
    c, cp = S.cost_time(rows, {"fresh": "fresh", "resumed": "resumed"}, run)
    assert cp["fresh"]["minutes"] == pytest.approx((48.0 + 3.0) / 60)
    assert cp["resumed"]["minutes"] == pytest.approx((56.0 + 4.0) / 60)
    assert c["minutes_api_from_stored_replies"] == 2


def test_name_class_through_the_room_name_map():
    """Class accuracy: a reading maps to the official class through data/cubicasa_room_name_map.json; a
    combined reading accepts its combined and first-token classes, a sauna also Bath, no reading is Undefined."""
    if not S.NAME_MAP.exists():
        pytest.skip("no room-name map")
    assert S.name_class("MH1") == {"Bed Room"} and S.name_class("Keittiö") == {"Kitchen"}
    assert S.name_class("OH+K") == {"Undefined", "Living Room"} and S.name_class("KPH/WC") == {"Undefined", "Bath"}
    assert S.name_class("SAUNA") == {"Undefined", "Bath"}
    assert S.name_class(None) == S.name_class("") == S.name_class("undefined") == {"Undefined"}
    assert S.name_class("XYZQ") == {"Undefined"}
