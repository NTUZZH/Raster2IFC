"""Cluster bootstrap (l5.eval.clustered, score_run.bootstrap_miou, compare_runs.paired) and the IFC-level wall
completeness counts (wall recall, wall precision, unmatched and extra walls, tolerance sweep) on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import compare_runs as C  # noqa: E402
import score_run as S  # noqa: E402
from l5.eval.clustered import boot_mean, boot_sums, cluster_keys, n_clusters, resolve_level, sheet_parts  # noqa: E402


def _sheet_ids(n_build: int, per_build: int) -> list[str]:
    """Rendered-sheet ids: per_build sheets (storeys x tier x scale x noise variants) of each building."""
    variants = [(s, t, sc, nz) for s in (0, 1) for t in ("tier0", "tier1") for sc in (100, 300)
                for nz in ("clean", "printscan", "photocopy")]
    return [f"bldg_{b}_s{s}_{t}_{sc}_{nz}" for b in range(n_build) for s, t, sc, nz in variants[:per_build]]


def test_cluster_keys_from_ids_and_paths():
    ids = ["auckland_fzk_haus_s0_tier0_100_clean", "auckland_fzk_haus_s1_tier1_300_photocopy", "colorful_11395"]
    assert cluster_keys(ids, "building") == ["auckland_fzk_haus", "auckland_fzk_haus", "colorful_11395"]
    assert cluster_keys(ids, "storey") == ["auckland_fzk_haus/s0", "auckland_fzk_haus/s1", "colorful_11395"]
    assert cluster_keys(ids, "none") == ids
    assert resolve_level("auto", ids) == "building" and resolve_level("auto", ids[2:]) == "plan"
    p = "/x/data/rendered/bs_clinic/storey_2/tier1/200/printscan/gt"
    assert sheet_parts("plan7", p) == {"building": "bs_clinic", "storey": "2", "tier": "tier1", "scale": "200",
                                       "noise": "printscan"}
    assert cluster_keys(["plan7"], "auto", [p]) == ["bs_clinic"]
    with pytest.raises(ValueError):
        resolve_level("sheet", ids)


def test_singleton_clusters_reproduce_the_row_bootstrap():
    """One row per cluster: the same draw as the plan-level code, bit for bit."""
    rng = np.random.default_rng(3)
    inter = rng.random((25, 4)) * 50
    union = inter + rng.random((25, 4)) * 20
    ids = [f"p{i}" for i in range(25)]
    assert S.bootstrap_miou(inter, union) == S.bootstrap_miou(inter, union, keys=cluster_keys(ids))
    d = rng.standard_normal(25)
    assert np.array_equal(boot_mean(d, None, 500, 7), boot_mean(d, cluster_keys(ids), 500, 7))
    a, = boot_sums([inter], None, 50, 1)
    b, = boot_sums([inter], [f"k{i}" for i in range(25)], 50, 1)
    assert np.array_equal(a, b)


def test_building_interval_wider_when_sheets_repeat_their_building():
    """Ten buildings, nine sheets each, every sheet of a building scoring the same: the sheet-level bootstrap
    counts 90 independent units where there are 10, so its interval is about sqrt(9) = 3 times too narrow."""
    ids = _sheet_ids(10, 9)
    b_val = np.linspace(0.4, 0.9, 10)                          # one IoU per building
    inter = np.repeat(b_val, 9)[:, None] * np.full((90, 4), 100.0)
    union = np.full((90, 4), 100.0)
    lo_s, hi_s = S.bootstrap_miou(inter, union)
    lo_b, hi_b = S.bootstrap_miou(inter, union, keys=cluster_keys(ids, "building"))
    assert hi_b - lo_b > 2.0 * (hi_s - lo_s)
    assert lo_b < lo_s and hi_b > hi_s                           # the clustered interval contains the sheet one here

    # paired differences: the same structure, the clustered interval wider and the verdict can change
    a = {p: {"m": 0.5} for p in ids}
    eff = {f"bldg_{k}": 0.02 * (k - 3) for k in range(10)}        # building effects with a small positive mean
    b = {p: {"m": 0.5 + eff[p.split("_s")[0]]} for p in ids}
    r_b = C.paired(a, b, "m")                                   # auto: buildings
    r_s = C.paired(a, b, "m", cluster="none")
    assert r_b["cluster"] == "building" and r_b["clusters"] == 10 and r_s["clusters"] == 90
    w_b = r_b["ci95"][1] - r_b["ci95"][0]
    w_s = r_s["ci95"][1] - r_s["ci95"][0]
    assert w_b > 2.0 * w_s and r_b["ci95_sheet"] == r_s["ci95"]
    assert r_b["mean_diff"] == pytest.approx(r_s["mean_diff"])


def test_interval_needs_ten_plans_and_two_clusters():
    """Five buildings: the clustered interval is given (coarse) with its cluster count; one building: no
    clustered interval, the plan-level one stays; fewer than ten plans: neither."""
    ids = _sheet_ids(5, 4)                                       # 20 sheets from 5 buildings
    a = {p: {"m": 0.5} for p in ids}
    b = {p: {"m": 0.5 + 0.01 * i} for i, p in enumerate(ids)}
    r = C.paired(a, b, "m")
    assert r["n"] == 20 and r["clusters"] == 5 and r["ci95"] is not None and r["ci95_sheet"] is not None
    one = _sheet_ids(1, 12)
    r = C.paired({p: {"m": 0.5} for p in one}, {p: {"m": 0.5 + 0.01 * i} for i, p in enumerate(one)}, "m")
    assert r["clusters"] == 1 and r["ci95"] is None and r["verdict"] is None and r["ci95_sheet"] is not None
    few = ids[:9]
    r = C.paired({p: a[p] for p in few}, b, "m")
    assert r["ci95"] is None and r["ci95_sheet"] is None
    assert n_clusters(cluster_keys(ids)) == 5


# ------------------------------------------------------------------ wall completeness
def _walls_state(walls, ppm=100.0):
    from l5.state import CANVAS_VERSION, Crop, Plan, Scale, State, Wall, validate_state
    box = (0, 0, 1200, 1200)
    plan = Plan(plan_id="p0", building_box_px=list(box), storey_name="Test", scale=Scale(ppm, "scalebar", "high"),
                crop=Crop(0, 0, 1200, 1200, 1.0, [1200, 1200]),
                walls=[Wall(id=f"w{i}", a=list(a), b=list(b), thickness_px=t, globalid=f"gt{i}")
                       for i, (a, b, t) in enumerate(walls)], doors=[], windows=[], rooms=[])
    st = State(sheet={"path": "/synthetic/sheet.png", "size_px": [1200, 1200], "dpi": 300, "sha1": "synthetic"},
               plans=[plan], contract={"model": "none", "prompt_hashes": {}, "reasoning": {},
                                       "canvas_version": CANVAS_VERSION, "source": "model"})
    validate_state(st)
    return st


def test_wall_recall_precision_and_tolerance_sweep(tmp_path):
    """Four separate ground-truth walls; the built model has three of them (one moved 2 px = 20 mm across its
    axis, one 20 % thicker) and one extra wall where the drawing has none: recall 3/4, precision 3/4, one
    unmatched and one extra wall; at 10 mm the moved wall is not placed, at 25 and 50 mm it is."""
    from l5.build import build_ifc
    from l5.eval.ifc_level import score_ifc
    gt_walls = [((100, 100 + 200 * i), (600, 100 + 200 * i), 20.0) for i in range(4)]
    gt = _walls_state(gt_walls)
    built = [((100, 100), (600, 100), 20.0), ((100, 302), (600, 302), 20.0), ((100, 500), (600, 500), 24.0),
             ((1000, 100), (1000, 600), 20.0)]                   # wall 3 missing, one extra vertical wall
    res = build_ifc(_walls_state(built), tmp_path / "model.ifc")
    s = score_ifc(res.ifc_path, None, gt_state=gt)
    w = s["walls"]
    assert (w["n_gt"], w["matched"], w["n_built"], w["supported_n"]) == (4, 3, 4, 3)
    assert w["recall"] == pytest.approx(0.75) and w["precision"] == pytest.approx(0.75)
    assert w["unmatched_gt_n"] == 1 and w["extra_built_n"] == 1
    sw = w["tolerance_sweep"]
    assert sw["10"]["tol_mm"] == pytest.approx(10.0) and sw["50"]["tol_mm"] == pytest.approx(50.0)
    assert (sw["10"]["placed_n"], sw["25"]["placed_n"], sw["50"]["placed_n"]) == (2, 3, 3)
    assert sw["25"]["placed_n"] == w["placed_n"] and sw["25"]["thickness_ok_n"] == w["thickness_within_tol_n"]
    # the thicker wall is 4 px = 40 mm off: outside 10 and 25 mm, inside 50 mm
    assert (sw["10"]["thickness_ok_n"], sw["25"]["thickness_ok_n"], sw["50"]["thickness_ok_n"]) == (2, 2, 3)

    # pooled over two such sheets the counts add, and the per-plan columns carry them
    q = S.completeness_pooled([s, s])
    assert (q["walls_gt_n"], q["walls_matched_n"], q["walls_built_n"], q["walls_supported_n"]) == (8, 6, 8, 6)
    assert q["walls_unmatched_gt_n"] == 2 and q["walls_extra_built_per_sheet_mean"] == pytest.approx(1.0)
    assert q["tolerance_sweep"]["10"]["placement"] == pytest.approx(4 / 8)
    cols = S.completeness_columns(s)
    assert cols["ifc.walls_unmatched_gt_n"] == 1 and cols["ifc.walls_placed_n_tol50"] == 3
    assert q["host_all_n"] == 0 and np.isnan(q["host_correct_recall"])
