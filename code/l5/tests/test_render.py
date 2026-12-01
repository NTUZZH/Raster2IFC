"""Tests of l5.render: seeded noise, the rotation affine, the benchmark layout, the disk guard.

The layout test feeds an existing render (logs/renderer_check/bs_duplex_storey_1) to the
benchmark's storey job in place of a renderer run, so no IFC is opened.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from l5 import paths
from l5.render import benchmark, noise, sheet

CHECK_RENDER = paths.PROJECT_ROOT / "logs" / "renderer_check" / "bs_duplex_storey_1"


def _small_sheet(w=640, h=480):
    g = np.full((h, w), 255, np.uint8)
    cv2.rectangle(g, (100, 80), (520, 400), 0, 6)
    cv2.line(g, (100, 240), (520, 240), 0, 1)
    cv2.putText(g, "A101", (250, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    return g


@pytest.mark.parametrize("level", noise.NOISE_LEVELS)
def test_noise_is_deterministic_for_a_seed(level):
    g = _small_sheet()
    a, ra = noise.apply_noise(g, level, 123)
    b, rb = noise.apply_noise(g, level, 123)
    assert a.shape == g.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert json.dumps(ra, sort_keys=True) == json.dumps(rb, sort_keys=True)
    if level != "clean":
        c, _ = noise.apply_noise(g, level, 124)
        assert not np.array_equal(a, c)
    else:
        assert np.array_equal(a, g)


def test_printscan_jpeg_bytes_decode_to_the_image():
    g = _small_sheet()
    img, rec, enc = noise.apply_noise(g, "printscan", 11, return_encoded=True)
    assert rec["stored_as"] == "jpeg" and enc[:3] == b"\xff\xd8\xff"
    dec = cv2.imdecode(np.frombuffer(enc, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(dec, img)
    assert np.array_equal(img, noise.apply_noise(g, "printscan", 11)[0])
    _, rec2, enc2 = noise.apply_noise(g, "photocopy", 11, return_encoded=True)
    assert enc2 is None and rec2["stored_as"] == "png"


def test_photocopy_is_binary_and_printscan_has_grey_paper():
    g = _small_sheet()
    pc, _ = noise.apply_noise(g, "photocopy", 5)
    assert set(np.unique(pc)) <= {0, 255}
    ps, rec = noise.apply_noise(g, "printscan", 5)
    lo, hi = noise.load_params()[0]["printscan"]["paper_grey"]
    assert lo - 15 <= np.median(ps) <= hi + 5


def test_derive_seed_is_stable():
    assert noise.derive_seed(0, "b", 1, "tier1", 100, "printscan") == \
        noise.derive_seed(0, "b", 1, "tier1", 100, "printscan")
    assert noise.derive_seed(0, "b", 1, "tier1", 100, "printscan") != \
        noise.derive_seed(0, "b", 1, "tier1", 200, "printscan")


def test_rotation_affine_maps_a_known_point():
    w, h = 800, 600
    g = np.full((h, w), 255, np.uint8)
    g[149:152, 199:202] = 0                      # 3 x 3 dot centred on pixel (200, 150)
    p_clean = np.array([200.5, 150.5])           # its centre in the corner-origin sheet frame
    angle = 8.0
    out = noise._warp(g, angle)
    a = noise.rotation_affine(angle, (w, h))
    expected = noise.apply_affine_points(p_clean, a)[0]
    d = 255.0 - out.astype(float)
    ys, xs = np.mgrid[0:h, 0:w]
    measured = np.array([(d * xs).sum() / d.sum(), (d * ys).sum() / d.sum()]) + 0.5
    assert np.allclose(measured, expected, atol=0.1), (measured, expected)
    # the centre of the sheet is fixed; counter-clockwise on the image moves a right-hand
    # point upwards (smaller y)
    assert np.allclose(noise.apply_affine_points([w / 2, h / 2], a)[0], [w / 2, h / 2])
    assert noise.apply_affine_points([w, h / 2], a)[0][1] < h / 2


def test_noise_record_affine_matches_drawn_rotation():
    g = _small_sheet()
    _, rec = noise.apply_noise(g, "printscan", 9)
    ang = rec["drawn"]["rotation_deg"]
    assert np.allclose(rec["affine_px"], noise.rotation_affine(ang, (g.shape[1], g.shape[0])), atol=1e-8)


def test_transform_map_moves_primitives_and_model_affine():
    m = {"sheet": {"model_to_px": [[100.0, 0.0, 50.0], [0.0, -100.0, 400.0]],
                   "px_to_model": [[0.01, 0.0, -0.5], [0.0, -0.01, 4.0]], "px_per_m": 100.0},
         "primitives": [{"kind": "wall_outline", "points_px": [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0]],
                         "holes_px": [[[12.0, 22.0], [14.0, 22.0], [14.0, 24.0]]],
                         "drawn_lines_px": [[[10.0, 20.0], [30.0, 20.0]]]},
                        {"kind": "door_swing", "hinge_px": [5.0, 6.0], "width_m": 0.9}]}
    a = noise.rotation_affine(3.0, (640, 480))
    t = noise.transform_map(m, a, "printscan")
    exp = noise.apply_affine_points([[10.0, 20.0], [30.0, 20.0], [30.0, 40.0]], a)
    assert np.allclose(t["primitives"][0]["points_px"], exp, atol=0.01)
    assert np.allclose(t["primitives"][1]["hinge_px"], noise.apply_affine_points([5.0, 6.0], a)[0], atol=0.01)
    assert len(t["primitives"][0]["holes_px"][0]) == 3
    # a model point goes to the same pixel through the new model_to_px as through old + affine
    xm = np.array([1.5, 2.0])
    old = np.asarray(m["sheet"]["model_to_px"]) @ np.r_[xm, 1.0]
    new = np.asarray(t["sheet"]["model_to_px"]) @ np.r_[xm, 1.0]
    assert np.allclose(new, noise.apply_affine_points(old, a)[0], atol=1e-6)
    back = np.asarray(t["sheet"]["px_to_model"]) @ np.r_[new, 1.0]
    assert np.allclose(back, xm, atol=1e-6)
    assert m["primitives"][0]["points_px"][0] == [10.0, 20.0]       # input left untouched


def test_disk_guard_raises_above_free_space(tmp_path):
    free = benchmark.free_gb(tmp_path)
    assert benchmark.check_free_space(tmp_path, 0.0) == pytest.approx(free, rel=0.01)
    with pytest.raises(benchmark.DiskSpaceError):
        benchmark.check_free_space(tmp_path, free + 1000.0)


def test_render_storey_aborts_on_disk_floor(tmp_path):
    job = dict(building={"id": "x", "ifc_path": str(tmp_path / "x.ifc")}, storey_index=0, out_root=str(tmp_path),
               tiers=["tier1"], scales=[100], noises=["clean"], seed=0, threads=1,
               min_free_gb=benchmark.free_gb(tmp_path) + 1000.0, compress_level=1, gt_hook=None)
    with pytest.raises(benchmark.DiskSpaceError):
        benchmark.render_storey(job)


@pytest.mark.skipif(not (CHECK_RENDER / "map.json").exists(), reason="reference render not on disk")
def test_benchmark_layout_for_one_storey(tmp_path, monkeypatch):
    calls = []

    def fake_render(ifc, storey, tier, scale, out_dir, threads=4, extra_args=(), timeout=1800):
        calls.append(scale)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in ("sheet.png", "map.json"):
            shutil.copy(CHECK_RENDER / f, out_dir / f)
        m = json.loads((out_dir / "map.json").read_text())
        return {"out": str(out_dir), "storey": m["sheet"]["storey"], "scale": m["sheet"]["scale"],
                "rotation": m["sheet"]["rotation_deg"], "primitives": len(m["primitives"]),
                "stats": m["stats"], "skipped": len(m["skipped"]), "seconds": 1.0, "wall_seconds": 1.0,
                "scale_denominator": m["sheet"]["scale_denominator"], "fit": sheet.plan_fit(m)}

    monkeypatch.setattr(benchmark, "render_sheet", fake_render)
    hooked = []
    ifc = tmp_path / "Duplex.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    out_root = tmp_path / "rendered"
    job = dict(building={"id": "bs_duplex", "ifc_path": str(ifc), "licence": "CC BY 4.0"}, storey_index=1,
               out_root=str(out_root), tiers=["tier1"], scales=[100, 20], noises=list(noise.NOISE_LEVELS),
               seed=0, threads=1, min_free_gb=0.0, compress_level=1, gt_hook=hooked.append,
               renderer_sha1="test")
    res = benchmark.render_storey(job)
    assert calls == [100]                               # 1:20 predicted not to fit, never drawn
    assert [r["status"] for r in res["not_rendered"]] == ["does_not_fit"]
    assert res["not_rendered"][0]["scale"] == 20 and res["not_rendered"][0]["predicted"]
    assert len(res["sheets"]) == 3 and not res["errors"]
    assert len(hooked) == 3
    clean_map = json.loads((CHECK_RENDER / "map.json").read_text())
    for n in noise.NOISE_LEVELS:
        d = out_root / "bs_duplex" / "storey_1" / "tier1" / "100" / n
        sf = "sheet.jpg" if n == "printscan" else "sheet.png"
        assert benchmark.sheet_file_for(n) == sf
        assert all((d / f).exists() for f in (sf,) + benchmark.DATA_FILES)
        assert not (d / ("sheet.png" if sf == "sheet.jpg" else "sheet.jpg")).exists()
        assert json.loads((d / "render.json").read_text())["sheet_file"] == sf
        img = cv2.imread(str(d / sf), cv2.IMREAD_UNCHANGED)
        assert img.shape == (3508, 4961) and img.dtype == np.uint8
        if n == "printscan":
            assert (d / sf).read_bytes()[:3] == b"\xff\xd8\xff"           # a JPEG file
        m = json.loads((d / "map.json").read_text())
        assert len(m["primitives"]) == len(clean_map["primitives"])
        assert m["sheet"]["ifc"] == "Duplex.ifc"
        nrec = json.loads((d / "noise.json").read_text())
        p0 = clean_map["primitives"][0]["points_px"][0]
        assert np.allclose(m["primitives"][0]["points_px"][0],
                           noise.apply_affine_points(p0, nrec["affine_px"])[0], atol=0.011)
    assert not (out_root / "bs_duplex" / "storey_1" / "tier1" / "100" / "_clean").exists()
    assert (out_root / "bs_duplex" / "storey_1" / "tier1" / "20" / "not_rendered.json").exists()
    # index lines and skip-if-exists
    n = benchmark._merge_jsonl(out_root / "index.jsonl", res["sheets"], benchmark.sheet_key)
    assert n == 3
    lines = [json.loads(x) for x in (out_root / "index.jsonl").read_text().splitlines()]
    assert {x["noise"] for x in lines} == set(noise.NOISE_LEVELS)
    assert all(len(x["sheet_sha1"]) == 40 and x["bytes"][x["sheet_file"]] > 0 for x in lines)
    assert {x["noise"]: x["sheet_file"] for x in lines} == {"clean": "sheet.png", "photocopy": "sheet.png",
                                                            "printscan": "sheet.jpg"}
    assert lines[0]["stats"]["doors"] == clean_map["stats"]["doors"]
    calls.clear()
    res2 = benchmark.render_storey(job)
    assert calls == [] and len(res2["sheets"]) == 3
    assert [r["sheet_sha1"] for r in res2["sheets"]] == [r["sheet_sha1"] for r in res["sheets"]]


@pytest.mark.skipif(not (CHECK_RENDER / "map.json").exists(), reason="reference render not on disk")
def test_plan_fit_on_reference_render():
    m = json.loads((CHECK_RENDER / "map.json").read_text())
    f = sheet.plan_fit(m)
    assert f["fits"] and f["scale_denominator"] == 100
    assert not sheet.fits_scale(tuple(f["extent_m"]), 20)
    assert sheet.fits_scale(tuple(f["extent_m"]), 300)


@pytest.mark.skipif(not (CHECK_RENDER / "map.json").exists(), reason="reference render not on disk")
def test_noise_levels_added_later_reuse_the_clean_sheet(tmp_path, monkeypatch):
    calls = []

    def fake_render(ifc, storey, tier, scale, out_dir, threads=4, extra_args=(), timeout=1800):
        calls.append(scale)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in ("sheet.png", "map.json"):
            shutil.copy(CHECK_RENDER / f, out_dir / f)
        m = json.loads((out_dir / "map.json").read_text())
        return {"out": str(out_dir), "storey": m["sheet"]["storey"], "scale": m["sheet"]["scale"],
                "rotation": 0.0, "primitives": len(m["primitives"]), "stats": m["stats"], "skipped": 0,
                "seconds": 1.0, "wall_seconds": 1.0, "scale_denominator": 100, "fit": sheet.plan_fit(m)}

    monkeypatch.setattr(benchmark, "render_sheet", fake_render)
    ifc = tmp_path / "Duplex.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    out_root = tmp_path / "rendered"
    job = dict(building={"id": "bs_duplex", "ifc_path": str(ifc)}, storey_index=1, out_root=str(out_root),
               tiers=["tier1"], scales=[100], noises=["clean"], seed=0, threads=1, min_free_gb=0.0,
               compress_level=1, gt_hook=None, renderer_sha1="test")
    benchmark.render_storey(job)
    res = benchmark.render_storey(dict(job, noises=list(noise.NOISE_LEVELS)))
    assert calls == [100]                                   # rendered once, levels added from disk
    assert len(res["sheets"]) == 3
    d = out_root / "bs_duplex" / "storey_1" / "tier1" / "100"
    clean = json.loads((CHECK_RENDER / "map.json").read_text())
    for n in ("printscan", "photocopy"):
        m = json.loads((d / n / "map.json").read_text())
        a = json.loads((d / n / "noise.json").read_text())["affine_px"]
        p0 = clean["primitives"][0]["points_px"][0]
        assert np.allclose(m["primitives"][0]["points_px"][0], noise.apply_affine_points(p0, a)[0], atol=0.011)
        assert m["sheet"]["image_noise"]["level"] == n
