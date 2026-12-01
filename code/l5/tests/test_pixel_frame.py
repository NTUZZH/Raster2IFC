"""Sampling frame of the guard's and the verifier's ink readers (l5.measure.scan.sample_px, closing_rows).

Synthetic sheets are drawn with exact pixel-area coverage (pixel (r, c) covers [c, c + 1] x [r, r + 1], the
renderer's convention), so the true axis of every drawn wall is known to sub-pixel precision; one test reads a
sheet of the project renderer (development building bs_duplex) against its ground-truth state."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from l5.measure import drafting, load_params as measure_params, scan
from l5.state import Crop, Plan, Scale, State, Wall, load_state
from l5.verify import load_params as verify_params
from l5.verify import checks
from l5.verify.report import verify

MP, VP = measure_params(), verify_params()
WS = 5.9                       # outline stroke width at 300 dpi, px
N = 400
ROOT = Path(__file__).resolve().parents[3]


def _cover(lo, hi, n):
    i = np.arange(n, dtype=float)
    return np.clip(np.minimum(i + 1, hi) - np.maximum(i, lo), 0, 1)


def _rect(img, x0, x1, y0, y1, dark=1.0):
    img[:] = np.maximum(img, dark * np.outer(_cover(y0, y1, img.shape[0]), _cover(x0, x1, img.shape[1])))


def _drafted(yc, t, vertical=False):
    """Darkness map of an outlined, hatched wall from x = 40 to 360 on the axis y = yc (transposed if vertical)."""
    dk = np.zeros((N, N))
    for f in (yc - t / 2, yc + t / 2):
        _rect(dk, 40 - WS / 2, 360 + WS / 2, f - WS / 2, f + WS / 2)
    for x in (40, 360):
        _rect(dk, x - WS / 2, x + WS / 2, yc - t / 2 - WS / 2, yc + t / 2 + WS / 2)
    for x in np.arange(44, 358, 6.0):
        _rect(dk, x, x + 1.0, yc - t / 2, yc + t / 2, 0.6)
    return dk.T.copy() if vertical else dk


def _solid(yc, t, vertical=False):
    dk = np.zeros((N, N))
    _rect(dk, 40, 360, yc - t / 2, yc + t / 2)
    return dk.T.copy() if vertical else dk


def _gray(dk):
    return np.round(255 * (1 - dk)).astype(np.uint8)


def _axis(yc, vertical, reverse=False):
    a, b = ([40.0, yc], [360.0, yc]) if not vertical else ([yc, 40.0], [yc, 360.0])
    return (b, a) if reverse else (a, b)


def _bias(a, b, c):
    """Offset c along the left normal of a -> b as a displacement along the wall's cross axis (sheet px)."""
    _, _, _, u, n = scan.frame(a, b)
    return float(c * (n[1] if abs(u[0]) > 0.5 else n[0]))


def _guard_bias(dk, yc, t, vertical, reverse=False):
    a, b = _axis(yc, vertical, reverse)
    rec = drafting.measure(dk.astype(np.float32), a, b, t, 60.0, WS, MP["drafting"])
    assert rec["measured"], rec["flag"]
    return _bias(a, b, float(np.median([0.5 * (lo + hi) for _, lo, hi in rec["stations"]])))


def _scan_bias(dk, yc, t, vertical, reverse=False):
    a, b = _axis(yc, vertical, reverse)
    ink, _, _ = scan.sheet_ink(_gray(dk), MP["scan"])
    sr = scan.stations(ink, a, b, t, MP["scan"])
    assert len(sr["valid"]) >= 5
    return (_bias(a, b, float(np.median([0.5 * (x[1] + x[2]) for x in sr["valid"]]))),
            float(np.median([x[2] - x[1] for x in sr["valid"]])))


def test_the_pixel_centre_is_stated_once_in_the_parameter_file():
    raw = json.loads((Path(drafting.__file__).with_name("params.json")).read_text())
    assert set(raw["raster"]["pixel_centre"]) == {"value", "note"} and raw["raster"]["pixel_centre"]["note"]
    assert scan.PIXEL_CENTRE == raw["raster"]["pixel_centre"]["value"] == 0.5
    assert MP["raster"]["pixel_centre"] == 0.5
    img = np.zeros((5, 5), np.float32)
    img[2, 3] = 1.0                                # pixel (r=2, c=3) is centred at sheet (3.5, 2.5)
    assert scan.sample_px(img, np.array([[3.5]]), np.array([[2.5]]))[0, 0] == pytest.approx(1.0)
    assert checks.sample(img, np.array([3.5, 2.5]))[()] == pytest.approx(1.0)


@pytest.mark.parametrize("k", range(2, 12))
def test_closing_matches_opencv_for_odd_elements_and_moves_no_run_for_even_ones(k):
    rng = np.random.default_rng(k)
    m = (rng.random((20, 80)) < 0.4).astype(np.uint8)
    old = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
    new = scan.closing_rows(m, k)
    if k % 2:
        assert (old == new).all()
    else:                                          # OpenCV's even element moves every closed run by one sample
        r = np.zeros((1, 60), np.uint8)
        r[0, 20:30] = 1
        r[0, 30 + k - 1:40] = 1                    # a gap of k - 1 samples: closed
        assert scan.runs(scan.closing_rows(r, k)[0] > 0) == [(20, 40)]
        assert scan.runs(cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))[0] > 0) == [(21, 41)]
    one = np.zeros((3, 50), bool)
    one[:, 10:25] = True
    assert (scan.close1d(one, k) == one).all() and (checks.close1d_rows(one, k) == one).all()


YC = tuple(150.0 + i / 16 for i in range(16))   # sub-pixel axis positions: the 0.5 px sampling step quantises each
TOL = 0.15                                      # single reading by up to 0.5 px, so the tests compare the mean over
                                                # these positions (residual of the readers themselves: 0.13 px)


@pytest.mark.parametrize("vertical", [False, True])
def test_guard_reads_the_drafted_band_centre_at_the_drawn_axis(vertical):
    b = [_guard_bias(_drafted(yc, t, vertical), yc, t, vertical) for yc in YC for t in (4.9, 12.0, 20.0)]
    assert max(map(abs, b)) <= 0.5 and abs(float(np.mean(b))) <= TOL


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("vertical", [False, True])
def test_scan_reader_is_centred_for_even_and_odd_closing_elements(vertical, reverse):
    ps = MP["scan"]
    parity = set()
    for t in (6.0, 8.3, 12.0, 15.0, 20.0, 24.6):
        k = round(max(ps["close_min"], ps["close_frac"] * t) / ps["step_n"])
        parity.add(k % 2)
        b = []
        for yc in YC:
            bias, width = _scan_bias(_solid(yc, t, vertical), yc, t, vertical, reverse)
            assert abs(bias) <= 0.5, (t, k, yc)
            assert abs(width - t) <= 1.0
            b.append(bias)
        assert abs(float(np.mean(b))) <= TOL, (t, k)
    assert parity == {0, 1}                        # both kinds of closing element were exercised


def test_without_the_pixel_centre_the_readers_are_half_a_pixel_off(monkeypatch):
    monkeypatch.setattr(scan, "PIXEL_CENTRE", 0.0)
    for vertical in (False, True):
        b = [_guard_bias(_drafted(yc, 12.0, vertical), yc, 12.0, vertical) for yc in YC]
        assert float(np.mean(b)) == pytest.approx(-0.5, abs=TOL)
        b = [_scan_bias(_solid(yc, 13.0, vertical), yc, 13.0, vertical)[0] for yc in YC]
        assert float(np.mean(b)) == pytest.approx(-0.5, abs=TOL)


def _state(a, b, t):
    plan = Plan(plan_id="p0", building_box_px=[0, 0, N, N], storey_name=None,
                scale=Scale(px_per_m=60.0, basis="ground_truth"), crop=Crop(0, 0, N, N, 1.0, [N, N]),
                walls=[Wall(id="w0", a=list(a), b=list(b), thickness_px=t, kind="wall")])
    return State(sheet={"path": "", "size_px": [N, N], "dpi": 300}, plans=[plan], contract={})


@pytest.mark.parametrize("vertical", [False, True])
def test_verifier_band_and_face_offsets_are_centred(vertical):
    for t in (8.3, 12.0, 20.0):
        band, faces = [], []
        for yc in YC[::2]:
            a, b = _axis(yc, vertical)
            rep = verify(_state(a, b, t), _gray(_drafted(yc, t, vertical)), "drafting", VP)
            ev = next(e for e in rep["elements"] if e["id"] == "w0")["evidence"]
            band.append(_bias(a, b, ev["drawn_offset_px"]))
            faces.append(_bias(a, b, ev["offset_median_px"]))
        assert abs(float(np.mean(band))) <= TOL and abs(float(np.mean(faces))) <= TOL, (t, band, faces)


SHEET = ROOT / "data/rendered/bs_duplex/storey_1/tier0/300/clean"


@pytest.mark.skipif(not (SHEET / "gt/state.json").exists(), reason="rendered development sheet absent")
def test_guard_reads_renderer_walls_without_a_half_pixel_bias():
    st = load_state(SHEET / "gt/state.json", validate=False)
    dk = drafting.darkness(cv2.imread(str(SHEET / "sheet.png"), cv2.IMREAD_GRAYSCALE))
    p = MP["drafting"]
    biases = []
    for w in st.plans[0].walls:
        if w.kind != "wall" or not w.thickness_px:
            continue
        d = np.subtract(w.b, w.a)
        if np.hypot(*d) < 40 or min(abs(d[0]), abs(d[1])) > 0.02 * np.hypot(*d):
            continue
        rec = drafting.measure(dk, w.a, w.b, w.thickness_px, None, WS, p)
        if rec["measured"] and not rec["leaves"] and rec["agree_share"] >= p["unambiguous_share"]:
            biases.append(_bias(w.a, w.b, float(np.median([0.5 * (lo + hi) for _, lo, hi in rec["stations"]]))))
    assert len(biases) >= 5
    assert abs(float(np.median(biases))) <= 0.15
