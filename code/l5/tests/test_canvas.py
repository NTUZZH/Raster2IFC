"""Sheet loading and the canvas transform (canvas-1024-v1)."""
import numpy as np
import pytest
from PIL import Image

from l5.io import CANVAS, canvas_scale, load_sheet, resize_long_side, sheet_to_canvas
from l5.raster import rasterise_state
from l5.state import Crop, Plan, Scale, Wall


def test_canvas_scale():
    assert canvas_scale([2048, 1024]) == 0.5
    assert canvas_scale([500, 1000]) == 1.024
    assert sheet_to_canvas is canvas_scale


def test_resize_never_enlarges_unless_asked():
    im = Image.new("L", (1500, 1000), 255)
    same, f = resize_long_side(im, 2048)
    assert same.size == (1500, 1000) and f == 1.0
    up, f = resize_long_side(im, 2048, allow_enlarge=True)
    assert up.size == (2048, round(1000 * 2048 / 1500)) and f == pytest.approx(2048 / 1500)
    down, f = resize_long_side(im, 750)
    assert down.size == (750, 500) and f == 0.5


@pytest.mark.parametrize("mode,ext", [("L", "png"), ("RGB", "png"), ("RGB", "jpg"), ("RGBA", "png")])
def test_load_raster(tmp_path, mode, ext):
    im = Image.new(mode, (40, 30), (0, 0, 0) if mode != "L" else 0)
    p = tmp_path / f"a.{ext}"
    im.save(p, dpi=(150, 150))
    s = load_sheet(p)
    assert s.size == [40, 30] and s.gray.shape == (30, 40) and s.gray.dtype == np.uint8
    assert (s.rgb is None) == (mode == "L")
    assert s.dpi == pytest.approx(150, abs=1)
    assert len(s.sha1) == 40 and s.image().size == (40, 30)


def test_load_pdf_page_at_300_dpi(tmp_path):
    im = Image.new("RGB", (100, 50), (255, 255, 255))
    p = tmp_path / "a.pdf"
    im.save(p, resolution=72)                 # 100 x 50 pt page
    s = load_sheet(p)
    assert s.dpi == 300.0 and s.page == 1
    assert abs(s.size[0] - round(100 * 300 / 72)) <= 1 and abs(s.size[1] - round(50 * 300 / 72)) <= 1


def test_label_sits_top_left_and_is_clipped():
    """A sheet of 2048 x 1024 (s = 0.5) fills the top 512 rows; geometry past the sheet edge is cut."""
    plan = Plan("p0", [0, 0, 2048, 1024], None, Scale(None), Crop(0, 0, 2048, 1024, 1.0, [2048, 1024]),
                walls=[Wall("w0", [0, 1000], [2048, 1000], 100.0)])     # band y 950..1050 in sheet px
    lab = rasterise_state(plan, [2048, 1024])
    assert lab.shape == (CANVAS, CANVAS)
    rows = np.where((lab == 1).any(axis=1))[0]
    assert rows.min() == 475 and rows.max() == 511       # 950 * 0.5 = 475; clipped at round(1024 * 0.5)
