"""Rasteriser on synthetic geometry (sheet 1024 x 1024, so the canvas factor is 1)."""
import numpy as np
from shapely.geometry import Polygon

from l5.raster import LABELS, element_geoms, rasterise_elements, render_canvas, rasterise_state, vis, write_pred
from l5.state import Column, Crop, Opening, Plan, Room, Scale, Wall, assign_ids

SIZE = [1024, 1024]


def plan_with(**kw) -> Plan:
    p = Plan("p0", [0, 0, 1024, 1024], None, Scale(kw.pop("ppm", None)), Crop(0, 0, 1024, 1024, 1.0, SIZE), **kw)
    return assign_ids(p)


def test_wall_pixel_count():
    """A 10 px wall from x 100 to 300 at y 200 covers rows 195..204 and columns 100..299 by the centre rule."""
    lab = rasterise_state(plan_with(walls=[Wall("", [100, 200], [300, 200], 10.0)]), SIZE)
    assert int((lab == LABELS["boundary"]).sum()) == 10 * 200
    ys, xs = np.where(lab == 1)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (195, 204, 100, 299)


def test_door_and_window_take_precedence_over_boundary_and_room():
    plan = plan_with(walls=[Wall("", [100, 200], [300, 200], 10.0)],
                     doors=[Opening("", [150, 200], [170, 200])], windows=[Opening("", [250, 200], [280, 200])],
                     rooms=[Room("", "OH", False, [[100, 100], [300, 100], [300, 300], [100, 300]])])
    lab = rasterise_state(plan, SIZE)
    assert int((lab == 2).sum()) == 20 * 10           # door buffered to the host wall's 10 px, flat caps
    assert int((lab == 3).sum()) == 30 * 10
    assert int((lab == 1).sum()) == 10 * 200 - 200 - 300
    assert int((lab == 4).sum()) == 200 * 200 - 10 * 200


def test_outdoor_room_not_drawn_and_nested_room_after_container():
    plan = plan_with(rooms=[Room("", "PARVEKE", True, [[0, 0], [50, 0], [50, 50], [0, 50]]),
                            Room("", "WC", False, [[120, 120], [140, 120], [140, 140], [120, 140]]),
                            Room("", "OH", False, [[100, 100], [300, 100], [300, 300], [100, 300]])])
    lab, rooms, _ = render_canvas(plan, SIZE)
    assert lab[:50, :50].sum() == 0
    assert int((lab == 4).sum()) == 200 * 200
    assert [r["name"] for r in rooms] == ["PARVEKE", "WC", "OH"]


def test_columns_and_railings_are_boundary_and_fallback_opening_width():
    plan = plan_with(walls=[Wall("", [500, 500], [600, 500], 4.0, kind="railing")],
                     columns=[Column("", [[10, 10], [20, 10], [20, 20], [10, 20]])])
    lab = rasterise_state(plan, SIZE)
    assert int((lab == 1).sum()) == 4 * 100 + 10 * 10
    no_wall = plan_with(doors=[Opening("", [100, 100], [120, 100])], ppm=50.0)
    lab2 = rasterise_state(no_wall, SIZE)
    assert int((lab2 == 2).sum()) == 20 * 10            # 0.2 m * 50 px/m = 10 px


def test_element_geoms_in_sheet_and_canvas_frames():
    plan = plan_with(walls=[Wall("", [100, 200], [300, 200], 10.0)], doors=[Opening("", [150, 200], [170, 200])],
                     rooms=[Room("", "OH", False, [[0, 0], [10, 0], [10, 10]])])
    g = element_geoms(plan)
    assert g["w0"].area == 2000 and g["d0"].area == 200 and isinstance(g["r0"], Polygon)
    c = rasterise_elements(plan, [2048, 2048], frame="canvas")
    assert c["w0"].area == 2000 / 4


def test_vis_and_write_pred(tmp_path):
    plan = plan_with(walls=[Wall("", [100, 200], [300, 200], 10.0)])
    gray = np.full((1024, 1024), 255, np.uint8)
    info = write_pred(plan, gray, tmp_path)
    assert info["n_walls"] == 1
    assert {p.name for p in tmp_path.iterdir()} == {"pred_label.png", "pred_rooms.json", "pred_vis.png"}
    assert vis(gray, rasterise_state(plan, SIZE)).size == (1024, 1024)
