"""Schema validation of geometry-v1 states."""
import copy

import jsonschema
import pytest

from l5.state import Crop, Opening, Plan, Room, Scale, State, Wall, assign_ids, load_state, save_state, to_dict, validate_state


def small_state() -> State:
    plan = Plan(plan_id="p0", building_box_px=[0, 0, 100, 80], storey_name=None, scale=Scale(None),
                crop=Crop(0, 0, 100, 80, 1.0, [100, 80]),
                walls=[Wall("", [10, 10], [90, 10], 6.0)], doors=[Opening("", [20, 10], [30, 10])],
                rooms=[Room("", "OH", False, [[10, 10], [90, 10], [90, 70], [10, 70]])])
    assign_ids(plan)
    return State(sheet={"path": "/x.png", "size_px": [100, 80], "dpi": None, "sha1": None}, plans=[plan],
                 contract={"model": "m", "prompt_hashes": {}, "reasoning": {}, "canvas_version": "canvas-1024-v1"})


def test_valid_state_and_round_trip(tmp_path):
    st = small_state()
    validate_state(st)
    save_state(st, tmp_path / "s.json")
    back = load_state(tmp_path / "s.json")
    assert to_dict(back) == to_dict(st)
    assert [w.id for w in back.plans[0].walls] == ["w0"] and back.plans[0].doors[0].id == "d0"


@pytest.mark.parametrize("path,value", [
    (("plans", 0, "walls", 0, "thickness_px"), 0.0),
    (("plans", 0, "walls", 0, "kind"), "door"),
    (("plans", 0, "scale", "basis"), "guess"),
    (("version",), "geometry-v0"),
])
def test_invalid_states_fail(path, value):
    d = to_dict(small_state())
    x = d
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = value
    with pytest.raises(jsonschema.ValidationError):
        validate_state(d)


def test_room_polygon_needs_three_points():
    d = to_dict(small_state())
    d2 = copy.deepcopy(d)
    d2["plans"][0]["rooms"][0]["polygon"] = [[0, 0], [1, 1]]
    with pytest.raises(jsonschema.ValidationError):
        validate_state(d2)
