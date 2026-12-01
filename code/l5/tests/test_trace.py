"""Parsing, cleaning, detect seeds, the sent frame, and the refinement loop on a fake model."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from l5.io import load_sheet
from l5.model import Adapter
from l5.state import load_state
from l5.trace import (clean_rooms, clean_segs, clean_walls, parse_boxes, parse_json, prompt_hashes, run_sheet,
                      seeds_from_reply)
from l5.trace.frames import SentFrame, crop_from_box
from l5.trace.prompts import PROMPT_DIR


def test_parse_json_fences_and_bracket_repair():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here: {"a": [1, 2]} trailing') == {"a": [1, 2]}
    broken = '{"columns": [{"id": 1, "polygon":[1050,1174],[1067,1174],[1067,1190]]}]}'
    assert parse_json(broken)["columns"][0]["polygon"][0] == [1050, 1174]
    with pytest.raises(ValueError):
        parse_json("no object")


def test_cleaning():
    ws = clean_walls([{"a": [0, 0], "b": [10, 0], "thickness_px": 5, "kind": "door"},
                      {"a": [0, 0], "b": [10, 0], "thickness_px": 0}, {"a": "x"}])
    assert ws == [{"a": [0.0, 0.0], "b": [10.0, 0.0], "thickness_px": 5.0, "kind": "wall"}]
    assert clean_segs([{"a": [1, 1], "b": [1, 1]}, {"a": [1, 1], "b": [2, 1]}]) == [{"a": [1.0, 1.0], "b": [2.0, 1.0]}]
    rs = clean_rooms([{"name": "OH", "polygon": [[0, 0], [1, 0], [1, 1]]}, {"name": 5, "outdoor": 1,
                      "polygon": [[0, 0], [1, 0], [1, 1]]}, {"polygon": [[0, 0], [1, 1]]}])
    assert [(r["name"], r["outdoor"]) for r in rs] == [("OH", False), ("5", True)]


def test_parse_boxes_grows_small_boxes():
    b = parse_boxes({"focus": [{"sign": "+", "box": [110, 50, 100, 200], "reason": "r"}] * 14})
    assert len(b) == 12 and b[0]["box"] == [85.0, 50.0, 125.0, 200.0]


def test_seeds_single_and_multi_plan():
    one = seeds_from_reply({"building_box": [10, 20, 110, 220], "rooms": [{"name": "K", "anchor": [50, 50]}],
                            "px_per_m": 50, "scale_basis": "doors"}, ds=0.5)
    assert len(one) == 1 and one[0].box_sheet == [20, 40, 220, 440] and one[0].px_per_m == 100
    assert one[0].labels == [{"name": "K", "anchor": [100.0, 100.0]}]
    two = seeds_from_reply({"plans": [{"building_box": [0, 0, 100, 100], "storey_name": "1. KRS"},
                                      {"building_box": [200, 0, 300, 100], "px_per_m": 40}],
                            "rooms": [{"name": "A", "anchor": [50, 50]}, {"name": "B", "anchor": [250, 50]}],
                            "px_per_m": 50, "scale_basis": "scale bar"}, ds=1.0)
    assert [s.plan_id for s in two] == ["p0", "p1"] and two[0].storey_name == "1. KRS"
    assert [l["name"] for l in two[0].labels] == ["A"] and [l["name"] for l in two[1].labels] == ["B"]
    assert two[0].px_per_m == 50 and two[1].px_per_m == 40 and two[0].scale_basis == "none"
    assert seeds_from_reply({"rooms": []}, 1.0) == [] and seeds_from_reply(None, 1.0) == []


def test_sent_frame_round_trip_and_cap():
    full = Image.new("L", (5000, 2000), 255)
    crop, fr = crop_from_box(full, [100, 100, 4900, 1900], 3000)
    assert fr.scale == pytest.approx(3000 / (fr.x1 - fr.x0)) and max(crop.size) == 3000
    p = [1234.0, 567.0]
    assert fr.to_sent(fr.to_sheet(p)) == pytest.approx(p)
    _, small = crop_from_box(Image.new("L", (800, 600)), [0, 0, 5, 5], 3000)
    assert (small.x0, small.y0, small.x1, small.y1, small.scale) == (0, 0, 800, 600, 1.0)


def test_prompts_are_the_stage0_text():
    assert set(prompt_hashes()) == {"detect", "trace", "focus", "fix"}
    assert "{SCALEHINT}" in (PROMPT_DIR / "trace.txt").read_text()


class ScriptedModel(Adapter):
    """Returns canned replies per stage; records the prompts it saw."""
    arm = "fake"

    def __init__(self, replies):
        super().__init__("fake-model", price_key="local", retry_sleep_s=0)
        self.replies, self.seen = replies, []
        self._client = object()

    def _send(self, client, prompt, images_b64, reasoning, max_output_tokens):
        stage = self._stage
        self.seen.append((stage, prompt))
        return self.replies[stage]

    def _parse(self, text):
        return text, {"input_tokens": 1, "output_tokens": 1}, "completed", None, None

    def call(self, prompt, images, reasoning, max_output_tokens, meta=None):
        self._stage = meta["stage"]
        return super().call(prompt, images, reasoning, max_output_tokens, meta)


def test_pipeline_on_a_synthetic_sheet(tmp_path):
    """A 400 x 300 sheet with one drawn wall; the fake model traces it too thin, focus flags it and fix
    returns the right band; the gate keeps the change; refine2 stops on no boxes."""
    arr = np.full((300, 400), 255, np.uint8)
    arr[145:155, 50:350] = 0
    img = tmp_path / "s.png"
    Image.fromarray(arr).save(img)
    replies = {
        "detect": json.dumps({"building_box": [0, 0, 2048, 1536], "rooms": [], "px_per_m": None, "scale_basis": "none"}),
        "trace": json.dumps({"walls": [{"a": [50, 150], "b": [350, 150], "thickness_px": 2, "kind": "wall"}],
                             "columns": [], "rooms": [{"name": "OH", "outdoor": False,
                                                       "polygon": [[50, 155], [350, 155], [350, 290], [50, 290]]}],
                             "doors": [], "windows": []}),
        "refine1_focus": json.dumps({"focus": [{"sign": "+", "box": [40, 130, 360, 170], "reason": "too thin"}]}),
        "refine1_fix": json.dumps({"walls": [{"a": [50, 150], "b": [350, 150], "thickness_px": 10, "kind": "wall"}]}),
        "refine2_focus": json.dumps({"focus": []}),
    }
    m = ScriptedModel(replies)
    s = run_sheet(img, "syn", tmp_path / "run", m, {"detect", "trace", "refine"})
    assert s["states"] == ["trace", "refine1", "refine2"]
    st1 = load_state(tmp_path / "run" / "state" / "syn" / "refine1.json")
    w = st1.plans[0].walls
    assert len(w) == 1 and w[0].thickness_px == 10 and w[0].id == "w0"
    rec = st1.plans[0].refinement["rounds"][0]
    assert rec["effect_gate_passed"] and rec["n_walls_replaced"] == 1
    st2 = load_state(tmp_path / "run" / "state" / "syn" / "refine2.json")
    assert st2.plans[0].refinement["stopped"] == "round 2: no focus boxes returned"
    assert st2.contract["model"] == "fake-model" and st2.contract["prompt_hashes"] == prompt_hashes()
    lab = np.asarray(Image.open(tmp_path / "run" / "pred" / "syn" / "refine2" / "pred_label.png"))
    s_c = 1024 / 400
    assert abs(int((lab == 1).sum()) - round(300 * s_c) * round(10 * s_c)) <= 2 * round(300 * s_c)
    assert [x[0] for x in m.seen] == ["detect", "trace", "refine1_focus", "refine1_fix", "refine2_focus"]
    fix_prompt = dict(m.seen)["refine1_fix"]
    assert "- a=(50,150) b=(350,150) t=2 wall" in fix_prompt
    # resume: a second run makes no call
    m2 = ScriptedModel({})
    run_sheet(img, "syn", tmp_path / "run", m2, {"detect", "trace", "refine"})
    assert m2.seen == []


def test_dry_cli(tmp_path):
    import cli
    img = tmp_path / "s.png"
    Image.new("RGB", (900, 600), (255, 255, 255)).save(img)
    man = tmp_path / "m.tsv"
    man.write_text(f"a\t{img}\n")
    assert cli.main(["dry", "--manifest", str(man), "--run", "d", "--runs-root", str(tmp_path / "runs")]) == 0
    d = tmp_path / "runs" / "d" / "dry" / "a"
    names = {p.name for p in d.iterdir()}
    assert {"detect_image.png", "detect_prompt.txt", "trace_image.png", "trace_prompt.txt", "focus_image.png",
            "focus_prompt.txt", "fix_image.png", "fix_prompt.txt", "pred_example"} <= names
    assert Image.open(d / "detect_image.png").size == (2048, 1365)
    assert json.loads((tmp_path / "runs" / "d" / "config.json").read_text())["prompt_hashes"] == prompt_hashes()
