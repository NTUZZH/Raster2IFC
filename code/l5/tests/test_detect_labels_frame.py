"""The detect frame of the room labels in a rebuild folder (2026-11-19).

l5.pipeline.detect_labels reads the frame of the stored detect reply from the reply itself (calls[-1].image_sizes);
a rebuild folder made by pipeline-from-state has no image sizes in its config, and the config fallback assumed the
2048 px default, which put the labels of a 1000 px reply at about 0.49 of their sheet position.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from l5.pipeline import detect_labels, reply_detect_long_side  # noqa: E402
from l5.trace import load_params  # noqa: E402


def _reply(n_long: int, size: tuple[int, int], anchor_sheet: tuple[float, float], calls: bool = True) -> dict:
    w, h = size
    ds = n_long / max(w, h)
    sent = [round(w * ds), round(h * ds)]
    out = {"parsed": {"building_box": [0, 0, sent[0], sent[1]],
                      "rooms": [{"name": "Hall", "anchor": [anchor_sheet[0] * ds, anchor_sheet[1] * ds]}]}}
    if calls:
        out["calls"] = [{"stage": "detect", "image_sizes": [sent]}]
    return out


def _sheet_of(tmp_path: Path, w: int, h: int):
    from PIL import Image
    from l5.io import load_sheet
    p = tmp_path / "sheet.png"
    Image.new("L", (w, h), 255).save(p)
    return load_sheet(p)


def test_a_1000_px_reply_in_a_rebuild_folder_is_read_in_its_own_frame(tmp_path):
    sh = _sheet_of(tmp_path, 4961, 3508)
    run = tmp_path / "rebuild"                         # a pipeline-from-state folder: no image_sizes in the config
    (run / "raw" / "k").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"pipeline_from_state": {"source_run": "src"}}))
    (run / "raw" / "k" / "detect.json").write_text(json.dumps(_reply(1000, sh.size, (997.0, 1503.0))))
    lab = detect_labels(run, "k", sh, load_params())["p0"]
    assert lab[0]["anchor"] == pytest.approx([997.0, 1503.0], abs=1e-6)


def test_a_reply_without_image_sizes_falls_back_to_the_run_config(tmp_path):
    sh = _sheet_of(tmp_path, 4961, 3508)
    for cfg, n in (({"image_sizes": {"api_max_long_side": 1000}}, 1000), ({}, 2048)):
        run = tmp_path / f"run{n}"
        (run / "raw" / "k").mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(cfg))
        (run / "raw" / "k" / "detect.json").write_text(json.dumps(_reply(n, sh.size, (997.0, 1503.0), calls=False)))
        lab = detect_labels(run, "k", sh, load_params())["p0"]
        assert lab[0]["anchor"] == pytest.approx([997.0, 1503.0], abs=1e-6)


def test_a_2048_px_reply_reads_the_same_with_or_without_its_image_sizes(tmp_path):
    sh = _sheet_of(tmp_path, 4961, 3508)
    run = tmp_path / "run"
    (run / "raw" / "a").mkdir(parents=True)
    (run / "raw" / "b").mkdir(parents=True)
    (run / "raw" / "a" / "detect.json").write_text(json.dumps(_reply(2048, sh.size, (1024.6, 1460.7))))
    (run / "raw" / "b" / "detect.json").write_text(json.dumps(_reply(2048, sh.size, (1024.6, 1460.7), calls=False)))
    a = detect_labels(run, "a", sh, load_params())["p0"][0]["anchor"]
    b = detect_labels(run, "b", sh, load_params())["p0"][0]["anchor"]
    assert a == b


def test_reply_detect_long_side():
    assert reply_detect_long_side({"calls": [{"image_sizes": [[1000, 707]]}]}) == 1000
    assert reply_detect_long_side({"calls": [{"image_sizes": [[1448, 2048]]}, {"image_sizes": [[2048, 1448]]}]}) == 2048
    assert reply_detect_long_side({"calls": []}) is None and reply_detect_long_side({}) is None
    assert reply_detect_long_side({"calls": [{"image_sizes": []}]}) is None


STORED = Path(__file__).resolve().parents[3] / "runs" / "r9_d2a100_deepseek"


@pytest.mark.skipif(not (STORED / "raw").is_dir(), reason="stored DeepSeek run absent")
def test_the_stored_deepseek_reply_reads_the_same_in_the_source_and_in_a_rebuild_folder(tmp_path):
    from l5.io import load_sheet
    key = "auckland_digitalhub_s1_tier1_300_clean"
    st = json.loads((STORED / "state" / key / "refine2.json").read_text())
    sh = load_sheet(st["sheet"]["path"])
    run = tmp_path / "rebuild"
    (run / "raw" / key).mkdir(parents=True)
    (run / "raw" / key / "detect.json").symlink_to(STORED / "raw" / key / "detect.json")
    assert detect_labels(run, key, sh, load_params()) == detect_labels(STORED, key, sh, load_params())
