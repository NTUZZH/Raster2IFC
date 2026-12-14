"""The fine-tuning data path (code/l5/finetune): ZIP entries read by byte ranges with the CRC-32 check, the
record derivation from a CubiCasa5K-style model.svg, and the conversation builder."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

FT = Path(__file__).resolve().parents[1] / "finetune"
sys.path.insert(0, str(FT))

import build_dataset  # noqa: E402
import make_records  # noqa: E402
from cubicasa_svg import official_label, parse_svg  # noqa: E402
from images import sent_image  # noqa: E402
from zipranges import central_directory, fetch_entry, file_reader  # noqa: E402

from l5.trace.parse import parse_json  # noqa: E402
from l5.trace.prompts import load_params  # noqa: E402


# ------------------------------------------------------------------ ZIP entries by range
def _zip(path: Path, force_zip64: bool = False) -> dict:
    files = {"cubicasa5k/a/1/model.svg": b"<svg>" + b"x" * 5000 + b"</svg>",
             "cubicasa5k/a/1/F1_scaled.png": bytes(range(256)) * 40,
             "cubicasa5k/train.txt": b"/a/1/\n"}
    with zipfile.ZipFile(path, "w") as z:
        for i, (n, b) in enumerate(files.items()):
            info = zipfile.ZipInfo(n)
            info.compress_type = zipfile.ZIP_STORED if i == 1 else zipfile.ZIP_DEFLATED
            with z.open(info, "w", force_zip64=force_zip64) as f:
                f.write(b)
    return files


@pytest.mark.parametrize("z64", [False, True])
def test_zip_entries_by_range(tmp_path, z64):
    p = tmp_path / "a.zip"
    files = _zip(p, z64)
    read = file_reader(str(p))
    entries = {e.name: e for e in central_directory(read, p.stat().st_size)}
    assert set(entries) == set(files)
    for n, b in files.items():
        assert fetch_entry(read, entries[n]) == b
    assert entries["cubicasa5k/a/1/F1_scaled.png"].method == 0
    assert entries["cubicasa5k/a/1/model.svg"].method == 8


def test_zip_crc_mismatch_is_refused(tmp_path):
    p = tmp_path / "a.zip"
    files = _zip(p)
    read = file_reader(str(p))
    entries = {e.name: e for e in central_directory(read, p.stat().st_size)}
    e = entries["cubicasa5k/a/1/F1_scaled.png"]          # stored: a flipped byte reaches the CRC check
    raw = bytearray(p.read_bytes())
    start = e.offset + 30 + len(e.name) + int.from_bytes(raw[e.offset + 28:e.offset + 30], "little")
    raw[start + 100] ^= 0xFF
    bad = tmp_path / "bad.zip"
    bad.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CRC-32"):
        fetch_entry(file_reader(str(bad)), e)
    e2 = entries["cubicasa5k/a/1/model.svg"]
    wrong = type(e2)(**{**e2.__dict__, "crc": e2.crc ^ 1})
    with pytest.raises(ValueError, match="CRC-32"):
        fetch_entry(read, wrong)


# ------------------------------------------------------------------ record derivation
SVG = """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">
<g id="Model"><g class="Floor"><g id="Floor-1" class="Floorplan Floor-1" transform="matrix(1,0,0,1,0,0)">
<g id="s1" class="Space Bedroom"><polygon points="60,60 240,60 240,190 60,190 "/>
  <g transform="matrix(1,0,0,1,60,60)" class="Dimension"><g transform="matrix(1,0,0,1,50,40)" class="SpaceDimensionsLabel">
  <g id="NameLabel" class="TextLabel NameLabel" style="display: none;"><text x="0" y="0em">MH</text></g></g></g></g>
<g id="s2" class="Space Outdoor"><polygon points="250,60 340,60 340,190 250,190 "/>
  <g transform="matrix(1,0,0,1,250,60)" class="Dimension"><g transform="matrix(1,0,0,1,20,40)" class="SpaceDimensionsLabel">
  <g id="NameLabel" class="TextLabel NameLabel" style="display: none;"><text x="0" y="0em">PARVEKE</text></g></g></g></g>
<g id="s3" class="Space Undefined"><polygon points="60,200 240,200 240,240 60,240 "/>
  <g transform="matrix(1,0,0,1,60,200)" class="Dimension"><g transform="matrix(1,0,0,1,10,10)" class="SpaceDimensionsLabel">
  <g id="NameLabel" class="TextLabel NameLabel" style="display: none;"><text x="0" y="0em">UNDEFINED</text></g></g></g></g>
<g id="Wall" class="Wall External"><polygon points="50,50 250,50 250,60 50,60 "/></g>
<g id="Wall" class="Wall"><polygon points="240,60 250,60 250,200 240,200 "/></g>
<g id="Wall" class="Wall"><polygon points="50,190 240,190 240,200 50,200 "/></g>
<g id="Railing" class="Railing"><polygon points="340,60 344,60 344,190 340,190 "/></g>
<g id="Door" class="Door Swing Beside"><polygon points="100,50 140,50 140,60 100,60 "/></g>
<g id="Window" class="Window Regular"><polygon points="240,100 250,100 250,150 240,150 "/></g>
</g></g></g></svg>
"""


@pytest.fixture
def synth_plan(tmp_path):
    folder = tmp_path / "data" / "high_quality" / "77"
    folder.mkdir(parents=True)
    (folder / "model.svg").write_text(SVG)
    im = Image.new("RGBA", (400, 300), (255, 255, 255, 255))
    a = np.asarray(im).copy()
    a[50:60, 50:250, :3] = 0
    Image.fromarray(a).save(folder / "F1_scaled.png")
    return tmp_path / "data", "/high_quality/77/"


def test_svg_reading(synth_plan):
    root, pid = synth_plan
    p = parse_svg(str(root / pid.strip("/") / "model.svg"))
    assert [w["type"] for w in p["walls"]] == ["wall", "wall", "wall", "railing"]
    assert [o["type"] for o in p["openings"]] == ["door", "window"]
    assert [s["label"] for s in p["spaces"]] == ["MH", "PARVEKE", "UNDEFINED"]
    assert p["spaces"][0]["label_anchor"] == [110.0, 100.0]
    assert [s["class_index"] for s in p["spaces"]] == [5, 1, 11]


def test_record_derivation(synth_plan):
    root, pid = synth_plan
    params = load_params()
    rec = make_records.make_record(root, pid, params, box_jitter=0.0)
    det = json.loads(rec["detect"]["reply"])
    ds = 1000 / 400
    assert det["scale_basis"] == "doors" and det["px_per_m"] == pytest.approx(round(40 * ds / 0.85, 1))
    assert [r["name"] for r in det["rooms"]] == ["MH", "PARVEKE"]          # UNDEFINED is not a printed label
    assert det["building_box"] == [round(50 * ds), round(50 * ds), round(344 * ds), round(240 * ds)]
    tr = parse_json(rec["trace"]["reply"])
    assert set(tr) == {"walls", "columns", "rooms", "doors", "windows"} and tr["columns"] == []
    sc = rec["trace"]["frame_scale"]
    x0, y0 = rec["trace"]["image"]["crop"][:2]
    to = lambda x, y: [round((x - x0) * sc), round((y - y0) * sc)]  # noqa: E731
    top = [w for w in tr["walls"] if w["a"][1] == w["b"][1] == to(0, 55)[1]]
    assert sorted((w["a"][0], w["b"][0]) for w in top) == [(to(50, 0)[0], to(100, 0)[0]), (to(140, 0)[0], to(250, 0)[0])]
    assert all(w["thickness_px"] == round(10 * sc) for w in top)
    side = [w for w in tr["walls"] if w["a"][0] == w["b"][0] == to(245, 0)[0]]
    assert len(side) == 2                                                    # cut by the window
    assert [w["kind"] for w in tr["walls"]].count("railing") == 1
    assert tr["doors"] == [{"id": 1, "a": to(100, 55), "b": to(140, 55)}]
    assert tr["windows"] == [{"id": 1, "a": to(245, 100), "b": to(245, 150)}]
    rooms = {r["name"]: r for r in tr["rooms"]}
    assert set(rooms) == {"MH", "PARVEKE", None}
    assert rooms["PARVEKE"]["outdoor"] is True and rooms["MH"]["outdoor"] is False
    assert len(rooms["MH"]["polygon"]) == 4
    assert "It is %d x %d pixels" % tuple(rec["trace"]["image"]["resize"]) in rec["trace"]["prompt"]
    assert '"MH" at (' in rec["trace"]["prompt"]                             # room-label sentence from detect
    assert "pixels per metre" in rec["trace"]["prompt"]


def test_record_round_trip(synth_plan):
    root, pid = synth_plan
    params = load_params()
    rec = make_records.make_record(root, pid, params, box_jitter=0.0)
    gt = official_label(parse_svg(str(root / pid.strip("/") / "model.svg")), rec["size"])
    acc = {}
    per = make_records.iou_accumulate(make_records.roundtrip_label(rec, params), gt, acc)
    assert per["boundary"] > 0.85 and per["door"] > 0.8 and per["window"] > 0.8 and per["room"] > 0.95


# ------------------------------------------------------------------ dataset
def test_dataset_builder(synth_plan, tmp_path):
    root, pid = synth_plan
    rec = make_records.make_record(root, pid, load_params(), box_jitter=0.0)
    conv = build_dataset.conversation(rec, "trace")
    assert conv["id"] == "high_quality_77:trace" and conv["task"] == "trace"
    user, asst = conv["messages"]
    assert user["role"] == "user" and user["content"][0] == {"type": "image"}
    assert user["content"][1]["text"] == rec["trace"]["prompt"]
    assert asst["role"] == "assistant" and asst["content"][0]["text"] == rec["trace"]["reply"]
    im = sent_image(conv["image"])
    assert im.size == (1000, 1000) and im.mode == "RGB"
    w, h = rec["trace"]["image"]["resize"]
    a = np.asarray(im)
    assert (a[h:, :] == 255).all() and (a[:, w:] == 255).all()              # white square padding
    det = sent_image(build_dataset.conversation(rec, "detect")["image"])
    assert det.size == (1000, 1000)
    tr, va = build_dataset.split_ids(["/a/1/", "/a/2/", "/a/3/"], 1)
    assert va == ["/a/1/"] and tr == ["/a/2/", "/a/3/"]
    build_dataset.check_disjoint(["/a/2/"], ["/a/1/", "/a/2/"], {"a_9"})
    with pytest.raises(AssertionError):
        build_dataset.check_disjoint(["/a/2/"], ["/a/1/", "/a/2/"], {"a_2"})
    with pytest.raises(AssertionError):
        build_dataset.check_disjoint(["/a/5/"], ["/a/1/", "/a/2/"], set())


# ------------------------------------------------------------------ whole training split
import fetch_train_entries  # noqa: E402
try:                                    # a configuration check script of the study (not in this release)
    from config_diff import diff as config_diff, flatten, mask_argv  # noqa: E402
except ImportError:
    config_diff = flatten = mask_argv = None


def test_rest_ids_cover_the_split():
    train = ["/a/3/", "/a/1/", "/b/2/", "/a/2/"]
    have = ["/a/2/", "/b/2/"]
    rest = fetch_train_entries.rest_ids(train, have)
    assert rest == ["/a/1/", "/a/3/"]                                        # sorted, none of the fetched ids
    assert set(rest) | set(have) == set(train) and not set(rest) & set(have)
    with pytest.raises(AssertionError):
        fetch_train_entries.rest_ids(train, ["/c/9/"])                       # a fetched id outside train.txt


def test_missing_files(tmp_path):
    for rel, files in (("a/1", ("model.svg", "F1_scaled.png")), ("a/2", ("model.svg",))):
        (tmp_path / rel).mkdir(parents=True)
        for f in files:
            (tmp_path / rel / f).write_bytes(b"x")
    assert fetch_train_entries.missing_files(tmp_path, ["/a/1/", "/a/2/", "/a/3/"]) == ["/a/2/", "/a/3/"]


def _archive(path: Path, plans: list[str]) -> dict:
    files = {}
    for p in plans:
        files[f"cubicasa5k/{p}/model.svg"] = (f"<svg>{p}</svg>" * 50).encode()
        files[f"cubicasa5k/{p}/F1_original.png"] = bytes(range(256)) * 9
        files[f"cubicasa5k/{p}/F1_scaled.png"] = bytes(range(256)) * 7 + p.encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
    return files


def _fetch_args(tmp_path, have_dir, out, meta, floor=0.0):
    lists = tmp_path / "lists"
    lists.mkdir(exist_ok=True)
    (lists / "train.txt").write_text("/a/1/\n/a/2/\n/a/3/\n/b/4/\n")
    (lists / "test.txt").write_text("/t/9/\n")
    (lists / "val.txt").write_text("/v/8/\n")
    (lists / "sample_ids.txt").write_text("/a/2/\n")
    (lists / "split.json").write_text(json.dumps({"scanned_plans": {"development_tuning": ["t_9"]}}))
    return ["fetch", "--train-list", str(lists / "train.txt"), "--test-list", str(lists / "test.txt"),
            "--val-list", str(lists / "val.txt"), "--split-ids", str(lists / "split.json"),
            "--rest-after", str(lists / "sample_ids.txt"), "--have-dir", str(have_dir), "--out", str(out),
            "--meta", str(meta), "--threads", "2", "--floor-gb", str(floor), "--checkpoint", "2"]


@pytest.fixture
def local_archive(tmp_path, monkeypatch):
    zp = tmp_path / "c.zip"
    files = _archive(zp, ["a/1", "a/2", "a/3", "b/4", "t/9"])
    monkeypatch.setattr(fetch_train_entries, "SIZE", zp.stat().st_size)
    monkeypatch.setattr(fetch_train_entries, "archive_size_http", lambda url: zp.stat().st_size)
    monkeypatch.setattr(fetch_train_entries, "http_reader", lambda url: file_reader(str(zp)))
    have = tmp_path / "have"
    for f in ("model.svg", "F1_scaled.png"):
        (have / "a" / "2").mkdir(parents=True, exist_ok=True)
        (have / "a" / "2" / f).write_bytes(files[f"cubicasa5k/a/2/{f}"])
    return files, have


def test_rest_fetch_writes_checked_files(tmp_path, monkeypatch, local_archive):
    files, have = local_archive
    out, meta = tmp_path / "rest", tmp_path / "meta"
    monkeypatch.setattr(sys, "argv", _fetch_args(tmp_path, have, out, meta))
    assert fetch_train_entries.main() == 0
    assert (meta / "rest_ids.txt").read_text().split() == ["/a/1/", "/a/3/", "/b/4/"]
    for p in ("a/1", "a/3", "b/4"):
        for f in ("model.svg", "F1_scaled.png"):
            assert (out / p / f).read_bytes() == files[f"cubicasa5k/{p}/{f}"]
        assert not (out / p / "F1_original.png").exists()
    assert not (out / "a" / "2").exists() and not (out / "t").exists()
    log = json.loads((meta / "fetch_log.json").read_text())
    assert log["complete"] and log["selection"] == "rest" and log["ok_total"] == 6 and not log["stopped_at_floor"]
    assert not list(out.rglob("*.part"))


def test_rest_fetch_stops_at_the_disk_floor_and_resumes(tmp_path, monkeypatch, local_archive):
    files, have = local_archive
    out, meta = tmp_path / "rest", tmp_path / "meta"
    monkeypatch.setattr(sys, "argv", _fetch_args(tmp_path, have, out, meta, floor=10.0))
    calls = {"n": 0}

    def free(path):           # plenty for the start check, then below the 10 GB floor after two writes
        calls["n"] += 1
        return int(1e12) if calls["n"] <= 3 else int(5e9)
    monkeypatch.setattr(fetch_train_entries, "free_bytes", free)
    monkeypatch.setattr(sys, "argv", _fetch_args(tmp_path, have, out, meta, floor=10.0) + ["--threads", "1"])
    assert fetch_train_entries.main() == 3
    log = json.loads((meta / "fetch_log.json").read_text())
    written = [p for p in out.rglob("*") if p.is_file()]
    assert log["stopped_at_floor"] and log["ok_total"] == len(written) < 6
    monkeypatch.setattr(fetch_train_entries, "free_bytes", lambda path: int(1e12))
    assert fetch_train_entries.main() == 0                                   # resume: the rest only
    log = json.loads((meta / "fetch_log.json").read_text())
    assert log["complete"] and log["ok_total"] == 6 and log["already_present"] == len(written)
    for p in ("a/1", "a/3", "b/4"):
        assert (out / p / "F1_scaled.png").read_bytes() == files[f"cubicasa5k/{p}/F1_scaled.png"]


def test_rest_fetch_refuses_an_incomplete_stored_sample(tmp_path, monkeypatch, local_archive):
    files, have = local_archive
    (have / "a" / "2" / "model.svg").unlink()
    monkeypatch.setattr(sys, "argv", _fetch_args(tmp_path, have, tmp_path / "rest", tmp_path / "meta"))
    with pytest.raises(AssertionError, match="lack files"):
        fetch_train_entries.main()


def test_union_and_disjointness_asserts():
    test = ["/colorful/11397/", "/high_quality/5/"]
    build_dataset.check_eval_disjoint(["colorful_11397"], test, ["/a/1/", "/a/2/"])
    with pytest.raises(AssertionError, match="outside test.txt"):
        build_dataset.check_eval_disjoint(["colorful_11397", "a_1"], test, ["/a/2/"])
    with pytest.raises(AssertionError, match="in the selection"):
        build_dataset.check_eval_disjoint(["colorful_11397"], test, ["/colorful/11397/"])
    build_dataset.check_superset(["/a/1/"], ["/a/1/", "/a/2/"])
    with pytest.raises(AssertionError, match="not in the new training set"):
        build_dataset.check_superset(["/a/1/", "/a/9/"], ["/a/1/", "/a/2/"])


def test_union_dataset_build(synth_plan, tmp_path, monkeypatch):
    """Two id lists and two record files: the first list's head stays the validation slice, val.jsonl is checked
    by SHA-256, the stored training plans must be inside the new training set."""
    root, pid = synth_plan
    params = load_params()
    base = make_records.make_record(root, pid, params, box_jitter=0.0)
    recs = {p: {**base, "plan_id": p, "key": p.strip("/").replace("/", "_")} for p in ("/a/1/", "/a/2/", "/a/3/")}
    d = tmp_path / "ds"
    d.mkdir()
    (d / "r1.jsonl").write_text("".join(json.dumps(recs[p]) + "\n" for p in ("/a/1/", "/a/2/")))
    (d / "r2.jsonl").write_text(json.dumps(recs["/a/3/"]) + "\n")
    (d / "ids1.txt").write_text("/a/1/\n/a/2/\n")
    (d / "ids2.txt").write_text("/a/3/\n")
    (d / "train.txt").write_text("/a/1/\n/a/2/\n/a/3/\n")
    (d / "test.txt").write_text("/t/9/\n")
    (d / "val.txt").write_text("/v/8/\n")
    (d / "split.json").write_text(json.dumps({"scanned_plans": {"development_tuning": []}}))
    (d / "man.tsv").write_text("plan_id\timage\nt_9\tx.png\n")
    (d / "stored_train.jsonl").write_text(json.dumps({"plan_id": "/a/2/"}) + "\n")
    common = ["build", "--records", str(d / "r1.jsonl"), "--records", str(d / "r2.jsonl"), "--ids", str(d / "ids1.txt"),
              "--ids", str(d / "ids2.txt"), "--train-list", str(d / "train.txt"), "--test-list", str(d / "test.txt"),
              "--val-list", str(d / "val.txt"), "--split-ids", str(d / "split.json"), "--n-val", "1",
              "--eval-manifest", str(d / "man.tsv"), "--stored-train", str(d / "stored_train.jsonl")]
    monkeypatch.setattr(sys, "argv", common + ["--out", str(d / "o1")])
    assert build_dataset.main() == 0
    tr = [json.loads(l) for l in open(d / "o1" / "train.jsonl")]
    va = [json.loads(l) for l in open(d / "o1" / "val.jsonl")]
    assert {r["plan_id"] for r in va} == {"/a/1/"} and {r["plan_id"] for r in tr} == {"/a/2/", "/a/3/"}
    assert len(tr) == 4 and len(va) == 2                                      # trace and detect per plan
    sha = build_dataset.sha256(d / "o1" / "val.jsonl")
    monkeypatch.setattr(sys, "argv", common + ["--out", str(d / "o2"), "--val-sha256", sha])
    assert build_dataset.main() == 0
    assert json.loads((d / "o2" / "dataset_stats.json").read_text())["val_sha256"] == sha
    monkeypatch.setattr(sys, "argv", common + ["--out", str(d / "o3"), "--val-sha256", "0" * 64])
    with pytest.raises(AssertionError, match="SHA-256"):
        build_dataset.main()
    (d / "stored_train.jsonl").write_text(json.dumps({"plan_id": "/a/1/"}) + "\n")   # a validation plan
    monkeypatch.setattr(sys, "argv", common + ["--out", str(d / "o4")])
    with pytest.raises(AssertionError, match="not in the new training set"):
        build_dataset.main()
    (d / "ids2.txt").write_text("/a/2/\n")                                   # the same id twice
    monkeypatch.setattr(sys, "argv", common + ["--out", str(d / "o5")])
    with pytest.raises(AssertionError, match="twice"):
        build_dataset.main()


# ------------------------------------------------------------------ configuration diffs of the launchers
def test_config_diff_allow_report_and_argv():
    ref = {"rank": 32, "train": "a.jsonl", "lengths": {"kept": 1899, "val_tokens": 311969},
           "argv": ["cli.py", "run", "--run", "r7", "--model", "m", "--workers", "2"], "package_commit": "c1"}
    new = {"rank": 32, "train": "b.jsonl", "lengths": {"kept": 8298, "val_tokens": 311969},
           "argv": ["cli.py", "run", "--run", "r11", "--model", "m2", "--workers", "2"], "package_commit": "c2"}
    assert flatten(ref)["lengths.kept"] == 1899
    assert mask_argv(ref["argv"], {"--run", "--model"}) == mask_argv(new["argv"], {"--run", "--model"})
    res = config_diff(ref, new, {"train", "lengths.k*"}, {"package_commit"}, {"--run", "--model"})
    assert not res["fatal"] and [k for k, *_ in res["reported"]] == ["package_commit"]
    assert sorted(k for k, *_ in res["allowed"]) == ["lengths.kept", "train"]
    new2 = {**new, "rank": 16, "lengths": {"kept": 8298, "val_tokens": 1}, "extra": None}
    new2["argv"] = new["argv"][:-1] + ["3"]
    res = config_diff(ref, new2, {"train", "lengths.k*"}, {"package_commit"}, {"--run", "--model"})
    assert sorted(k for k, *_ in res["fatal"]) == ["argv", "extra", "lengths.val_tokens", "rank"]


def test_eval_config_resolution_writes_nothing(tmp_path):
    """The resolved configuration of a local-arm run carries the run's fields and creates no run folder."""
    import eval_config_check
    runs = tmp_path / "runs"
    cfg = eval_config_check.resolve(["run", "--manifest", str(tmp_path / "m.tsv"), "--run", "rx_probe", "--mode", "scan",
                                     "--arm", "local", "--base-url", "http://127.0.0.1:9/v1", "--model", "q-ft",
                                     "--local-thinking", "off", "--context-len", "32768", "--max-long-side", "1000",
                                     "--pad-square", "--workers", "2", "--cap", "1", "--runs-root", str(runs)])
    assert not runs.exists()
    assert cfg["run"] == "rx_probe" and cfg["model"] == "q-ft" and cfg["mode"] == "scan"
    assert cfg["local_options"] == {"max_long_side": 1000, "send_reasoning": False, "enable_thinking": False,
                                    "context_len": 32768, "pad_square": True}
    for k in ("prompt_hashes", "guard_params_sha1", "params_sha1", "package_commit", "versions", "argv", "written"):
        assert k in cfg


# ------------------------------------------------------------------ rendered drafting sheets (mixed adapter)
try:                                    # the builder of a mixed training set of the study (not in this release)
    import build_mix_dataset  # noqa: E402
except ImportError:
    build_mix_dataset = None
import make_records_rendered as MRR  # noqa: E402


def _rendered_sheet(root: Path, tier: str = "tier1", door_len: float = 85.0) -> dict:
    """A small rendered-style sheet: sheet.png, map.json (one printed room label, a scale bar on tier1) and gt/."""
    from l5.raster import render_canvas
    from l5.state import Crop, Opening, Plan, Room, Scale, State, Wall, save_state
    d = root / "bld_a" / "storey_0" / tier / "200" / "clean"
    (d / "gt").mkdir(parents=True)
    W, H = 1600, 1100
    a = np.full((H, W), 255, np.uint8)
    a[300:310, 400:1000] = 0
    Image.fromarray(a, "L").save(d / "sheet.png")
    ppm = 100.0
    walls = [Wall("w0", [400.0, 305.0], [1000.0, 305.0], 10.0, thickness_source="ground_truth"),
             Wall("w1", [995.0, 305.0], [995.0, 800.0], 10.0, thickness_source="ground_truth"),
             Wall("w2", [400.0, 800.0], [1000.0, 800.0], 10.0, thickness_source="ground_truth"),
             Wall("w3", [405.0, 305.0], [405.0, 800.0], 10.0, thickness_source="ground_truth")]
    doors = [Opening("d0", [500.0, 305.0], [500.0 + door_len, 305.0], host_wall="w0")]
    wins = [Opening("n0", [995.0, 400.0], [995.0, 550.0], host_wall="w1")]
    rooms = [Room("r0", "LIVING" if tier == "tier1" else None, False,
                  [[410.0, 310.0], [990.0, 310.0], [990.0, 795.0], [410.0, 795.0]], globalid="G1")]
    plan = Plan("p0", [400.0, 300.0, 1000.0, 805.0], None, Scale(ppm, "ground_truth", "high", "1:200"),
                Crop(400.0, 300.0, 1000.0, 805.0, 1.0, [600, 505]), walls=walls, doors=doors, windows=wins, rooms=rooms)
    st = State(sheet={"path": str(d / "sheet.png"), "size_px": [W, H], "dpi": 300, "sha1": "x"}, plans=[plan],
               contract={"model": "none", "prompt_hashes": {}, "reasoning": {}, "canvas_version": "canvas-1024-v1",
                         "pipeline_version": "l5-0.1.0", "source": "ground_truth"})
    save_state(st, d / "gt" / "state.json")
    Image.fromarray(render_canvas(st.plans, [W, H])[0]).save(d / "gt" / "label.png")
    prims = [{"kind": "room_name", "globalid": "G1", "text": "LIVING | 12.0 m²", "anchor_px": [700.0, 550.0]}] \
        if tier == "tier1" else []
    if tier == "tier1":
        prims.append({"kind": "scale_bar", "points_px": [[100, 1000], [300, 1000]]})
    (d / "map.json").write_text(json.dumps({"primitives": prims}))
    return {"plan_id": f"bld_a_s0_{tier}_200_clean", "split": "train", "building": "bld_a", "storey": "0",
            "tier": tier, "scale": "200", "noise": "clean", "image": str(d / "sheet.png"), "gt_dir": str(d / "gt")}


def test_rendered_record_detect_and_trace(tmp_path):
    row = _rendered_sheet(tmp_path, "tier1")
    rec = MRR.make_record(row, load_params(), tmp_path / "img", box_jitter=0.0)
    ds = 1000 / 1600
    det = json.loads(rec["detect"]["reply"])
    assert det["scale_basis"] == "scalebar" and det["px_per_m"] == pytest.approx(round(100.0 * ds, 1))
    assert det["rooms"] == [{"name": "LIVING", "anchor": [round(700 * ds), round(550 * ds)]}]
    assert det["building_box"] == [round(400 * ds), round(300 * ds), round(1000 * ds), round(805 * ds)]
    tr = parse_json(rec["trace"]["reply"])
    sc = rec["trace"]["frame_scale"]
    x0, y0 = rec["trace"]["frame"][:2]
    top = [w for w in tr["walls"] if w["a"][1] == w["b"][1] == round((305 - y0) * sc)]
    assert len(top) == 2                                                      # cut at the door
    assert len([w for w in tr["walls"] if w["a"][0] == w["b"][0] == round((995 - x0) * sc)]) == 2   # cut at the window
    assert [r["name"] for r in tr["rooms"]] == ["LIVING"] and tr["rooms"][0]["outdoor"] is False
    assert len(tr["doors"]) == 1 and len(tr["windows"]) == 1 and tr["columns"] == []
    # the images are the pipeline's sent images: the training image spec re-creates them on the 1,000 px square
    for task in ("detect", "trace"):
        spec = rec[task]["image"]
        assert Path(spec["path"]).exists() and spec["crop"] is None
        im = sent_image(spec)
        assert im.size == (1000, 1000)
        assert Image.open(spec["path"]).size == tuple(spec["resize"])
    assert '"LIVING" at (' in rec["trace"]["prompt"]


def test_rendered_record_without_scale_bar_uses_doors(tmp_path):
    row = _rendered_sheet(tmp_path, "tier0", door_len=90.0)
    rec = MRR.make_record(row, load_params(), None, box_jitter=0.0)
    det = json.loads(rec["detect"]["reply"])
    assert det["scale_basis"] == "doors" and det["px_per_m"] == pytest.approx(round(90.0 * 1000 / 1600 / 0.85, 1))
    assert det["rooms"] == []
    assert [r["name"] for r in parse_json(rec["trace"]["reply"])["rooms"]] == [None]
    assert "path" not in rec["detect"]["image"]


def test_rendered_round_trip_and_variants(tmp_path):
    row = _rendered_sheet(tmp_path, "tier1")
    rec = MRR.make_record(row, load_params(), tmp_path / "img", box_jitter=0.0)
    lab = np.asarray(Image.open(Path(row["gt_dir"]) / "label.png"))
    from l5.state import load_state
    gpl = load_state(Path(row["gt_dir"]) / "state.json").plans[0]
    exact = make_records.iou_accumulate(MRR.roundtrip_label(rec, gpl, split=False, integer=False), lab, {})
    assert all(v == pytest.approx(1.0) for v in exact.values())
    per = make_records.iou_accumulate(MRR.roundtrip_label(rec), lab, {})
    assert per["boundary"] > 0.85 and per["room"] > 0.95


def test_mix_disjointness_checks():
    recs = [{"plan_id": "a_s0_tier0_200_clean", "building": "a", "split": "train"},
            {"plan_id": "b_s0_tier0_200_clean", "building": "b", "split": "val"}]
    ev = build_mix_dataset.check_rendered(recs, {"test": {"x"}, "dev": {"y"}}, {"z_s0"})
    assert ev["buildings_train"] == 1 and ev["buildings_val"] == 1
    with pytest.raises(AssertionError, match="forbidden"):
        build_mix_dataset.check_rendered(recs, {"test": {"a"}}, set())
    with pytest.raises(AssertionError, match="both the training and the validation"):
        build_mix_dataset.check_rendered(recs + [{"plan_id": "a_s1", "building": "a", "split": "val"}], {}, set())
    with pytest.raises(AssertionError, match="evaluation plan ids"):
        build_mix_dataset.check_rendered(recs, {}, {"a_s0_tier0_200_clean"})


def test_mix_forbidden_sources_are_read():
    forbidden, pids = build_mix_dataset.forbidden_ids()
    assert {"bs_duplex", "gni_student_building"} <= forbidden["development buildings"]
    assert forbidden["independent set"] and forbidden["holdout group"] and forbidden["rendered test set and its excluded buildings"]
    assert len(pids) > 400


# ------------------------------------------------------------------ decoding convention of the evaluation chains
import os  # noqa: E402
import subprocess  # noqa: E402

CHAINS = Path(__file__).resolve().parents[3] / "runs" / "finetune"


def _decoding(tmp_path, file_text=None, variable=None, chain="chain_full4150.sh"):
    """Run a chain with the decoding-only hook; returns (exit code, the DECODING fields, the chain log)."""
    env = {k: v for k, v in os.environ.items() if k != "LOCAL_TEMPERATURE"}
    dec = tmp_path / "local_decoding.env"
    if file_text is not None:
        dec.write_text(file_text)
    env.update(CHAIN_DECODING_ONLY="1", CHAIN_DECODING_FILE=str(dec), CHAIN_LOG=str(tmp_path / "chain.log"),
               CHAIN_LOGS=str(tmp_path), CHAIN_PIDFILE=str(tmp_path / "chain.pid"))
    if variable is not None:
        env["LOCAL_TEMPERATURE"] = variable
    r = subprocess.run(["bash", str(CHAINS / chain)], env=env, capture_output=True, text=True, timeout=60)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("DECODING ")), "")
    fields = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x and not x.startswith("source"))
    log = (tmp_path / "chain.log").read_text() if (tmp_path / "chain.log").exists() else ""
    return r.returncode, fields, line, log


def test_chain_decoding_variable_wins_over_file(tmp_path):
    rc, f, line, _ = _decoding(tmp_path, "LOCAL_TEMPERATURE=\n", variable="0")
    assert rc == 0 and f["temperature"] == "0" and f["suffix"] == "_greedy"
    assert "the variable LOCAL_TEMPERATURE" in line
    assert f["runs"] == "r11_d2b100_local_ftfull_greedy,r11_d2a100_local_ftfull_greedy,r11_x1_local_ftfull_greedy"
    assert f["allow"].endswith(",local_options.temperature") and f["drop"] == "--local-temperature"
    assert f["argv_tail"] == "--local-temperature"         # followed by the value 0 (split off by the field parse)
    rc, f, line, _ = _decoding(tmp_path, "LOCAL_TEMPERATURE=0\n", variable="")    # given but empty: stored sampling
    assert rc == 0 and f["temperature"] == "none" and f["suffix"] == "none"
    assert f["runs"] == "r11_d2b100_local_ftfull,r11_d2a100_local_ftfull,r11_x1_local_ftfull"
    assert "local_options.temperature" not in f["allow"] and f["drop"] == "none"


def test_chain_decoding_from_file(tmp_path):
    rc, f, line, _ = _decoding(tmp_path, "# written after the decoding check\nLOCAL_TEMPERATURE=0\n", chain="chain_mix.sh")
    assert rc == 0 and f["temperature"] == "0" and str(tmp_path / "local_decoding.env") in line
    assert f["runs"] == "r12_d2b100_local_ftmix_greedy,r12_d2a100_local_ftmix_greedy,r12_x1_local_ftmix_greedy"
    rc, f, _, _ = _decoding(tmp_path, "LOCAL_TEMPERATURE=\n")
    assert rc == 0 and f["temperature"] == "none" and f["runs"].endswith("r11_x1_local_ftfull")
    for bad in ("LOCAL_TEMPERATURE=abc\n", "LOCAL_TEMPERATURE=-1\n", "LOCAL_TEMPERATURE=0\nLOCAL_TEMPERATURE=\n", "x=1\n"):
        rc, _, _, log = _decoding(tmp_path, bad)
        assert rc == 1 and "FAILED decoding" in log


def test_chain_decoding_neither_is_the_stored_sampling(tmp_path):
    rc, f, line, log = _decoding(tmp_path, None)
    assert rc == 0 and f["temperature"] == "none" and f["suffix"] == "none"
    assert "neither the variable LOCAL_TEMPERATURE nor" in line and "neither the variable" in log


def test_config_diff_drops_the_decoding_flag():
    import config_diff
    ref = {"argv": ["cli.py", "run", "--run", "a", "--cap", "1"], "local_options": {"thinking": "off"}}
    new = {"argv": ["cli.py", "run", "--run", "b", "--cap", "1", "--local-temperature", "0"],
           "local_options": {"thinking": "off", "temperature": 0.0}}
    res = config_diff.diff(ref, new, {"local_options.temperature"}, set(), {"--run"}, {"--local-temperature"})
    assert not res["fatal"] and [k for k, _, _ in res["allowed"]] == ["local_options.temperature"]
    res = config_diff.diff(ref, new, {"local_options.temperature"}, set(), {"--run"})
    assert [k for k, _, _ in res["fatal"]] == ["argv"]


# ------------------------------------------------------------------ input-size arm
def test_local_arm_limits_long_side():
    import make_records
    assert make_records.LocalArmLimits().max_long_side == 1000
    assert make_records.LocalArmLimits(2048).max_long_side == 2048


def test_coord_frame_check(tmp_path):
    import coord_frame_check as C
    parsed = {"walls": [{"id": 1, "a": [10, 20], "b": [900, 20], "thickness_px": 12}],
              "rooms": [{"id": 2, "polygon": [[0, 0], [950, 0], [950, 990]]}]}
    assert len(C.pairs(parsed)) == 5
    for plan, size, pts in (("a", [1800, 1200], parsed), ("b", [1800, 1200], {"walls": [{"a": [10, 10], "b": [1700, 1150]}]}),
                            ("c", [800, 600], {"walls": [{"a": [10, 10], "b": [900, 590]}]})):
        d = tmp_path / "run" / "raw" / plan
        d.mkdir(parents=True)
        (d / "trace.json").write_text(json.dumps({"plan": plan, "parsed": pts, "calls": [{"padded_from": [size]}]}))
    r = C.check_run(tmp_path / "run")
    assert r["replies"] == 3 and r["replies_on_images_above_1300_px"] == 2
    assert r["of_these_all_points_within_1000"] == 1          # plan a: a big image, every point within 0 to 1,000
    assert r["points_outside_image"] == 1 and r["replies_with_points_outside"] == 1   # plan c: x 900 on an 800 px image
