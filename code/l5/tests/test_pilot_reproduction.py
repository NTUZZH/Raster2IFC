"""Stage 0 pilot reproduction (ARCHITECTURE.md, "Stage 0 compatibility").

1. The 10 pilot states runs/pilot10/geom/<plan>/refine2.json, converted with l5.state.from_stage0 (sent
   frame -> sheet frame) and rasterised with l5.raster, are compared with Stage 0's
   runs/pilot10/pred/<plan>/refine2/pred_label.png. Result: pixel-identical on all 10 plans, so no
   tolerance is used. (The fallback tolerance of the contract, per-class IoU >= 0.999, would only be
   needed if float rounding in the frame conversion moved a pixel centre across a boundary; the
   conversion here is the same float expression as Stage 0's, so it cannot.)
2. The 10 new labels and room lists are scored against the ground truth with l5.eval and must match the
   pilot10 numbers within 0.001 (boundary 0.726, door 0.643, window 0.702, room 0.961, mIoU 0.758; room
   F1 0.899).
3. The whole pipeline (detect, trace, refine) is replayed from the stored raw replies with a model that
   refuses every call; every trace/refine1/refine2 state must equal the converted Stage 0 state and every
   label must equal Stage 0's.
"""
import shutil

import numpy as np
import pytest
from PIL import Image

from l5.eval.canvas_scores import score_dirs
from l5.model import Adapter
from l5.paths import STAGE0_DIR
from l5.raster import write_pred
from l5.state import from_stage0, load_state
from l5.trace import run_sheet

K2 = STAGE0_DIR / "k2_cubicasa"
PILOT = K2 / "runs" / "pilot10"
MANIFEST = K2 / "runs" / "manifest_pilot10.txt"
TRUTH = K2 / "gt"
EXPECTED = {"boundary": 0.726, "door": 0.643, "window": 0.702, "room": 0.961, "miou": 0.758, "room_f1": 0.899}

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="Stage 0 pilot data not present")


def pilot_plans() -> list[tuple[str, str]]:
    return [tuple(l.split("\t")) for l in MANIFEST.read_text().splitlines() if l.strip()]


def class_iou(a: np.ndarray, b: np.ndarray) -> dict:
    out = {}
    for k in (1, 2, 3, 4):
        u = int(((a == k) | (b == k)).sum())
        out[k] = int(((a == k) & (b == k)).sum()) / u if u else 1.0
    return out


@pytest.fixture(scope="module")
def new_preds(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot_pred")
    for key, img in pilot_plans():
        st = from_stage0(PILOT / "geom" / key / "refine2.json")
        gray = np.asarray(Image.open(img).convert("L"))
        write_pred(st, gray, root / key / "refine2")
    return root


def test_labels_identical_to_stage0(new_preds):
    rows = []
    for key, _ in pilot_plans():
        old = np.asarray(Image.open(PILOT / "pred" / key / "refine2" / "pred_label.png"))
        new = np.asarray(Image.open(new_preds / key / "refine2" / "pred_label.png"))
        rows.append((key, int((old != new).sum()), class_iou(old, new)))
    print("\n".join(f"{k}: {d} differing px, IoU {i}" for k, d, i in rows))
    assert all(d == 0 for _, d, _ in rows)


def test_scores_reproduce_pilot10(new_preds):
    s, _ = score_dirs([k for k, _ in pilot_plans()], TRUTH, new_preds, "refine2")
    got = {**s["dataset_iou"], "miou": s["dataset_miou"], "room_f1": s["instances"]["room"]["f1"]}
    print({k: round(v, 4) for k, v in got.items()})
    for k, v in EXPECTED.items():
        assert got[k] == pytest.approx(v, abs=0.001), k


class NoCall(Adapter):
    def _new_client(self):
        raise AssertionError("the replay must not call the model")


def test_replay_from_stored_replies(tmp_path):
    for key, img in pilot_plans():
        shutil.copytree(PILOT / "raw" / key, tmp_path / "raw" / key)
        run_sheet(img, key, tmp_path, NoCall("gpt-6.1-sol", transport_attempts=1, retry_sleep_s=0),
                  {"detect", "trace", "refine"})
        for name in ("trace", "refine1", "refine2"):
            a = from_stage0(PILOT / "geom" / key / f"{name}.json").plans[0]
            b = load_state(tmp_path / "state" / key / f"{name}.json").plans[0]
            for attr, f in (("walls", lambda w: (w.a, w.b, w.thickness_px, w.kind)), ("columns", lambda c: c.polygon),
                            ("doors", lambda o: (o.a, o.b)), ("windows", lambda o: (o.a, o.b)),
                            ("rooms", lambda r: (r.name, r.outdoor, r.polygon))):
                assert [f(x) for x in getattr(a, attr)] == [f(x) for x in getattr(b, attr)], (key, name, attr)
            old = np.asarray(Image.open(PILOT / "pred" / key / name / "pred_label.png"))
            new = np.asarray(Image.open(tmp_path / "pred" / key / name / "pred_label.png"))
            assert (old == new).all(), (key, name)


def test_cli_run_and_score_from_stored_replies(tmp_path, monkeypatch):
    """`cli.py run` (no call: every raw reply is stored) then `cli.py score` on two pilot plans."""
    import json

    import cli
    import l5.model
    plans = pilot_plans()[:2]
    man = tmp_path / "m.tsv"
    man.write_text("".join(f"{k}\t{i}\n" for k, i in plans))
    runs = tmp_path / "runs"
    for key, _ in plans:
        shutil.copytree(PILOT / "raw" / key, runs / "r" / "raw" / key)
    monkeypatch.setattr(l5.model, "make_adapter",
                        lambda arm, ledger=None, **kw: NoCall("gpt-6.1-sol", ledger=ledger, transport_attempts=1))
    assert cli.main(["run", "--manifest", str(man), "--run", "r", "--runs-root", str(runs), "--workers", "2",
                     "--stages", "detect,trace,refine"]) == 0
    assert cli.main(["score", "--manifest", str(man), "--run", "r", "--runs-root", str(runs), "--gt", str(TRUTH)]) == 0
    cfg = json.loads((runs / "r" / "config.json").read_text())
    assert cfg["model"] == "gpt-6.1-sol" and cfg["canvas_version"] == "canvas-1024-v1" and "trace" in cfg["params_sha1"]
    s = json.loads((runs / "r" / "scores_refine2.json").read_text())
    assert s["n_plans"] == 2 and s["n_pred_missing"] == 0
    for key, _ in plans:
        old = np.asarray(Image.open(PILOT / "pred" / key / "refine2" / "pred_label.png"))
        new = np.asarray(Image.open(runs / "r" / "pred" / key / "refine2" / "pred_label.png"))
        assert (old == new).all()
    assert not (runs / "r" / "cost_ledger.jsonl").exists()


def test_full_pipeline_on_a_scan_from_stored_replies(tmp_path):
    """All six stages on one pilot scan, with the model stages served from the stored replies: auto mode picks
    scan, the build writes an IFC, the verification report exists, and timing.jsonl records the model stages
    with zero new API time."""
    import json

    from l5.pipeline import ALL_STAGES, Params, run_sheet as run_pipeline
    key, img = pilot_plans()[0]
    shutil.copytree(PILOT / "raw" / key, tmp_path / "raw" / key)
    s = run_pipeline(img, tmp_path, key, NoCall("gpt-6.1-sol", transport_attempts=1), ALL_STAGES, Params(), "auto")
    assert s["mode"] == "scan"
    for p in ("state/{k}/refine2.json", "state/{k}/guarded.json", "pred/{k}/guarded/pred_label.png",
              "ifc/{k}/model.ifc", "verify/{k}/report.json"):
        assert (tmp_path / p.format(k=key)).exists(), p
    lines = [json.loads(l) for l in (tmp_path / "timing.jsonl").read_text().splitlines()]
    model = [l for l in lines if l["stage"] in ("detect", "trace", "refine")]
    assert len(model) == 3 and all(l["api_s"] == 0.0 and l["reused"] for l in model)
    again = run_pipeline(img, tmp_path, key, NoCall("gpt-6.1-sol", transport_attempts=1), ALL_STAGES, Params(), "auto")
    assert all(again["stages"][k]["reused"] for k in ("guard", "build", "verify"))
