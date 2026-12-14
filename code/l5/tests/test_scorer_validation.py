"""The scorer reproduces the Stage 0 validation table (stage0/k2_cubicasa/README.md) on the 50 plans of
plans_50.txt, from synthetic predictions re-created here (stage0_src/make_validation_preds.py rules):
GT as prediction = 1.0 everywhere; boundary dilated by 3 px (7 x 7 square over background and room only)
= 0.6823 / 1.0 / 1.0 / 0.9517, mIoU 0.9085, room F1 1.0; first 5 plans missing = 0.9097 / 0.9057 / 0.9110 /
0.8982, mIoU 0.9061, room F1 0.9451. Also: the ground-truth opening axes scored as predicted segments
give door and window F1 = 1, and shifting them by half their length gives F1 = 0."""
import json

import cv2
import numpy as np
import pytest

from l5.eval.canvas_scores import score_dirs
from l5.eval.instances import gt_axis, normalise_name
from l5.paths import STAGE0_DIR

K2 = STAGE0_DIR / "k2_cubicasa"
TRUTH = K2 / "gt"
PLANS = K2 / "plans_50.txt"
pytestmark = pytest.mark.skipif(not PLANS.exists(), reason="Stage 0 data not present")


def keys() -> list[str]:
    return [p.strip().strip("/").replace("/", "_") for p in PLANS.read_text().splitlines() if p.strip()]


def write(root, key, label, rooms, openings=None):
    d = root / key
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "pred_label.png"), label)
    (d / "pred_rooms.json").write_text(json.dumps({"rooms": rooms, **({"openings": openings} if openings else {})}))


@pytest.fixture(scope="module")
def preds(tmp_path_factory):
    root = tmp_path_factory.mktemp("val")
    k7 = np.ones((7, 7), np.uint8)
    for i, key in enumerate(keys()):
        lab = cv2.imread(str(TRUTH / key / "label.png"), cv2.IMREAD_UNCHANGED)
        rooms = [{"polygon": r["polygon"], "name": r["name"]}
                 for r in json.loads((TRUTH / key / "rooms.json").read_text())["rooms"] if r["counts_as_room"]]
        ops = []
        for o in json.loads((TRUTH / key / "openings.json").read_text())["openings"]:
            ax = gt_axis(o["polygon"])
            if ax is not None:
                ops.append({"type": o["type"], "a": ax[0].tolist(), "b": ax[1].tolist()})
        write(root / "identity", key, lab, rooms, ops)
        if i >= 5:
            write(root / "missing5", key, lab, rooms)
        dil = cv2.dilate((lab == 1).astype(np.uint8), k7) > 0
        d = lab.copy()
        d[dil & ((lab == 0) | (lab == 4))] = 1
        shifted = [dict(o, a=(np.add(o["a"], np.subtract(o["b"], o["a"]) * 0.6)).tolist(),
                        b=(np.add(o["b"], np.subtract(o["b"], o["a"]) * 0.6)).tolist()) for o in ops]
        write(root / "dilated", key, d, rooms, shifted)
    return root


@pytest.mark.parametrize("name,iou,miou,f1", [
    ("identity", (1.0, 1.0, 1.0, 1.0), 1.0, 1.0),
    ("dilated", (0.6823, 1.0, 1.0, 0.9517), 0.9085, 1.0),
    ("missing5", (0.9097, 0.9057, 0.9110, 0.8982), 0.9061, 0.9451),
])
def test_validation_table(preds, name, iou, miou, f1):
    s, _ = score_dirs(keys(), TRUTH, preds / name, state=None)
    got = [s["dataset_iou"][k] for k in ("boundary", "door", "window", "room")]
    assert got == pytest.approx(list(iou), abs=5e-5)
    assert s["dataset_miou"] == pytest.approx(miou, abs=5e-5)
    assert s["instances"]["room"]["f1"] == pytest.approx(f1, abs=5e-5)


def test_opening_segments(preds):
    s, _ = score_dirs(keys(), TRUTH, preds / "identity", state=None)
    assert s["instances"]["door"]["f1"] == 1.0 and s["instances"]["window"]["f1"] == 1.0
    assert s["instances"]["door"]["gt"] == 473 and s["instances"]["window"]["gt"] == 409
    assert s["instances"]["room_name_accuracy"] == 1.0
    s2, _ = score_dirs(keys(), TRUTH, preds / "dilated", state=None)
    assert s2["instances"]["door"]["f1"] == 0.0


def test_absent_root_scores_zero(tmp_path):
    s, _ = score_dirs(keys(), TRUTH, tmp_path / "nothing", state=None)
    assert s["dataset_miou"] == 0.0 and s["instances"]["room"]["f1"] == 0.0


def test_name_normalisation():
    assert normalise_name("OLOH.") == "oloh"
    assert normalise_name("PUKU- JA ASK.") == "puku ja ask"
    assert normalise_name("MH 12,5 m²") == "mh"
    assert normalise_name("  ") is None and normalise_name(None) is None
