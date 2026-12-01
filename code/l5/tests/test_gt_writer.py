"""Ground truth of rendered sheets: a clean sheet and its print-scan copy differ only by the noise affine.

Uses data/rendered_pilot/ (bs_duplex storey 1, tier1, 1:100), copied to a temporary directory so the
pilot data is never written.  Two checks, both on the boundary class (and the other classes):
1. geometry: the print-scan ground-truth State with the noise affine undone, rasterised by the same
   rasteriser, reproduces the clean label.png (IoU > 0.98);
2. raster: the print-scan label.png warped back with the inverse affine (nearest neighbour on the
   1024 canvas) overlaps the clean label.png with IoU > 0.9; walls are about 3 canvas px wide, so
   nearest-neighbour resampling of a 0.6 degree rotation alone costs a few per cent.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from l5 import paths
from l5.raster import render_canvas
from l5.render.gt_writer import write_gt
from l5.state import load_state

PILOT = paths.DATA_DIR / "rendered_pilot"
SHEETS = PILOT / "bs_duplex" / "storey_1" / "tier1" / "100"


def _iou(a, b, k):
    x, y = a == k, b == k
    u = (x | y).sum()
    return (x & y).sum() / u if u else 1.0


@pytest.mark.skipif(not (SHEETS / "printscan" / "map.json").exists(), reason="pilot renders not available")
def test_clean_and_printscan_labels_differ_by_the_affine(tmp_path):
    man = json.loads((PILOT / "manifest_pilot.json").read_text())
    ifc = next(b["ifc_path"] for b in man if b["id"] == "bs_duplex")
    for n in ("clean", "printscan"):
        d = tmp_path / n
        d.mkdir()
        for f in (SHEETS / n).iterdir():
            if f.is_file():
                shutil.copy(f, d / f.name)
        meta = write_gt(d, ifc)
        assert meta["counts"]["walls"] == 17 and meta["counts"]["rooms"] == 10
        for name in ("state.json", "label.png", "rooms.json", "openings.json", "meta.json"):
            assert (d / "gt" / name).exists()
        assert write_gt(d, ifc)["skipped"]            # idempotent
    clean = np.array(Image.open(tmp_path / "clean" / "gt" / "label.png"))
    noisy = np.array(Image.open(tmp_path / "printscan" / "gt" / "label.png"))
    A = np.asarray(json.loads((tmp_path / "printscan" / "noise.json").read_text())["affine_px"], float)
    W, H = json.loads((tmp_path / "clean" / "gt" / "meta.json").read_text())["sheet_size_px"]

    st = load_state(tmp_path / "printscan" / "gt" / "state.json")
    Ai = cv2.invertAffineTransform(A)

    def back(q):
        return [float(Ai[0, 0] * q[0] + Ai[0, 1] * q[1] + Ai[0, 2]), float(Ai[1, 0] * q[0] + Ai[1, 1] * q[1] + Ai[1, 2])]
    p = st.plans[0]
    for w in p.walls:
        w.a, w.b = back(w.a), back(w.b)
    for o in p.doors + p.windows:
        o.a, o.b = back(o.a), back(o.b)
    for r in p.rooms:
        r.polygon = [back(q) for q in r.polygon]
    for c in p.columns:
        c.polygon = [back(q) for q in c.polygon]
    geo = render_canvas(st, [W, H])[0]
    for k in (1, 2, 3, 4):
        assert _iou(clean, geo, k) > 0.98, k

    s = 1024.0 / max(W, H)
    Ac = A.copy()
    Ac[:, 2] *= s
    warped = cv2.warpAffine(noisy, Ac, (1024, 1024), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    assert _iou(clean, warped, 1) > 0.9
    assert _iou(clean, warped, 4) > 0.98
