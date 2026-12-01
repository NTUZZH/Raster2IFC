"""Room-class ignore regions on rendered sheets whose ground truth documents spaces for part of the floor only.

data/rendered_quality.json lists, per storey (`<building>/storey_<i>`), whether its ground-truth spaces cover the
drawn floor (`spaces_complete`). On a sheet of a storey with `spaces_complete` false the room class ignores the
drawn interior that carries no ground-truth space:

    sealed   = ground-truth label classes 1 to 3 (walls, doors, windows, the ink) dilated by a 25 x 25 px square;
    outside  = the unsealed pixels 4-connected to an unsealed corner of the canvas (flood from the four corners),
               grown back by the same 25 x 25 px square (together: a morphological closing of the ink);
    interior = the pixels that are neither outside nor ink;
    ignore   = interior minus the ground-truth room pixels (class 4).

Frame: the 1024 canvas (canvas-1024-v1: canvas = sheet px x 1024 / max(W, H), pixel-centre rule). Sheets of
complete storeys, sheets of buildings absent from the file and CubiCasa5K plans get no mask (None), so their
scores are unchanged. The scorers apply the mask as follows: canvas room IoU leaves the masked pixels out of the
room intersection and union; a predicted room (canvas instances, verification) or built space (IFC level) with
more than half of its area inside the mask is set aside before matching (IGNORE_SHARE).
This module reads ground-truth files only and is used by the scorers in l5/eval.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from ..paths import DATA_DIR
from .fourclass import read_label

QUALITY_FILE = DATA_DIR / "rendered_quality.json"
SEAL_PX = 25                 # side of the square dilation that seals walls, doors and windows (canvas px)
IGNORE_SHARE = 0.5           # a predicted room with more than this share of its area in the mask is set aside
_STOREY = re.compile(r"^storey_\d+$")


def storey_key(gt_dir: str | Path) -> str | None:
    """`<building>/storey_<i>` of a rendered sheet's gt_dir (.../<building>/storey_<i>/<tier>/<scale>/<noise>/gt);
    None when the path has no storey component."""
    parts = Path(str(gt_dir).strip()).parts
    for i in range(len(parts) - 1, 0, -1):
        if _STOREY.match(parts[i]):
            return f"{parts[i - 1]}/{parts[i]}"
    return None


@lru_cache(maxsize=4)
def _incomplete(path: str) -> frozenset:
    p = Path(path)
    if not p.exists():
        return frozenset()
    st = json.loads(p.read_text()).get("storeys", {})
    return frozenset(k for k, v in st.items() if v.get("spaces_complete") is False)


def incomplete_storeys(quality_file: str | Path = QUALITY_FILE) -> frozenset:
    """Storey keys whose ground-truth spaces are incomplete (`spaces_complete` false)."""
    return _incomplete(str(quality_file))


def interior(label: np.ndarray, seal_px: int = SEAL_PX) -> np.ndarray:
    """Boolean canvas mask of the drawn interior: the pixels that are neither ink (classes 1 to 3) nor outside,
    where outside = the flood from the four corners through the unsealed pixels, grown back by the same
    seal_px square (so the interior reaches the walls: a morphological closing of the ink)."""
    ink = np.isin(label, (1, 2, 3))
    k = np.ones((seal_px, seal_px), np.uint8)
    free = ~(cv2.dilate(ink.astype(np.uint8), k) > 0)
    cc, _ = ndimage.label(free)                       # 4-connected components of the unsealed pixels
    h, w = label.shape
    outside_ids = {int(cc[y, x]) for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)) if free[y, x]}
    outside = np.isin(cc, list(outside_ids)) if outside_ids else np.zeros_like(free)
    outside = cv2.dilate(outside.astype(np.uint8), k) > 0
    return ~outside & ~ink


def ignore_mask(label: np.ndarray, seal_px: int = SEAL_PX) -> np.ndarray:
    """The room-class ignore region of a canvas label map: drawn interior without a ground-truth room."""
    return interior(label, seal_px) & (label != 4)


def room_ignore_for(gt_dir: str | Path, quality_file: str | Path = QUALITY_FILE) -> np.ndarray | None:
    """The ignore mask of a rendered sheet (from gt_dir/label.png) when its storey is incomplete, else None."""
    k = storey_key(gt_dir)
    if k is None or k not in incomplete_storeys(quality_file):
        return None
    lab = read_label(Path(str(gt_dir).strip()) / "label.png")
    return None if lab is None else ignore_mask(lab)


def share_inside(region: np.ndarray, mask: np.ndarray | None) -> float:
    """Share of a boolean canvas region's pixels that lie inside the mask (0 when either is empty)."""
    if mask is None:
        return 0.0
    n = int(region.sum())
    return float((region & mask).sum()) / n if n else 0.0
