"""Four-class pixel IoU on the canvas-1024-v1 label maps (boundary, door, window, room).

Ported from stage0_src/score_cubicasa.py with identical numbers:
- dataset-level IoU per class: intersection and union pixels summed over all plans, then divided (the
  confusion-matrix accumulation of the official CubiCasa5K evaluation and the SALI-FP Table C.8 protocol);
  mIoU = mean of the four class IoUs (a class with zero union over the whole set is NaN and skipped);
- per-plan IoU averaged over plans, skipping per plan the classes absent from both maps (secondary);
- a missing prediction counts as an all-background map; label values above 4 read as background;
- an optional room ignore mask (l5.eval.ignore): its pixels are left out of the room class
  intersection and union only; the other classes are unchanged;
- a plan whose label lists no space polygon (rooms_unscorable; a CubiCasa5K model.svg with no Space
  element) cannot be scored on rooms: its room intersection and union are 0 (left out of the pooled room IoU)
  and its per-plan mean IoU averages the other three classes. The rule reads the label only (G7).
Frame: canvas pixels, 1024 x 1024 (CANVAS.md).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CANVAS = 1024
CLASSES = {1: "boundary", 2: "door", 3: "window", 4: "room"}


def read_label(src: str | Path | np.ndarray | None) -> np.ndarray | None:
    """A 1024 x 1024 uint8 label map from a PNG path or an array; None for a missing file."""
    if src is None:
        return None
    if isinstance(src, np.ndarray):
        lab = src
    else:
        if not Path(src).exists():
            return None
        lab = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if lab is None:
            raise ValueError(f"unreadable label {src}")
    if lab.ndim == 3:
        lab = lab[..., 0]
    if lab.shape != (CANVAS, CANVAS):
        raise ValueError(f"label has shape {lab.shape}, expected {(CANVAS, CANVAS)}")
    lab = lab.astype(np.uint8)          # copy
    lab[lab > 4] = 0
    return lab


def rooms_unscorable(rooms_json: str | Path | dict) -> bool:
    """True when the ground-truth label lists no space polygon (rooms.json 'rooms' without an entry of at
    least three points), so the plan cannot be scored on rooms."""
    import json
    d = rooms_json if isinstance(rooms_json, dict) else json.loads(Path(rooms_json).read_text())
    return not any(len(r.get("polygon") or []) >= 3 for r in d.get("rooms", []))


def plan_counts(gt: np.ndarray, pred: np.ndarray, room_ignore: np.ndarray | None = None,
                skip_room: bool = False) -> dict:
    """class name -> (intersection, union) pixel counts of one plan; room pixels inside `room_ignore`
    (boolean canvas mask) are left out of the room class; with skip_room the room class counts (0, 0)."""
    out = {}
    for k, name in CLASSES.items():
        if k == 4 and skip_room:
            out[name] = (0, 0)
            continue
        g, p = gt == k, pred == k
        if k == 4 and room_ignore is not None:
            g, p = g & ~room_ignore, p & ~room_ignore
        out[name] = (int((g & p).sum()), int((g | p).sum()))
    return out


class FourClass:
    """Accumulator: add(plan_id, gt, pred) per plan, then result()."""

    def __init__(self):
        self.rows: list[dict] = []
        self.inter = {n: 0 for n in CLASSES.values()}
        self.union = {n: 0 for n in CLASSES.values()}

    def add(self, plan_id: str, gt, pred, room_ignore: np.ndarray | None = None, rooms_unscorable: bool = False
            ) -> dict:
        g = read_label(gt)
        if g is None:
            raise ValueError(f"missing ground truth for {plan_id}")
        p = read_label(pred)
        missing = p is None
        p = np.zeros_like(g) if missing else p
        row: dict = {"plan": plan_id, "pred_missing": int(missing), "rooms_unscorable": int(rooms_unscorable)}
        ious = []
        for name, (i, u) in plan_counts(g, p, room_ignore, rooms_unscorable).items():
            self.inter[name] += i
            self.union[name] += u
            row.update({f"{name}_inter": i, f"{name}_union": u, f"{name}_iou": (i / u) if u else ""})
            if u:
                ious.append(i / u)
        row["miou_plan"] = float(np.mean(ious)) if ious else ""
        self.rows.append(row)
        return row

    def result(self) -> dict:
        ds = {n: (self.inter[n] / self.union[n] if self.union[n] else float("nan")) for n in CLASSES.values()}
        pp = {}
        for n in CLASSES.values():
            vals = [r[f"{n}_iou"] for r in self.rows if r[f"{n}_iou"] != ""]
            pp[n] = float(np.mean(vals)) if vals else float("nan")
        pm = [r["miou_plan"] for r in self.rows if r["miou_plan"] != ""]
        return {"dataset_iou": ds, "dataset_miou": float(np.nanmean(list(ds.values()))), "per_plan_iou": pp,
                "per_plan_miou": float(np.mean(pm)) if pm else float("nan"), "n_plans": len(self.rows),
                "n_pred_missing": sum(r["pred_missing"] for r in self.rows)}


def score_fourclass(pairs) -> tuple[dict, list[dict]]:
    """Score an iterable of (plan_id, gt, pred) (paths or arrays); return (summary, per-plan rows)."""
    acc = FourClass()
    for pid, gt, pred in pairs:
        acc.add(pid, gt, pred)
    return acc.result(), acc.rows


def plan_iou(gt, pred) -> dict:
    """Per-class IoU of one plan (NaN where the class is absent from both maps)."""
    g, p = read_label(gt), read_label(pred)
    return {n: (i / u if u else float("nan")) for n, (i, u) in plan_counts(g, p).items()}
