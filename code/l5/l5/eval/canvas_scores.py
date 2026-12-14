"""Canvas scores of a run against a ground-truth folder: four-class IoU plus room and opening instances.

Layout: <gt_root>/<key>/{label.png, rooms.json, openings.json} and <pred_root>/<key>/<state>/
{pred_label.png, pred_rooms.json} (or <pred_root>/<key>/ when `state` is None). Writes <out>.json,
<out>.csv (per plan) and <out>.md.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .fourclass import CLASSES, FourClass
from .instances import Instances


def score_pairs(items: list[tuple[str, Path, Path]], name_map: dict | None = None) -> tuple[dict, list[dict]]:
    """(summary, per-plan rows) over (key, ground-truth dir, prediction dir) triples; the ground-truth dir
    holds label.png, rooms.json and openings.json, the prediction dir pred_label.png and pred_rooms.json."""
    fc, inst = FourClass(), Instances(name_map)
    rows = []
    for key, g, p in items:
        g, p = Path(g), Path(p)
        row = fc.add(key, g / "label.png", p / "pred_label.png")
        opn = g / "openings.json"
        row.update(inst.add(key, g / "rooms.json", p / "pred_rooms.json", opn if opn.exists() else None))
        rows.append(row)
    return {**fc.result(), "instances": inst.result()}, rows


def score_dirs(keys: list[str], gt_root: str | Path, pred_root: str | Path, state: str | None = "refine2",
               name_map: dict | None = None) -> tuple[dict, list[dict]]:
    """(summary, per-plan rows) over the plan keys, ground truth at <gt_root>/<key>/."""
    gt_root, pred_root = Path(gt_root), Path(pred_root)
    return score_pairs([(k, gt_root / k, pred_root / k / state if state else pred_root / k) for k in keys], name_map)


def _f(v) -> str:
    return "nan" if isinstance(v, float) and math.isnan(v) else f"{v:.4f}"


def write_report(summary: dict, rows: list[dict], out: str | Path, title: str = "Canvas scores") -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(summary, indent=1))
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "plan", k))
    with open(Path(f"{out}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    names = list(CLASSES.values())
    ins = summary["instances"]
    lines = [f"# {title}", "", f"Plans: {summary['n_plans']}; prediction missing for {summary['n_pred_missing']}.", "",
             "| Number | " + " | ".join(names) + " | mIoU |", "|---|---|---|---|---|---|",
             "| dataset-level IoU | " + " | ".join(_f(summary["dataset_iou"][n]) for n in names)
             + f" | {_f(summary['dataset_miou'])} |",
             "| per-plan mean IoU | " + " | ".join(_f(summary["per_plan_iou"][n]) for n in names)
             + f" | {_f(summary['per_plan_miou'])} |", "",
             "| Instances | precision | recall | F1 | GT | predicted | matched |", "|---|---|---|---|---|---|---|"]
    for k in ("room", "door", "window"):
        x = ins[k]
        lines.append(f"| {k} | {_f(x['precision'])} | {_f(x['recall'])} | {_f(x['f1'])} | {x['gt']} | {x['pred']} | {x['tp']} |")
    lines += ["", f"Room-name accuracy on matched rooms: {_f(ins['room_name_accuracy'])} "
              f"({ins['room_names_compared']} compared)."]
    Path(f"{out}.md").write_text("\n".join(lines) + "\n")
