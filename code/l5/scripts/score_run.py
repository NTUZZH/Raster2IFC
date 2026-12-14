"""Score one run against its ground truth with one command.

Usage:
  python scripts/score_run.py --run <name> --manifest <tsv> [--states trace,refine2,guarded]
                              [--runs-root <runs>] [--out <results/<run>/>]

The manifest is the run's TSV (plan_id, image, tier, scale, gt_dir). A plan's folder in the run is found by its
plan_id, or else by the sheet path recorded in its state files (runs written by other scripts may use other keys).

Per requested state (runs/<run>/state/<key>/<state>.json; canvas outputs from runs/<run>/pred/<key>/<state>/, or
rasterised into <out>/pred_cache/ when the run did not write them):
  * four-class IoU on the 1024 canvas, pooled over plans (sum of intersections / sum of unions), mIoU with a
    95 % bootstrap interval (2,000 resamples, seed 20261027) that resamples clusters of plans (--cluster; default
    auto: the building of a rendered sheet, every sheet of a drawn building together, and the plan itself for a
    scan; l5.eval.clustered), the plan-level interval beside it (miou_ci95_sheet), and the per-plan mIoU median
    and IQR;
  * room instances (Hungarian on mask IoU, match at 0.5), door and window segment F1 (l5.eval.instances);
  * room-name accuracy: over matched rooms whose ground truth
    carries a printed label, the normalised reading equals the normalised label (upper-case; A-umlaut, O-umlaut,
    A-ring folded to A, O, A; dots, hyphens, apostrophes, spaces and digits deleted; a combined label split on
    + / \\ & , ; and joined with '+'). The label is the annotator-transcribed printed label of
    data/cubicasa_printed_labels.json on CubiCasa5K (matched to rooms.json by room id) and the printed name in
    gt/rooms.json on rendered sheets. Beside it: the share of matched unlabelled ground-truth rooms that the
    model also leaves unnamed.
Room ignore regions (l5.eval.ignore): on a rendered sheet whose storey has spaces_complete false in
data/rendered_quality.json, the drawn interior without a ground-truth space is left out of the room IoU, and
predicted rooms (canvas instances, verification) and built spaces (IFC level) with more than half of their area
inside it are set aside; summary.json and summary.md give the sheets with a mask and the rooms set aside,
per_plan.csv the mask size and the rooms set aside per state, at the IFC level and in the verification.
Plans without a ground-truth space (l5.eval.fourclass.rooms_unscorable, read from gt/rooms.json only): left
out of the room-class pooled IoU, room F1 and name accuracy; boundary, door and window count; the per-plan mean IoU
averages those three classes; per_plan.csv column rooms_unscorable, summary.json key rooms_unscorable.
Once per run (the built model and its verification come from the final state):
  * IFC-level scores (l5.eval.ifc_level.score_ifc) of ifc/<key>/model.ifc for sheets whose ground truth has a
    map.json (gt_dir/map.json or next to gt_dir), ground-truth state reused from gt_dir/state.json; main wall
    group for placement, thickness and fully correct, curtain and below-cut walls as their own groups;
  * verification (l5.eval.verification.score_verification) of verify/<key>/report.json (and the reports of
    further plans in verify/<key>/<plan_id>/) against gt_dir/state.json or the CubiCasa folder, at the frozen
    threshold and the two sweep values, with the review-list length against the wrong count per sheet;
  * cost and time: USD per sheet by stage from cost_ledger.jsonl (every attempt counts), and minutes per sheet
    from timing.jsonl (API seconds plus local seconds, the last fresh record of each stage), over the plans that
    have every requested state, model and report (a plan still running would understate its cost).
Writes <out>/summary.json, summary.md, per_plan.csv and missing.txt (plans without a state, a model or a report),
and per_wall.csv: one row per matched ground-truth wall (every group), with its axis offset and, for the main
group, its absolute thickness error in mm at the true scale and its ground-truth length in sheet px.  per_plan.csv
also carries the sheet counts behind each IFC share (ifc_counts) and the parse failures of the plan
(parse_failures), after the other columns, so that any stratum pools exactly.
As delivered (written after every other column and key, so the earlier ones are unchanged): the axis offset
and the thickness error converted with the scale the IFC file carries (the built storey's px_per_m) in place of the
true scale (l5.eval.ifc_level).  per_wall.csv columns offset_mm_delivered and thickness_err_mm_delivered (main group
only for the thickness); per_plan.csv columns ifc.walls_placed_delivered_n and ifc.walls_thickness_ok_delivered_n
(main-group walls placed, and with thickness within tolerance, as delivered; the denominator is ifc.walls_gt_n);
summary.json ifc keys axis_offset_mm_delivered {median, p90} (matched main-group walls), placement_delivered and
thickness_within_tol_delivered (summed counts / summed ground-truth walls).
Labelled-wall group of the verification (Table 5 and Table S2): summary.json verification.walls_labelled =
{thresholds: [frozen, lo, hi], frozen, lo, hi}, the rates of verification.classes.wall restricted to the walls not
tagged drawn but unlabelled (the group of walls_groups.without_unlabelled, whose rates equal its frozen entry) at the
frozen threshold and the two sweep values; written after the other verification keys.
Room-name class accuracy on CubiCasa5K (the supplement's secondary name score; plans with printed labels
only): over matched rooms (IoU >= 0.5, the same match as the name accuracy, plans without a ground-truth space left out), the reading is
mapped to the official 12-class room class through data/cubicasa_room_name_map.json (name_class) and compared with
the ground-truth room's official class (rooms.json "name"); a combined reading is correct when the class equals its
'combined' or its 'combined_first_token' class, SAUNA, S and SA also accept 'accept_also'; no reading, or
"UNDEFINED", is the class Undefined. Every matched room counts, Undefined ground truth included.  per_plan.csv
columns <state>.names_class_correct, <state>.names_class_compared and the same two over the rooms whose official
class is not Undefined (<state>.names_class_defined_correct, <state>.names_class_defined_compared), written after
every other column; summary.json pooled.<state> keys name_class_accuracy, names_class_compared,
name_class_accuracy_defined and names_class_defined_compared, after the other keys.
Thickness guard (written last): per_plan.csv columns guard.walls_n, guard.eligible_n, guard.replaced_n and
guard.replaced_eligible_n read from the final state file of each scored plan (walls with a guard record; walls with
a valid band measurement, i.e. guard path not 'fallback*' and not 'kept_curtain'; walls whose thickness_source is
'measured'), and summary.json key guard with their sums.
IFC completeness (written after every other key and column): summary.json ifc keys walls_gt_n, walls_built_n,
walls_matched_n, walls_supported_n, walls_unmatched_gt_n, walls_extra_built_n (with per-sheet mean and median),
opening_precision, opening_recall, opening_f1 (doors and windows together, counts summed over sheets),
host_scored_n (denominator of host accuracy), host_all_n and host_correct_recall (correctly hosted / ground-truth
openings with a host), and tolerance_sweep (placement and thickness within max(tol, one sheet pixel) for 10, 25 and
50 mm); per_plan.csv columns ifc.walls_unmatched_gt_n, ifc.walls_extra_built_n, ifc.opening_f1, ifc.openings_gt_n,
ifc.openings_built_n, ifc.host_all_n, ifc.axis_offset_end_median_mm, ifc.px_mm and ifc.walls_placed_n_tol<k>,
ifc.walls_thickness_ok_n_tol<k> for k = 10, 25, 50.
Processing time per sheet (cost.minutes, cost.api_s, cost.local_s): the API seconds are the per-call seconds of the
stored replies that the final state was built from (raw/<key>/<stage>.json, every attempt of a stage whose reply
parsed; a stage whose reply did not parse is not used by the final state and does not count), so a sheet resumed from
stored replies keeps its original call times; the local seconds are the local_s of the last fresh timing record of
each local stage. A run without stored replies falls back to the api_s of the last fresh timing records of the model
stages (detect, trace, refine, onecall; never the model_local record, which repeats their sum).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from l5.eval.fourclass import FourClass, rooms_unscorable  # noqa: E402
from l5.eval.clustered import LEVELS, boot_sums, cluster_keys, n_clusters, resolve_level  # noqa: E402
from l5.eval.ignore import IGNORE_SHARE, room_ignore_for  # noqa: E402
from l5.eval.instances import Instances, inside_share, match_rooms, read_rooms  # noqa: E402
from l5.paths import DATA_DIR, RESULTS_DIR, RUNS_DIR  # noqa: E402

CLASSES = ("boundary", "door", "window", "room")
SEED, RESAMPLES = 20261027, 2000
PRINTED_LABELS = DATA_DIR / "cubicasa_printed_labels.json"
NAME_MAP = DATA_DIR / "cubicasa_room_name_map.json"
MODEL_STAGES = ("detect", "trace", "refine", "onecall")


# ------------------------------------------------------------------ manifest and keys
def read_manifest(path: str | Path) -> list[dict]:
    """Rows of a manifest TSV with a header line (plan_id, image, tier, scale, gt_dir)."""
    rows, header = [], None
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split("\t")]
        if header is None and cells[0] == "plan_id":
            header = cells
            continue
        r = dict(zip(header or ["plan_id", "image"], cells))
        rows.append({k: (v or None) for k, v in r.items()})
    return rows


def resolve_keys(rows: list[dict], run_dir: Path) -> dict[str, str | None]:
    """plan_id -> the plan's folder name in the run: the plan_id itself, else the folder whose state files (or
    build record ifc/<key>/build.json) record the same sheet path; None when the run has nothing for the plan."""
    by_path: dict[str, str] = {}
    for pattern in ("ifc/*/build.json", "state/*/*.json"):      # state files win over build records
        for sp in sorted(run_dir.glob(pattern)):
            try:
                p = json.loads(sp.read_text())["sheet"]["path"]
                by_path[str(Path(p).resolve())] = sp.parent.name
            except Exception:
                pass
    out = {}
    for r in rows:
        pid = r["plan_id"]
        if any((run_dir / sub / pid).exists() for sub in ("state", "verify", "ifc", "pred")):
            out[pid] = pid
        else:
            out[pid] = by_path.get(str(Path(r["image"]).resolve())) if r.get("image") else None
    return out


# ------------------------------------------------------------------ room names
_SPLIT = re.compile(r"[+/\\&,;]")
_DROP = re.compile(r"[.\-'’\s\d]")


def _clean(part: str) -> str:
    t = unicodedata.normalize("NFC", part).upper()
    t = t.replace("Ä", "A").replace("Ö", "O").replace("Å", "A")
    return _DROP.sub("", t)


def normalise_label(s) -> str | None:
    """The printed-label normalisation of data/cubicasa_printed_labels.json ('normalise'); None for no label."""
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    parts = [_clean(p) for p in _SPLIT.split(t)] if _SPLIT.search(t) else [_clean(t)]
    out = "+".join(p for p in parts if p)
    return None if not out or out == "UNDEFINED" else out


_NAME_MAP: dict | None = None


def name_class(reading) -> set[str]:
    """The official CubiCasa5K classes a room reading maps to (data/cubicasa_room_name_map.json, 'normalise')."""
    global _NAME_MAP
    if _NAME_MAP is None:
        _NAME_MAP = json.loads(NAME_MAP.read_text())
    M = _NAME_MAP
    key = normalise_label(reading)
    if key is None:
        return {"Undefined"}
    if "+" in key:
        return {c for c in (M["combined"].get(key, M["combined_default"]), M["combined_first_token"].get(key)) if c}
    if key not in M["map"] and " " in str(reading).strip():
        last = normalise_label(str(reading).strip().split()[-1])
        key = last if last in M["map"] else key
    if key not in M["map"]:
        return {"Undefined"}
    return {M["map"][key], *M["accept_also"].get(key, [])}


def gt_room_labels(gt_dir: Path, printed: dict | None) -> tuple[list[dict], str]:
    """Ground-truth rooms that count as rooms, each {'polygon', 'label'}, and the label source. CubiCasa5K:
    the printed label of data/cubicasa_printed_labels.json for the room id; otherwise the rooms.json name."""
    d = json.loads((gt_dir / "rooms.json").read_text())
    rooms = [r for r in d.get("rooms", []) if r.get("counts_as_room", True) and len(r.get("polygon", [])) >= 3]
    key = gt_dir.name
    if printed is not None and key in printed:
        lab = {e["index"]: e for e in printed[key]}
        out = []
        for r in rooms:
            e = lab.get(r["id"])
            if e is None or e["class"] != r.get("name"):
                raise ValueError(f"{key}: printed label of room {r['id']} does not match rooms.json")
            out.append({"polygon": np.asarray(r["polygon"], float), "label": e["label"], "cls": r.get("name")})
        return out, "printed_labels"
    return [{"polygon": np.asarray(r["polygon"], float), "label": r.get("name")} for r in rooms], "rooms.json"


def name_scores(gt_dir: Path, pred_dir: Path, printed: dict | None, room_ignore: np.ndarray | None = None) -> dict:
    g, src = gt_room_labels(gt_dir, printed)
    p = read_rooms(pred_dir / "pred_rooms.json")
    if room_ignore is not None:                    # the rooms the instance score sets aside
        p = [x for x in p if inside_share(x["polygon"], room_ignore) <= IGNORE_SHARE]
    _, _, _, _, pairs = match_rooms([x["polygon"] for x in g], [x["polygon"] for x in p])
    ok = n = un_n = un_ok = 0
    cc = cn = dc = dn = 0
    for i, j in pairs:
        if src == "printed_labels":              # official class through the name map (supplement)
            hit = g[i]["cls"] in name_class(p[j]["name"])
            cc, cn = cc + hit, cn + 1
            if g[i]["cls"] != "Undefined":
                dc, dn = dc + hit, dn + 1
        gl, pl = normalise_label(g[i]["label"]), normalise_label(p[j]["name"])
        if gl is None:
            un_n += 1
            un_ok += pl is None
        else:
            n += 1
            ok += pl == gl
    out = {"names_correct": ok, "names_compared": n, "unlabelled_matched": un_n, "unlabelled_left_unnamed": un_ok,
           "label_source": src}
    if src == "printed_labels":
        out |= {"names_class_correct": cc, "names_class_compared": cn, "names_class_defined_correct": dc,
                "names_class_defined_compared": dn}
    return out


# ------------------------------------------------------------------ statistics
def _div(a, b):
    return a / b if b else float("nan")


def f1(tp, ng, npr):
    if not ng and not npr:
        return float("nan")
    p, r = _div(tp, npr), _div(tp, ng)
    return 0.0 if not tp else 2 * p * r / (p + r)


def bootstrap_miou(inter: np.ndarray, union: np.ndarray, n: int = RESAMPLES, seed: int = SEED,
                   keys: list[str] | None = None) -> tuple:
    """95 % percentile interval of the pooled mIoU (rows of inter/union: plans x 4 classes).  keys: one cluster key
    per row (l5.eval.clustered.cluster_keys); clusters are resampled with all their rows.  None, or one row per key,
    resamples rows (the plan-level interval).  NaN pair below two clusters."""
    if len(inter) < 2 or (keys is not None and len(set(keys)) < 2):
        return (float("nan"), float("nan"))
    I, U = boot_sums([inter, union], keys, n, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(np.where(U > 0, I / np.maximum(U, 1), np.nan), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _q(x, q):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.percentile(x, q)) if x else float("nan")


# ------------------------------------------------------------------ canvas scores per state
_IGNORE: dict[str, np.ndarray | None] = {}
QUALITY_FILE: Path | None = None     # --quality-file; None means data/rendered_quality.json (l5.eval.ignore)
# --cluster-map: plan id -> cluster key read from a TSV (for scans without buildings, e.g. the design groups of an
# external set); it replaces the --cluster level for the interval, and CLUSTER_MAP_LEVEL names the unit.
CLUSTER_MAP: dict[str, str] | None = None
CLUSTER_MAP_LEVEL: str | None = None


def read_cluster_map(path: str | Path, column: str) -> dict[str, str]:
    """plan_id -> the value of `column` in a TSV with a header line that holds plan_id and that column."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    if "plan_id" not in head or column not in head:
        raise SystemExit(f"{path}: needs columns plan_id and {column}")
    i, j = head.index("plan_id"), head.index(column)
    return {c[i]: c[j] for c in (ln.split("\t") for ln in lines[1:])}


def room_ignore(gt_dir: Path) -> np.ndarray | None:
    """The sheet's room ignore mask (l5.eval.ignore), computed once per ground-truth folder."""
    k = str(gt_dir)
    if k not in _IGNORE:
        _IGNORE[k] = room_ignore_for(gt_dir) if QUALITY_FILE is None else room_ignore_for(gt_dir, QUALITY_FILE)
    return _IGNORE[k]


def pred_dir_for(run_dir: Path, key: str, state: str, image: str | None, cache: Path) -> Path | None:
    """The canvas outputs of a state, rasterised into the cache when the run did not write them."""
    d = run_dir / "pred" / key / state
    if (d / "pred_label.png").exists():
        return d
    sp = run_dir / "state" / key / f"{state}.json"
    if not sp.exists():
        return None
    c = cache / key / state
    if not (c / "pred_label.png").exists() or (c / "pred_label.png").stat().st_mtime < sp.stat().st_mtime:
        from l5.raster import write_pred
        from l5.state import load_state
        st = load_state(sp, validate=False)
        img = image or st.sheet["path"]
        write_pred(st.plans, np.asarray(Image.open(img).convert("L")), c)
    return c


def score_state(rows: list[dict], keys: dict, run_dir: Path, state: str, printed: dict | None, cache: Path,
                cluster: str = "auto"):
    fc, inst = FourClass(), Instances()
    per, missing = {}, []
    names = np.zeros(4, int)
    cls_n = np.zeros(4, int)
    for r in rows:
        pid, key = r["plan_id"], keys[r["plan_id"]]
        try:                            # a plan being written while scoring counts as missing
            pd = pred_dir_for(run_dir, key, state, r.get("image"), cache) if key else None
            if pd is not None:
                np.asarray(Image.open(pd / "pred_label.png"))
                json.loads((pd / "pred_rooms.json").read_text())
        except Exception:
            pd = None
        if pd is None:
            missing.append(pid)
            continue
        g = Path(r["gt_dir"])
        ign = room_ignore(g)
        nr = rooms_unscorable(g / "rooms.json")          # the label lists no space
        row = fc.add(pid, g / "label.png", pd / "pred_label.png", room_ignore=ign, rooms_unscorable=nr)
        opn = g / "openings.json"
        row.update(inst.add(pid, g / "rooms.json", pd / "pred_rooms.json", opn if opn.exists() else None,
                            room_ignore=ign, rooms_unscorable=nr))
        row.update(name_scores(g, pd, printed, ign))
        CK = ("names_class_correct", "names_class_compared", "names_class_defined_correct",
              "names_class_defined_compared")
        if not nr:
            names += [row["names_correct"], row["names_compared"], row["unlabelled_left_unnamed"],
                      row["unlabelled_matched"]]
            if "names_class_compared" in row:
                cls_n += [row[k] for k in CK]
        per[pid] = {
            **{f"{c}_iou": (row[f"{c}_iou"] if row[f"{c}_iou"] != "" else float("nan")) for c in CLASSES},
            "miou": row["miou_plan"] if row["miou_plan"] != "" else float("nan"),
            **{f"{c}_inter": row[f"{c}_inter"] for c in CLASSES}, **{f"{c}_union": row[f"{c}_union"] for c in CLASSES},
            "room_f1": float("nan") if nr else f1(row["rooms_tp"], row["rooms_gt"], row["rooms_pred"]),
            "door_f1": f1(row.get("doors_tp", 0), row.get("doors_gt", 0), row.get("doors_pred", 0)),
            "window_f1": f1(row.get("windows_tp", 0), row.get("windows_gt", 0), row.get("windows_pred", 0)),
            "name_acc": float("nan") if nr else _div(row["names_correct"], row["names_compared"]),
            **{k: row[k] for k in ("rooms_gt", "rooms_pred", "rooms_tp", "names_correct", "names_compared",
                                   "unlabelled_matched", "unlabelled_left_unnamed")},
            **{k: row.get(k) for k in ("doors_gt", "doors_pred", "doors_tp", "windows_gt", "windows_pred",
                                       "windows_tp")},
            "rooms_ignored": row["rooms_ignored"], "rooms_unscorable": int(nr),
            "_class": {} if nr or "names_class_compared" not in row else {k: row[k] for k in CK}}
    if not per:
        return {"n": 0, "missing": missing}, per
    res, ins = fc.result(), inst.result()
    I = np.array([[p[f"{c}_inter"] for c in CLASSES] for p in per.values()], float)
    U = np.array([[p[f"{c}_union"] for c in CLASSES] for p in per.values()], float)
    pm = [p["miou"] for p in per.values()]
    gdir = {r["plan_id"]: r.get("gt_dir") for r in rows}
    ck = (cluster_keys(list(per), cluster, [gdir.get(pid) for pid in per]) if CLUSTER_MAP is None
          else [CLUSTER_MAP.get(pid, pid) for pid in per])
    pooled = {"n": len(per), "missing": missing, "iou": res["dataset_iou"], "miou": res["dataset_miou"],
              "miou_ci95": bootstrap_miou(I, U, keys=ck), "plan_miou_median": _q(pm, 50),
              "plan_miou_iqr": (_q(pm, 25), _q(pm, 75)), "plan_miou_min": _q(pm, 0),
              "room": ins["room"], "door": ins["door"], "window": ins["window"],
              "name_accuracy": _div(names[0], names[1]), "names_compared": int(names[1]),
              "unlabelled_left_unnamed": _div(names[2], names[3]), "unlabelled_matched": int(names[3]),
              "rooms_ignored": int(sum(p["rooms_ignored"] for p in per.values())),
              "rooms_unscorable": int(sum(p["rooms_unscorable"] for p in per.values()))}
    if any(p["_class"] for p in per.values()):
        pooled |= {"name_class_accuracy": _div(cls_n[0], cls_n[1]), "names_class_compared": int(cls_n[1]),
                   "name_class_accuracy_defined": _div(cls_n[2], cls_n[3]),
                   "names_class_defined_compared": int(cls_n[3])}
    # the interval above resamples clusters (buildings for rendered sheets); the plan-level interval is kept beside it
    lev = (resolve_level(cluster, list(per), [gdir.get(pid) for pid in per]) if CLUSTER_MAP is None
           else CLUSTER_MAP_LEVEL)
    pooled |= {"miou_ci95_sheet": bootstrap_miou(I, U), "bootstrap_cluster": lev, "bootstrap_clusters": n_clusters(ck)}
    return pooled, per


# ------------------------------------------------------------------ IFC level
def gt_map(gt_dir: Path) -> Path | None:
    for p in (gt_dir / "map.json", gt_dir.parent / "map.json"):
        if p.exists():
            return p
    return None


def score_ifc_run(rows, keys, run_dir: Path) -> tuple[dict, dict, list[str]]:
    from l5.eval.ifc_level import score_ifc
    from l5.state import load_state
    per, missing, walls = {}, [], {"offs": [], "terrs": [], "offs_end": [], "offs_d": []}
    for r in rows:
        g = Path(r["gt_dir"])
        mp = gt_map(g)
        if mp is None:
            continue
        key = keys[r["plan_id"]]
        ifc = run_dir / "ifc" / key / "model.ifc" if key else None
        if ifc is None or not ifc.exists():
            missing.append(r["plan_id"])
            continue
        try:
            gst = load_state(g / "state.json", validate=False) if (g / "state.json").exists() else None
            s = score_ifc(ifc, mp, gt_state=gst, room_ignore=room_ignore(g))
        except Exception as e:  # one sheet's failure must not stop the others
            per[r["plan_id"]] = {"error": f"{type(e).__name__}: {e}"}
            continue
        mw = []
        for e in s.pop("per_element"):
            if e["class"] == "wall" and e.get("group") == "main" and e["matched"]:
                walls["offs"].append(e["axis_offset_mm"])
                walls["terrs"].append(e["thickness_err_mm"])
                walls["offs_end"].append(e["offset_end_mm"])
                walls["offs_d"].append(e["axis_offset_mm_delivered"])
            if e["class"] == "wall" and e["matched"]:
                mw.append({k: e.get(k) for k in ("gt_id", "built_globalid", "group", "axis_offset_mm",
                                                  "thickness_err_mm", "length_px", "offset_end_mm", "skew_deg",
                                                  "axis_offset_mm_delivered", "thickness_err_mm_delivered")})
        s["matched_walls"] = mw
        per[r["plan_id"]] = s
    ok = {k: v for k, v in per.items() if "error" not in v}
    if not ok:
        return {"n": 0, "errors": len(per) - len(ok)}, per, missing
    W = [v["walls"] for v in ok.values()]
    n_gt, n_b = sum(w["n_gt"] for w in W), sum(w["n_built"] for w in W)
    op = lambda c: (sum(v["openings"][c]["tp"] for v in ok.values()), sum(v["openings"][c]["n_gt"] for v in ok.values()),
                    sum(v["openings"][c]["n_built"] for v in ok.values()))
    grp = lambda g: (sum(v["groups"][g]["matched"] for v in ok.values()), sum(v["groups"][g]["n_gt"] for v in ok.values()))
    hs = sum(v["host_scored"] for v in ok.values())
    sp = [v["spaces"] for v in ok.values()]
    se = [abs(v["scale_error_pct"]) for v in ok.values() if v["scale_error_pct"] is not None]
    pooled = {
        "n": len(ok), "errors": len(per) - len(ok), "tolerance_rule": "max(25 mm, one sheet pixel)",
        "wall_recall": _div(sum(w["matched"] for w in W), n_gt),
        "wall_precision": _div(sum(round(w["precision"] * w["n_built"]) for w in W), n_b),
        "placement_share": _div(sum(w["placement_share"] * w["n_gt"] for w in W), n_gt),
        "thickness_within_tol": _div(sum(w["thickness_share_within_tol"] * w["n_gt"] for w in W), n_gt),
        "axis_offset_mm": {"median": _q(walls["offs"], 50), "p90": _q(walls["offs"], 90),
                           "max": max(walls["offs"]) if walls["offs"] else float("nan"),
                           "sheet_median_median": _q([w["axis_offset_mm"]["median"] for w in W], 50)},
        "axis_offset_endpoint_mm_supplementary": {"median": _q(walls["offs_end"], 50), "p90": _q(walls["offs_end"], 90),
                                                  "max": max(walls["offs_end"]) if walls["offs_end"] else float("nan")},
        "thickness_err_mm": {"median": _q(walls["terrs"], 50), "p90": _q(walls["terrs"], 90),
                             "max": max(walls["terrs"]) if walls["terrs"] else float("nan")},
        "door_f1": f1(*op("door")), "window_f1": f1(*op("window")),
        "host_accuracy": _div(sum(round((v["host_accuracy"] or 0) * v["host_scored"]) for v in ok.values()), hs),
        "space_f1": f1(sum(s["tp"] for s in sp), sum(s["n_gt"] for s in sp), sum(s["n_built"] for s in sp)),
        "space_name_accuracy": _div(sum(round((s["name_accuracy"] or 0) * s["names_scored"]) for s in sp),
                                    sum(s["names_scored"] for s in sp)),
        "storeys_ok": sum(v["storeys"]["ok"] for v in ok.values()),
        "scale_error_abs_pct_median": _q(se, 50), "scale_error_abs_pct_max": max(se) if se else float("nan"),
        "curtain_recall": _div(*grp("curtain")), "curtain_n": grp("curtain")[1],
        "below_cut_recall": _div(*grp("below_cut")), "below_cut_n": grp("below_cut")[1],
        "fully_correct": sum(v["fully_correct"] for v in ok.values()),
        # as delivered: converted with the scale the IFC file carries
        "axis_offset_mm_delivered": {"median": _q(walls["offs_d"], 50), "p90": _q(walls["offs_d"], 90)},
        "placement_delivered": _div(sum(w["placed_delivered_n"] for w in W), n_gt),
        "thickness_within_tol_delivered": _div(sum(w["thickness_within_tol_delivered_n"] for w in W), n_gt)}
    pooled |= completeness_pooled(list(ok.values()))
    return pooled, per, missing


SWEEP_KEYS = ("10", "25", "50")


def completeness_pooled(scores: list[dict]) -> dict:
    """IFC-level completeness over sheets (main wall group; counts summed over sheets unless the key says
    per_sheet): ground-truth, built, matched and supported walls, unmatched ground-truth walls and extra built
    walls (sums and per-sheet mean and median), doors and windows together (precision, recall, F1 of the summed
    counts), the two host denominators (matched openings with a ground-truth host; ground-truth openings with a
    host) with the correct-host recall = correctly hosted / ground-truth openings with a host, and the tolerance
    sweep (placement and thickness within max(tol, one sheet pixel) for 10, 25 and 50 mm, summed counts / summed
    ground-truth walls)."""
    W = [v["walls"] for v in scores]
    n_gt = sum(w["n_gt"] for w in W)
    op = [v["openings"]["pooled"] for v in scores]
    tp, og, ob = sum(o["tp"] for o in op), sum(o["n_gt"] for o in op), sum(o["n_built"] for o in op)
    host_ok, host_all = sum(v["host_ok"] for v in scores), sum(v.get("host_all_n") or 0 for v in scores)
    un = [w["unmatched_gt_n"] for w in W]
    ex = [w["extra_built_n"] for w in W]
    sweep = {}
    for k in SWEEP_KEYS:
        if all(k in (w.get("tolerance_sweep") or {}) for w in W):
            sweep[k] = {"placement": _div(sum(w["tolerance_sweep"][k]["placed_n"] for w in W), n_gt),
                        "thickness_within_tol": _div(sum(w["tolerance_sweep"][k]["thickness_ok_n"] for w in W), n_gt),
                        "placed_n": sum(w["tolerance_sweep"][k]["placed_n"] for w in W),
                        "thickness_ok_n": sum(w["tolerance_sweep"][k]["thickness_ok_n"] for w in W)}
    return {"walls_gt_n": n_gt, "walls_built_n": sum(w["n_built"] for w in W),
            "walls_matched_n": sum(w["matched"] for w in W), "walls_supported_n": sum(w["supported_n"] for w in W),
            "walls_unmatched_gt_n": sum(un), "walls_extra_built_n": sum(ex),
            "walls_unmatched_gt_per_sheet_mean": _div(sum(un), len(un)), "walls_unmatched_gt_per_sheet_median": _q(un, 50),
            "walls_extra_built_per_sheet_mean": _div(sum(ex), len(ex)), "walls_extra_built_per_sheet_median": _q(ex, 50),
            "opening_precision": _div(tp, ob), "opening_recall": _div(tp, og), "opening_f1": f1(tp, og, ob),
            "openings_matched_n": tp, "openings_gt_n": og, "openings_built_n": ob,
            "host_scored_n": sum(v["host_scored"] for v in scores), "host_ok_n": host_ok, "host_all_n": host_all,
            "host_correct_recall": _div(host_ok, host_all), "tolerance_sweep": sweep}


def guard_counts(run_dir: Path, key: str | None, state: str) -> dict | None:
    """Thickness-guard counts of one plan from its final state file (state/<key>/<state>.json): walls with a guard
    record, walls whose measurement was valid (the guard's own rule for a measured piece: its path does not start with
    'fallback' and is not 'kept_curtain'), and walls whose thickness the guard replaced (thickness_source 'measured').
    None when the state file is absent or holds no guard record."""
    f = run_dir / "state" / key / f"{state}.json" if key else None
    if f is None or not f.exists():
        return None
    try:
        d = json.loads(f.read_text())
    except ValueError:
        return None
    n = el = rep = rep_el = 0
    for pl in d.get("plans", []):
        for w in pl.get("walls", []):
            g = w.get("guard")
            if not g:
                continue
            path = str(g.get("path", "fallback"))
            ok = not path.startswith("fallback") and path != "kept_curtain"
            r = w.get("thickness_source") == "measured"
            n, el, rep, rep_el = n + 1, el + ok, rep + r, rep_el + (r and ok)
    if not n:
        return None
    return {"guard.walls_n": n, "guard.eligible_n": el, "guard.replaced_n": rep, "guard.replaced_eligible_n": rep_el}


def completeness_columns(s: dict) -> dict:
    """The per-sheet columns behind completeness_pooled (per_plan.csv, written after every other column)."""
    w, o = s["walls"], s["openings"]["pooled"]
    out = {"ifc.walls_unmatched_gt_n": w["unmatched_gt_n"], "ifc.walls_extra_built_n": w["extra_built_n"],
           "ifc.opening_f1": o["f1"], "ifc.openings_gt_n": o["n_gt"], "ifc.openings_built_n": o["n_built"],
           "ifc.host_all_n": s.get("host_all_n"),
           "ifc.axis_offset_end_median_mm": w["axis_offset_end_mm"]["median"],
           "ifc.px_mm": s.get("px_mm")}
    for k in SWEEP_KEYS:
        t = (w.get("tolerance_sweep") or {}).get(k)
        if t is not None:
            out[f"ifc.walls_placed_n_tol{k}"] = t["placed_n"]
            out[f"ifc.walls_thickness_ok_n_tol{k}"] = t["thickness_ok_n"]
    return out


# ------------------------------------------------------------------ verification
def score_verify_run(rows, keys, run_dir: Path) -> tuple[dict | None, dict, list[str], list[str]]:
    from l5.eval.verification import load_gt, score_verification
    reps, gts, plans, missing, errors = [], [], [], [], []
    for r in rows:
        key = keys[r["plan_id"]]
        vd = run_dir / "verify" / key if key else None
        if vd is None or not (vd / "report.json").exists():
            missing.append(r["plan_id"])
            continue
        g = Path(r["gt_dir"])
        try:
            gt = load_gt(g / "state.json" if (g / "state.json").exists() else g)
        except Exception as e:
            errors.append(f"{r['plan_id']} ground truth: {type(e).__name__}: {e}")
            continue
        gt.room_ignore = room_ignore(g)
        for rp in [vd / "report.json", *sorted(vd.glob("*/report.json"))]:
            try:
                score_verification([rp], [gt])
            except Exception as e:  # one report's failure must not stop the others
                errors.append(f"{r['plan_id']} {rp.parent.name}: {type(e).__name__}: {e}")
                continue
            reps.append(rp)
            gts.append(gt)
            plans.append(r["plan_id"])
    if not reps:
        return None, {}, missing, errors
    res = score_verification(reps, gts, plans=plans)
    per: dict[str, dict] = {}
    for info in res["per_plan"]:
        d = per.setdefault(info["plan"], {k: 0 for k in ("review_list_length", "flags", "boxes", "wrong",
                                                         "wrong_on_list", "elements", "true_misses",
                                                         "true_misses_found", "box_hits")})
        for k in d:
            d[k] += info[k]
    for info in res["per_plan"]:                 # kept apart from the columns above (score_run writes it last)
        per[info["plan"]]["_rooms_ignored"] = per[info["plan"]].get("_rooms_ignored", 0) + info["rooms_ignored"]
    for d in per.values():
        d["share_wrong_found"] = _div(d["wrong_on_list"], d["wrong"])
    res["walls_labelled"] = walls_labelled(res)
    return res, per, missing, errors


def walls_labelled(res: dict) -> dict | None:
    """The wall rates of the verification at the frozen threshold and the two sweep values, over the walls not
    tagged drawn but unlabelled (the walls_groups.without_unlabelled group of l5.eval.verification, Table 5's
    labelled-wall row); None when the run has no scored wall."""
    from l5.eval.verification import rates
    cw = res.get("classes", {}).get("wall")
    if not cw:
        return None
    ww = [r for r in res["rows"] if r["class"] == "wall" and r["group"] != "drawn_unlabelled"]
    frozen, lo, hi = cw["thresholds"]
    out = {"thresholds": [frozen, lo, hi], "frozen": rates(ww),
           "lo": rates(ww, f"flag@{lo}") if ww and f"flag@{lo}" in ww[0] else None,
           "hi": rates(ww, f"flag@{hi}") if ww and f"flag@{hi}" in ww[0] else None}
    assert _nan_to_none(out["frozen"]) == _nan_to_none(res["walls_groups"]["without_unlabelled"])
    return out


# ------------------------------------------------------------------ cost and time
def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def stored_reply_seconds(raw_dir: Path) -> float | None:
    """Sum of the per-call seconds of the stored replies in raw/<key>/ whose reply parsed (every attempt of such a
    stage counts); None when the folder holds no reply file or a used call has no seconds."""
    files = sorted(raw_dir.glob("*.json")) if raw_dir.is_dir() else []
    if not files:
        return None
    tot = 0.0
    for f in files:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if d.get("parsed") is None:
            continue
        for c in d.get("calls") or []:
            if c.get("seconds") is None:
                return None
            tot += float(c["seconds"])
    return tot


def model_stage(s: str) -> str:
    return "refine" if s.startswith("refine") else s


def cost_time(rows, keys, run_dir: Path, complete: set[str] | None = None) -> tuple[dict, dict]:
    """Per-plan USD by stage, calls and minutes for the complete plans (every requested state, model and report
    present; all plans when `complete` is None), and the per-sheet means over them; the ledger total counts
    every call of the run, finished plans or not."""
    led, tim = _jsonl(run_dir / "cost_ledger.jsonl"), _jsonl(run_dir / "timing.jsonl")
    pid_of = {v: k for k, v in keys.items() if v}
    per: dict[str, dict] = {r["plan_id"]: {f"usd_{s}": 0.0 for s in MODEL_STAGES} | {"calls": 0, "api_call_s": 0.0}
                            for r in rows}
    for e in led:
        pid = pid_of.get(e.get("plan"))
        if pid is None:
            continue
        st = model_stage(str(e.get("stage", "")))
        per[pid][f"usd_{st}"] = per[pid].get(f"usd_{st}", 0.0) + float(e.get("cost_usd") or 0.0)
        per[pid]["calls"] += 1
        per[pid]["api_call_s"] += float(e.get("seconds") or 0.0)
    last: dict[tuple, dict] = {}
    for t in tim:
        if t.get("reused") or t.get("plan") not in pid_of:
            continue
        last[(pid_of[t["plan"]], t["stage"])] = t
    for (pid, st), t in last.items():
        d = per[pid]
        if st != "model_local":                  # model_local's api_s repeats the model stages' sum
            d["api_s"] = d.get("api_s", 0.0) + float(t.get("api_s") or 0.0)
        d["local_s"] = d.get("local_s", 0.0) + float(t.get("local_s") or 0.0)
    from_replies = set()
    for pid, key in keys.items():                # API seconds of the stored replies the final state used
        sec = stored_reply_seconds(run_dir / "raw" / key) if key else None
        if sec is not None:
            per[pid]["api_s"] = sec
            from_replies.add(pid)
    for d in per.values():
        d["usd_total"] = sum(d[f"usd_{s}"] for s in MODEL_STAGES)
        d["minutes"] = (d.get("api_s", 0.0) + d.get("local_s", 0.0)) / 60 if "api_s" in d or "local_s" in d else float("nan")
    per = {pid: d for pid, d in per.items() if keys.get(pid) and (complete is None or pid in complete)}
    timed = list(per.values())
    mins = [d["minutes"] for d in timed]
    pooled = {"sheets": len(timed), "ledger_total_usd": sum(float(e.get("cost_usd") or 0.0) for e in led),
              **{f"usd_per_sheet_{s}": _div(sum(d[f"usd_{s}"] for d in timed), len(timed)) for s in MODEL_STAGES},
              "usd_per_sheet_total": _div(sum(d["usd_total"] for d in timed), len(timed)),
              "local_s_per_sheet_median": _q([d.get("local_s", float("nan")) for d in timed], 50),
              "minutes_per_sheet_median": _q(mins, 50), "minutes_per_sheet_min": _q(mins, 0),
              "minutes_per_sheet_max": _q(mins, 100),
              "minutes_api_from_stored_replies": sum(pid in from_replies for pid in per)}
    return pooled, per


# ------------------------------------------------------------------ outputs
def _f(v, d=3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    return f"{v:.{d}f}" if isinstance(v, (float, np.floating)) else str(v)


def _nan_to_none(o):
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


CANVAS_HEAD = ("| state | plans | boundary | door | window | room | mIoU | mIoU 95 % CI | plan mIoU median [IQR] | "
               "room F1 | door F1 | window F1 | name acc. (n) | unlabelled left unnamed (n) |")


def canvas_row(state: str, p: dict, n_all: int) -> str:
    if not p.get("n"):
        return f"| {state} | 0 of {n_all} |" + " - |" * 12
    lo, hi = p["miou_ci95"]
    a, b = p["plan_miou_iqr"]
    return (f"| {state} | {p['n']} of {n_all} | " + " | ".join(_f(p["iou"][c]) for c in CLASSES)
            + f" | {_f(p['miou'])} | [{_f(lo)}, {_f(hi)}] | {_f(p['plan_miou_median'])} [{_f(a)}, {_f(b)}] | "
            f"{_f(p['room']['f1'])} | {_f(p['door']['f1'])} | {_f(p['window']['f1'])} | "
            f"{_f(p['name_accuracy'])} ({p['names_compared']}) | {_f(p['unlabelled_left_unnamed'])} "
            f"({p['unlabelled_matched']}) |")


IFC_HEAD = ("| sheets | wall recall | wall precision | placement | thickness within tol | axis offset median / p90 / max "
            "mm | thickness err median / p90 / max mm | door F1 | window F1 | host acc. | space F1 | space name acc. | "
            "storeys right | scale err median / max % | curtain recall (n) | below-cut recall (n) | fully correct |")


def ifc_row(q: dict) -> str:
    a, t = q["axis_offset_mm"], q["thickness_err_mm"]
    return (f"| {q['n']} | {_f(q['wall_recall'])} | {_f(q['wall_precision'])} | {_f(q['placement_share'])} | "
            f"{_f(q['thickness_within_tol'])} | {_f(a['median'], 1)} / {_f(a['p90'], 1)} / {_f(a['max'], 1)} | "
            f"{_f(t['median'], 1)} / {_f(t['p90'], 1)} / {_f(t['max'], 1)} | {_f(q['door_f1'])} | "
            f"{_f(q['window_f1'])} | {_f(q['host_accuracy'])} | {_f(q['space_f1'])} | {_f(q['space_name_accuracy'])} | "
            f"{q['storeys_ok']} of {q['n']} | {_f(q['scale_error_abs_pct_median'], 2)} / "
            f"{_f(q['scale_error_abs_pct_max'], 2)} | {_f(q['curtain_recall'])} ({q['curtain_n']}) | "
            f"{_f(q['below_cut_recall'])} ({q['below_cut_n']}) | {q['fully_correct']} of {q['n']} |")


COST_HEAD = ("| sheets | USD detect | USD trace | USD refine | USD one call | USD total | ledger total USD | "
             "minutes median [min, max] | local s median |")


def cost_row(c: dict) -> str:
    return (f"| {c['sheets']} | " + " | ".join(_f(c[f"usd_per_sheet_{s}"], 4) for s in MODEL_STAGES)
            + f" | {_f(c['usd_per_sheet_total'], 4)} | {_f(c['ledger_total_usd'], 4)} | "
            f"{_f(c['minutes_per_sheet_median'], 2)} [{_f(c['minutes_per_sheet_min'], 2)}, "
            f"{_f(c['minutes_per_sheet_max'], 2)}] | {_f(c['local_s_per_sheet_median'], 1)} |")


def _cluster_words(S: dict) -> str:
    lev = {S["pooled"][st].get("bootstrap_cluster") for st in S["states"] if S["pooled"][st].get("n")} - {None}
    return " and ".join(sorted(f"{x}s" for x in lev)) or "plans"


def markdown(S: dict, vres: dict | None) -> str:
    n_all = S["n_manifest"]
    L = [f"# Scores of run {S['run']}", "",
         f"Generated by `code/l5/scripts/score_run.py`. Manifest `{Path(S['manifest']).name}` ({n_all} plans); "
         f"ground truth from each row's gt_dir. Canvas scores pooled over plans (canvas-1024-v1); mIoU interval: "
         f"bootstrap resampling {_cluster_words(S)}, {RESAMPLES} resamples, seed {SEED} (the plan-level interval is "
         f"miou_ci95_sheet in summary.json). Name accuracy: matched rooms, normalised printed label "
         f"(label source: {S['label_source']}).", "", "## Canvas, pooled per state", "", CANVAS_HEAD,
         "|" + "---|" * 14]
    L += [canvas_row(s, S["pooled"][s], n_all) for s in S["states"]]
    ru = S.get("rooms_unscorable") or {}
    if ru.get("n"):
        L += ["", "## Plans without a ground-truth space", "",
              f"{ru['n']} plans have a label with no space polygon and cannot be scored on rooms: they are left out "
              f"of the room-class pooled IoU, room F1 and name accuracy, and their per-plan mean IoU averages the "
              f"boundary, door and window classes (per_plan.csv column rooms_unscorable): " + ", ".join(ru["plans"]) + "."]
    ri = S.get("room_ignore") or {}
    if ri.get("sheets_with_mask"):
        L += ["", "## Room ignore regions", "",
              f"{ri['sheets_with_mask']} sheets carry a room ignore mask (storeys with spaces_complete false in "
              f"data/rendered_quality.json): the drawn interior without a ground-truth space is left out of the room "
              f"IoU, and predicted rooms with more than half of their area inside it are set aside before the room "
              f"match. Predicted rooms set aside: " + ", ".join(f"{st} {n}" for st, n in ri["rooms_ignored"].items())
              + f"; built spaces set aside at the IFC level: {ri['spaces_ignored']}; verified rooms tagged drawn but "
              f"unlabelled: {ri['verify_rooms_ignored']}.", "",
              "| plan | mask px | " + " | ".join(f"{st} rooms set aside" for st in S["states"])
              + " | IFC spaces set aside | verified rooms set aside |", "|" + "---|" * (len(S["states"]) + 4)]
        for pid, d in ri["per_plan"].items():
            L.append(f"| {pid} | {d.get('room_ignore_px', 0)} | "
                     + " | ".join(str(d.get(f"{st}.rooms_ignored", "-")) for st in S["states"])
                     + f" | {d.get('ifc.spaces_ignored', '-')} | {d.get('verify.rooms_ignored', '-')} |")
    if S["ifc"].get("n"):
        L += ["", "## IFC level, pooled (main wall group; tolerance max(25 mm, one sheet pixel); fully correct as "
              "defined in l5/eval/ifc_level.py)", "", IFC_HEAD, "|" + "---|" * 17, ifc_row(S["ifc"])]
        ep = S["ifc"].get("axis_offset_endpoint_mm_supplementary") or {}
        if ep:
            L += ["", f"Axis offset: mean perpendicular distance along the matched overlap. "
                      f"Supplementary end-point offset (larger end-point distance), median / p90 / max: "
                      f"{_f(ep.get('median'), 1)} / {_f(ep.get('p90'), 1)} / {_f(ep.get('max'), 1)} mm."]
        dv = S["ifc"].get("axis_offset_mm_delivered") or {}
        if dv:
            L += ["", f"As delivered (offsets and thickness errors converted with the scale the IFC file "
                      f"carries): axis offset median / p90 {_f(dv.get('median'), 1)} / {_f(dv.get('p90'), 1)} mm; "
                      f"placement {_f(S['ifc'].get('placement_delivered'))}; thickness within tolerance "
                      f"{_f(S['ifc'].get('thickness_within_tol_delivered'))}."]
        q = S["ifc"]
        if "walls_unmatched_gt_n" in q:
            L += ["", f"Completeness (main wall group, counts summed over sheets): {q['walls_matched_n']} of "
                      f"{q['walls_gt_n']} ground-truth walls matched (wall recall {_f(q['wall_recall'])}), "
                      f"{q['walls_supported_n']} of {q['walls_built_n']} built walls supported (wall precision "
                      f"{_f(q['wall_precision'])}); unmatched ground-truth walls per sheet mean "
                      f"{_f(q['walls_unmatched_gt_per_sheet_mean'], 1)}, extra built walls per sheet mean "
                      f"{_f(q['walls_extra_built_per_sheet_mean'], 1)}. Doors and windows together: precision "
                      f"{_f(q['opening_precision'])}, recall {_f(q['opening_recall'])}, F1 {_f(q['opening_f1'])}. "
                      f"Host accuracy over {q['host_scored_n']} matched openings with a ground-truth host; correct-host "
                      f"recall {_f(q['host_correct_recall'])} over {q['host_all_n']} ground-truth openings with a host.",
                  "", "Tolerance sweep (max(tol, one sheet pixel), true scale): " + "; ".join(
                      f"{k} mm placement {_f(v['placement'])}, thickness within {_f(v['thickness_within_tol'])}"
                      for k, v in q.get("tolerance_sweep", {}).items()) + "."]
    if vres is not None:
        from l5.eval.verification import summary_markdown
        L += ["", summary_markdown(vres, "Verification against ground truth").replace("# Verification", "## Verification", 1)]
    has_cost = "usd_per_sheet_total" in S["cost"]
    if has_cost:
        L += ["## Cost and time per sheet (complete plans; mean USD by stage; minutes = API plus local seconds)", "",
              COST_HEAD, "|" + "---|" * 9, cost_row(S["cost"])]
    P = S["per_plan"]
    last = S["states"][-1]
    L += ["", "## Per plan: mIoU per state", "", "| plan | " + " | ".join(S["states"]) + " |",
          "|" + "---|" * (len(S["states"]) + 1)]
    for pid, d in P.items():
        L.append(f"| {pid} | " + " | ".join(_f(d.get(f"{s}.miou")) for s in S["states"]) + " |")
    L += ["", f"## Per plan, state {last}", "", "| plan | boundary | door | window | room | mIoU | room F1 | door F1 | "
          "window F1 | names right / compared |", "|" + "---|" * 10]
    for pid, d in P.items():
        if f"{last}.miou" not in d:
            L.append(f"| {pid} |" + " - |" * 9)
            continue
        L.append(f"| {pid} | " + " | ".join(_f(d[f"{last}.{c}_iou"]) for c in CLASSES)
                 + f" | {_f(d[f'{last}.miou'])} | {_f(d[f'{last}.room_f1'])} | {_f(d[f'{last}.door_f1'])} | "
                 f"{_f(d[f'{last}.window_f1'])} | {d[f'{last}.names_correct']} / {d[f'{last}.names_compared']} |")
    if S["ifc"].get("n"):
        L += ["", "## Per plan, IFC level", "", "| plan | wall recall | wall precision | placement | thickness within "
              "tol | axis offset max mm | thickness err max mm | door F1 | window F1 | host acc. | space F1 | scale err % "
              "| fully correct |", "|" + "---|" * 13]
        for pid, d in P.items():
            if "ifc.placement" in d:
                L.append(f"| {pid} | {_f(d['ifc.wall_recall'])} | {_f(d['ifc.wall_precision'])} | {_f(d['ifc.placement'])} | "
                         f"{_f(d['ifc.thickness_within_tol'])} | {_f(d['ifc.axis_offset_max_mm'], 1)} | "
                         f"{_f(d['ifc.thickness_err_max_mm'], 1)} | {_f(d['ifc.door_f1'])} | {_f(d['ifc.window_f1'])} | "
                         f"{_f(d['ifc.host_accuracy'])} | {_f(d['ifc.space_f1'])} | {_f(d['ifc.scale_error_pct'], 2)} | "
                         f"{d['ifc.fully_correct']} |")
    if vres is not None:
        L += ["", "## Per plan, verification: review list against wrong elements", "",
              "| plan | elements | wrong | review list (flags + boxes) | wrong on list | share found | true misses | found |",
              "|" + "---|" * 8]
        for pid, d in P.items():
            if "verify.review_list_length" in d:
                L.append(f"| {pid} | {d['verify.elements']} | {d['verify.wrong']} | {d['verify.review_list_length']} "
                         f"({d['verify.flags']} + {d['verify.boxes']}) | {d['verify.wrong_on_list']} | "
                         f"{_f(d['verify.share_wrong_found'])} | {d['verify.true_misses']} | {d['verify.true_misses_found']} |")
    if has_cost:
        L += ["", "## Per plan, cost and time", "", "| plan | USD detect | USD trace | USD refine | USD one call | "
              "USD total | calls | minutes |", "|" + "---|" * 8]
        for pid, d in P.items():
            L.append(f"| {pid} | " + " | ".join(_f(d.get(f"cost.usd_{s}"), 4) for s in MODEL_STAGES)
                     + f" | {_f(d.get('cost.usd_total'), 4)} | {d.get('cost.calls', 0)} | {_f(d.get('cost.minutes'), 2)} |")
    if S["missing"]:
        L += ["", f"Plans with something missing: {len(S['missing'])} (see missing.txt)."]
    if S["errors"]:
        L += ["", "Scoring errors:", *[f"- {e}" for e in S["errors"]]]
    return "\n".join(L) + "\n"


def parse_failures(keys, run_dir: Path) -> dict[str, int]:
    """Per plan: model calls whose reply did not give a JSON object.  The cost ledger has one record per call
    with its attempt number, and a call is retried only when its reply did not parse or was not complete
    (l5.model.calls.call_json), so every attempt-2 record means one failed attempt 1; a failed final attempt
    is read from the stored reply file raw/<key>/<stage>.json (`parsed` null).  Ledger stages of a plan that
    have no reply file count their attempt-2 records only."""
    pid_of = {v: k for k, v in keys.items() if v}
    out = {pid: 0 for pid, k in keys.items() if k}
    stages: dict[str, set] = {pid: set() for pid in out}
    for e in _jsonl(run_dir / "cost_ledger.jsonl"):
        pid = pid_of.get(e.get("plan"))
        if pid is None:
            continue
        stages[pid].add(str(e.get("stage", "")))
        if int(e.get("attempt") or 1) > 1:
            out[pid] += 1
    for pid, sts in stages.items():
        for st in sts:
            f = run_dir / "raw" / keys[pid] / f"{st}.json"
            if f.exists():
                try:
                    d = json.loads(f.read_text())
                except ValueError:
                    continue
                if d.get("parsed") is None and d.get("calls"):
                    out[pid] += 1
    return out


def ifc_counts(s: dict) -> dict:
    """The counts behind one sheet's IFC-level shares, so that any group of sheets pools exactly: main-group
    walls (ground truth, built, matched, supported, placed and thickness within tolerance), the sum of
    |thickness error| (mm) times ground-truth length (sheet px) over matched main walls and that summed length
    (thickness MAE of a group = sum / sum), door and window matches, correctly hosted openings, space matches
    with their summed IoU and names, curtain and below-cut matches."""
    w, o, sp, g = s["walls"], s["openings"], s["spaces"], s["groups"]
    return {"ifc.walls_gt_n": w["n_gt"], "ifc.walls_built_n": w["n_built"], "ifc.walls_matched_n": w["matched"],
            "ifc.walls_supported_n": w["supported_n"], "ifc.walls_placed_n": w["placed_n"],
            "ifc.walls_thickness_ok_n": w["thickness_within_tol_n"],
            "ifc.thickness_abserr_length_sum": float(w["thickness_err_mm_length_sum"]),
            "ifc.thickness_matched_length_px": float(w["matched_length_px"]),
            "ifc.door_tp": o["door"]["tp"], "ifc.door_n_gt": o["door"]["n_gt"], "ifc.door_n_built": o["door"]["n_built"],
            "ifc.window_tp": o["window"]["tp"], "ifc.window_n_gt": o["window"]["n_gt"],
            "ifc.window_n_built": o["window"]["n_built"],
            "ifc.openings_overlap_n": o["door"]["tp"] + o["window"]["tp"],
            "ifc.host_ok_n": s["host_ok"], "ifc.host_scored_n": s["host_scored"],
            "ifc.space_tp": sp["tp"], "ifc.space_n_gt": sp["n_gt"], "ifc.space_n_built": sp["n_built"],
            "ifc.space_iou_sum": float(sp["iou_sum"]), "ifc.space_names_ok_n": sp["names_ok"],
            "ifc.space_names_scored_n": sp["names_scored"],
            "ifc.curtain_matched_n": g["curtain"]["matched"], "ifc.curtain_n_gt": g["curtain"]["n_gt"],
            "ifc.below_cut_matched_n": g["below_cut"]["matched"], "ifc.below_cut_n_gt": g["below_cut"]["n_gt"]}


def _ign_order(k: str) -> tuple:
    return (k != "room_ignore_px", not k.endswith(".rooms_ignored") or k.startswith("verify."), k.startswith("verify."), k)


PER_WALL_FIELDS = ("run", "plan_id", "gt_wall_id", "built_wall_id", "group", "offset_mm", "thickness_err_mm",
                   "length_px", "offset_end_mm", "skew_deg", "offset_mm_delivered", "thickness_err_mm_delivered")


def score_run(run: str, manifest: str | Path, states: list[str], runs_root: str | Path = RUNS_DIR,
              out: str | Path | None = None, plans: set[str] | None = None, canvas_only: bool = False,
              cluster: str = "auto") -> dict:
    """Score the run over the manifest rows (only the plan ids in `plans` when given); with canvas_only the
    IFC level, the verification and the cost are skipped (a state of the run scored on its own, such as the
    trace state as the no-refinement ablation).  cluster: the resampling unit of the mIoU interval
    (l5.eval.clustered: auto = buildings for rendered sheets and plans for scans; none = plans or sheets)."""
    run_dir = Path(runs_root) / run
    out = Path(out) if out else RESULTS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    if plans is not None:
        rows = [r for r in rows if r["plan_id"] in plans]
    for r in rows:
        if not r.get("gt_dir"):
            raise SystemExit(f"{r['plan_id']}: the manifest has no gt_dir")
    keys = resolve_keys(rows, run_dir)
    printed_all = json.loads(PRINTED_LABELS.read_text())["plans"] if PRINTED_LABELS.exists() else {}
    printed = {k: v for k, v in printed_all.items() if any(Path(r["gt_dir"]).name == k for r in rows)} or None
    per: dict[str, dict] = {r["plan_id"]: {"key": keys[r["plan_id"]]} for r in rows}
    pooled, missing, errors = {}, {r["plan_id"]: [] for r in rows}, []
    ign_cols: dict[str, dict] = {}               # room ignore regions: written after every other column
    unscorable: dict[str, int] = {}              # plans whose label lists no space (one column, written last)
    name_cls: dict[str, dict] = {}               # class accuracy counts: written after every other column
    for s in states:
        p, pp = score_state(rows, keys, run_dir, s, printed, out / "pred_cache", cluster)
        pooled[s] = p
        for pid in p["missing"]:
            missing[pid].append(f"state {s}")
        for pid, d in pp.items():
            ign_cols.setdefault(pid, {})[f"{s}.rooms_ignored"] = d.pop("rooms_ignored")
            unscorable[pid] = d.pop("rooms_unscorable")
            for k, v in d.pop("_class").items():
                name_cls.setdefault(pid, {})[f"{s}.{k}"] = v
            per[pid].update({f"{s}.{k}": v for k, v in d.items()})
    ifc, ifc_per, ifc_missing = score_ifc_run(rows, keys, run_dir) if not canvas_only else ({"n": 0}, {}, [])
    for pid in ifc_missing:
        missing[pid].append("ifc")
    extra: dict[str, dict] = {r["plan_id"]: {} for r in rows}
    late: dict[str, dict] = {}                   # axis-offset columns: written last
    compl: dict[str, dict] = {}                  # IFC completeness and tolerance sweep: written after every other column
    delivered: dict[str, dict] = {}              # as-delivered counts: written after `late`
    wall_rows = []
    for pid, s in ifc_per.items():
        if "error" in s:
            errors.append(f"{pid} IFC: {s['error']}")
            continue
        extra[pid].update(ifc_counts(s))
        late.setdefault(pid, {})["ifc.skew_deg_median"] = s["walls"]["skew_deg"]["median"]
        delivered[pid] = {"ifc.walls_placed_delivered_n": s["walls"]["placed_delivered_n"],
                          "ifc.walls_thickness_ok_delivered_n": s["walls"]["thickness_within_tol_delivered_n"]}
        ign_cols.setdefault(pid, {})["ifc.spaces_ignored"] = s["spaces"]["ignored"]
        compl[pid] = completeness_columns(s)
        for e in s.pop("matched_walls"):
            wall_rows.append([run, pid, e["gt_id"], e["built_globalid"], e["group"], _f(e["axis_offset_mm"]),
                              _f(e["thickness_err_mm"]) if e["thickness_err_mm"] is not None else "",
                              _f(e["length_px"]), _f(e["offset_end_mm"]), _f(e["skew_deg"], 4),
                              _f(e["axis_offset_mm_delivered"]),
                              _f(e["thickness_err_mm_delivered"]) if e["thickness_err_mm_delivered"] is not None else ""])
        w = s["walls"]
        per[pid].update({"ifc.wall_recall": w["recall"], "ifc.wall_precision": w["precision"],
                         "ifc.placement": w["placement_share"], "ifc.thickness_within_tol": w["thickness_share_within_tol"],
                         "ifc.axis_offset_max_mm": w["axis_offset_mm"]["max"],
                         "ifc.axis_offset_median_mm": w["axis_offset_mm"]["median"],
                         "ifc.thickness_err_max_mm": w["thickness_err_mm"]["max"],
                         "ifc.door_f1": s["openings"]["door"]["f1"], "ifc.window_f1": s["openings"]["window"]["f1"],
                         "ifc.host_accuracy": s["host_accuracy"], "ifc.space_f1": s["spaces"]["f1"],
                         "ifc.scale_error_pct": s["scale_error_pct"], "ifc.storeys_ok": s["storeys"]["ok"],
                         "ifc.fully_correct": int(s["fully_correct"])})
    vres, vper, vmissing, verrors = (score_verify_run(rows, keys, run_dir) if not canvas_only
                                     else (None, {}, [], []))
    errors += verrors
    for pid in vmissing:
        missing[pid].append("verification report")
    for pid, d in vper.items():
        ign_cols.setdefault(pid, {})["verify.rooms_ignored"] = d.pop("_rooms_ignored", 0)
        per[pid].update({f"verify.{k}": v for k, v in d.items()})
    cost, cper = (cost_time(rows, keys, run_dir, {pid for pid, v in missing.items() if not v}) if not canvas_only
                  else ({"sheets": 0}, {}))
    for pid, d in cper.items():
        per[pid].update({f"cost.{k}": v for k, v in d.items()})
    pf = parse_failures(keys, run_dir)
    for pid in cper:
        extra[pid]["cost.parse_failures"] = pf.get(pid, 0)
    masks = {r["plan_id"]: room_ignore(Path(r["gt_dir"])) for r in rows}
    for pid, m in masks.items():
        ign_cols.setdefault(pid, {})["room_ignore_px"] = int(m.sum()) if m is not None else 0
    room_ign = {"rule": "interior without a ground-truth space on storeys with spaces_complete false "
                        "(data/rendered_quality.json) is ignored for the room class",
                "sheets_with_mask": sum(m is not None for m in masks.values()),
                "rooms_ignored": {st: pooled[st].get("rooms_ignored", 0) for st in states},
                "spaces_ignored": sum(d.get("ifc.spaces_ignored", 0) for d in ign_cols.values()),
                "verify_rooms_ignored": sum(d.get("verify.rooms_ignored", 0) for d in ign_cols.values()),
                "per_plan": {pid: ign_cols[pid] for pid, m in masks.items() if m is not None}}
    for pid in per:
        late.setdefault(pid, {})["rooms_unscorable"] = unscorable.get(pid, "")
    rooms_unsc = {"rule": "a plan whose label lists no space polygon is left out of the room-class pooled "
                          "intersection and union, room F1 and name accuracy; its per-plan mean IoU averages the "
                          "boundary, door and window classes",
                  "plans": sorted(pid for pid, v in unscorable.items() if v),
                  "n": sum(1 for v in unscorable.values() if v)}
    S = {"run": run, "run_dir": str(run_dir), "manifest": str(manifest), "n_manifest": len(rows), "states": states,
         "label_source": "data/cubicasa_printed_labels.json" if printed else "gt/rooms.json names",
         "pooled": pooled, "ifc": ifc, "cost": cost, "per_plan": per,
         "verification": None if vres is None else {k: v for k, v in vres.items() if k not in ("rows", "missed_rows")},
         "missing": {k: v for k, v in missing.items() if v}, "errors": errors,
         "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "cluster": cluster if CLUSTER_MAP is None else
                       f"map:{CLUSTER_MAP_LEVEL}"}, "room_ignore": room_ign,
         "rooms_unscorable": rooms_unsc}
    (out / "summary.json").write_text(json.dumps(_nan_to_none(S), indent=1, default=str))
    (out / "summary.md").write_text(markdown(S, vres))
    # the columns written before the sheet counts keep their order; the counts follow them
    cols = list(dict.fromkeys(k for d in per.values() for k in d))
    cols += [c for c in dict.fromkeys(k for d in extra.values() for k in d) if c not in cols]
    cols += [c for c in dict.fromkeys(k for d in ign_cols.values() for k in sorted(d, key=_ign_order)) if c not in cols]
    cols += [c for c in dict.fromkeys(k for d in late.values() for k in d) if c not in cols]
    cols += [c for c in dict.fromkeys(k for d in delivered.values() for k in d) if c not in cols]
    cols += [c for c in dict.fromkeys(k for d in name_cls.values() for k in d) if c not in cols]
    gcols: dict[str, dict] = {}                  # thickness-guard counts of the final state: written last
    for pid, key in keys.items():
        g = guard_counts(run_dir, key, states[-1]) if states else None
        if g is not None and f"{states[-1]}.miou" in per[pid]:      # plans whose final state was scored
            gcols[pid] = g
    if gcols:
        G_ = list(gcols.values())
        el = sum(g["guard.eligible_n"] for g in G_)
        S["guard"] = {"state": states[-1], "plans": len(G_), "walls": sum(g["guard.walls_n"] for g in G_),
                      "eligible": el, "replaced": sum(g["guard.replaced_n"] for g in G_),
                      "replaced_eligible": sum(g["guard.replaced_eligible_n"] for g in G_),
                      "replaced_share_of_eligible": _div(sum(g["guard.replaced_eligible_n"] for g in G_), el),
                      "rule": "eligible = guard path not 'fallback*' and not 'kept_curtain' (a valid band "
                              "measurement); replaced = thickness_source 'measured'"}
        (out / "summary.json").write_text(json.dumps(_nan_to_none(S), indent=1, default=str))
    cols += [c for c in dict.fromkeys(k for d in compl.values() for k in d) if c not in cols]
    cols += [c for c in dict.fromkeys(k for d in gcols.values() for k in d) if c not in cols]
    full = {pid: {**per[pid], **extra[pid], **ign_cols.get(pid, {}), **late.get(pid, {}), **delivered.get(pid, {}),
                  **name_cls.get(pid, {}), **compl.get(pid, {}), **gcols.get(pid, {})} for pid in per}
    with open(out / "per_plan.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["plan_id", *cols])
        for pid, d in full.items():
            w.writerow([pid, *[_f(d.get(c), 6) if isinstance(d.get(c), float) else d.get(c, "") for c in cols]])
    with open(out / "per_wall.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PER_WALL_FIELDS)
        w.writerows(wall_rows)
    (out / "missing.txt").write_text("".join(f"{pid}\t{', '.join(v)}\n" for pid, v in S["missing"].items()))
    return S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--states", default="trace,refine2,guarded")
    ap.add_argument("--runs-root", default=str(RUNS_DIR))
    ap.add_argument("--out", default=None, help="output folder (default results/<run>/)")
    ap.add_argument("--plans", default=None, help="file of plan ids (one per line): score only these manifest rows")
    ap.add_argument("--canvas-only", action="store_true", help="skip the IFC level, verification and cost")
    ap.add_argument("--quality-file", default=None,
                    help="storey quality file for the room ignore regions (default data/rendered_quality.json); "
                         "the holdout group uses data/rendered_holdout/rendered_quality.json")
    ap.add_argument("--cluster", default="auto", choices=LEVELS,
                    help="resampling unit of the bootstrap interval: auto (buildings for rendered sheets, plans for "
                         "scans; default), none (plans or sheets), plan, storey, building")
    ap.add_argument("--cluster-map", default=None,
                    help="TSV with plan_id and a cluster column (--cluster-column): the bootstrap resamples these "
                         "clusters in place of --cluster (e.g. data/external_cvcfp/design_groups.tsv)")
    ap.add_argument("--cluster-column", default="design_group", help="column of --cluster-map (default design_group)")
    a = ap.parse_args(argv)
    global QUALITY_FILE, CLUSTER_MAP, CLUSTER_MAP_LEVEL
    QUALITY_FILE = Path(a.quality_file) if a.quality_file else None
    if a.cluster_map:
        CLUSTER_MAP = read_cluster_map(a.cluster_map, a.cluster_column)
        CLUSTER_MAP_LEVEL = a.cluster_column.replace("_", " ")
    plans = ({ln.strip() for ln in Path(a.plans).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
             if a.plans else None)
    S = score_run(a.run, a.manifest, [s for s in a.states.split(",") if s], a.runs_root, a.out, plans, a.canvas_only,
                  a.cluster)
    out = Path(a.out) if a.out else RESULTS_DIR / a.run
    print(f"{a.run}: {S['n_manifest']} plans, {len(S['missing'])} with something missing; written {out}/summary.md")
    for s in S["states"]:
        print(canvas_row(s, S["pooled"][s], S["n_manifest"]))
    if S["ifc"].get("n"):
        print(ifc_row(S["ifc"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
