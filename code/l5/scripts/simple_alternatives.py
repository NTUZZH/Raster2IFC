"""The simple alternatives to DGWM's wall axis fitting, as evaluated in the paper, and their runner.

Every alternative takes the drawing and a geometry-v1 State (sheet frame, pixels) and returns a refined copy. They
start from the state after stage 1 of DGWM (the thickness measurement, no wall axis fitting, no scale estimate:
`cli.py dgwm --no-fit`, or `cli.py pipeline-from-state` without --fit and --scale-estimate), so they differ from the
wall axis fitting only in how they move walls and set thickness.

Shared conventions (those of the measurement, l5.measure.drafting):
  * sheet coordinates follow the pixel-area convention; images are read with l5.measure.scan.sample_px
    (bilinear, pixel centre at +0.5);
  * a wall of kind 'wall' with thickness > 0 and a non-degenerate axis is refined; curtain walls and railings keep
    their geometry (as in the measurement);
  * stations: l5.measure.drafting._stations with end_skip 0.10 (the middle 80 % of the wall, about 2 px apart, at
    most 200) without the stations inside the plan's doors and windows on the wall line
    (l5.measure.drafting.opening_spans), i.e. the station set of the measurement;
  * darkness D = 1 - grey / 255 minus the sheet's paper level (median D over the sheet), clipped at 0.

Alternatives (parameters as set on the development drawings and used on the test and holdout drawings):
  global_shift  one 2-D translation per drawing, chosen on an integer grid |dx|, |dy| <= R px and refined on a
                0.25 px grid within +-1 px of the best integer shift, maximising an agreement score between the
                predicted wall bands and the drawing; applied to every element (walls, columns, doors, windows,
                rooms). Scores: 'fill' = sum of D at points filling every band; 'edge' = mean D at points on the two
                faces of every band; 'chamfer' = minus the mean distance (px, clipped at 5) from the face points to the
                nearest ink pixel (D >= 0.5). Ties keep the smaller shift.                  Used: mode=chamfer R=6
  centroid_snap per wall, the axis moves along its normal to the D-weighted centroid of the offsets
                u in [-(t/2 + m), t/2 + m] (0.5 px step) over its stations; thickness unchanged.       Used: margin=4
  mask_fit      per wall, at each station the run of wall-class mask samples (0.5 px step) across the wall within
                +-(t/2 + m) that contains u = 0, else the nearest one; runs touching the window edge are not used;
                axis offset = median run centre, thickness = median run width; walls with no run keep their values.
                The mask is the wall class of a segmentation baseline: its 1024 px canvas map (room_seg.png, class 2)
                or a full-resolution map (room_seg_input.png with meta.json: crop, fx, fy).
                                                                  Used: mask=canvas margin=0; mask=fullres margin=4
  paired_edge   per wall, the profile of D across the wall (0.5 px step, averaged over +-8 px along the wall) within
                +-(t/2 + m); the strongest rising edge at u < 0 and the strongest falling edge at u > 0; axis offset =
                their midpoint, thickness = their distance (no stroke model); median over stations; walls with no
                pair keep their values. Variant keep_t=1: only the axis moves.                         Used: margin=6

  python scripts/simple_alternatives.py --manifest ../../data/manifest_r2_full462.tsv --start-run ../../runs/<stage-1 run> \
      --method paired_edge --param margin=6 --out ../../runs/t_paired_edge [--plans <ids.txt>] [--workers 2]
      [--mask-dir <folder of <plan_id>/room_seg.png>]     (mask_fit)
Writes <out>/state/<plan_id>/guarded.json, ifc/<plan_id>/model.ifc and build.json, rec/<plan_id>.json and arm.json;
score with scripts/score_run.py --run <out name> --states guarded. Each refined wall records its change in
guard.simple_alternative.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from l5.measure import drafting  # noqa: E402
from l5.measure.scan import frame, runs, sample_px  # noqa: E402

STATION_P = {"end_skip": 0.10}
STEP = 0.5


def darkness(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """(D with the paper level removed, the paper level)."""
    d = 1.0 - gray.astype(np.float32) / 255.0
    paper = float(np.median(d))
    return np.clip(d - paper, 0.0, 1.0).astype(np.float32), paper


def ordinary(w) -> bool:
    return (w.kind == "wall" and float(w.thickness_px or 0) > 0 and list(w.a[:2]) != list(w.b[:2]))


def openings_of(plan) -> list:
    return [(o.a, o.b) for o in plan.doors + plan.windows if o.a is not None and o.b is not None]


def stations(w, ops) -> tuple[np.ndarray, tuple]:
    a, b, L, u, n = frame(w.a[:2], w.b[:2])
    if u is None:
        return np.zeros(0), (a, b, L, u, n)
    t0 = float(w.thickness_px)
    skip = drafting.opening_spans(a, b, t0, ops)
    return drafting._stations(L, STATION_P, skip), (a, b, L, u, n)


def _move(w, c: float, n: np.ndarray) -> None:
    d = c * n
    w.a = [float(v) for v in np.asarray(w.a[:2], float) + d]
    w.b = [float(v) for v in np.asarray(w.b[:2], float) + d]


def _rec(w, name: str, rec: dict) -> None:
    g = dict(w.guard or {})
    g["simple_alternative"] = {"name": name, **rec}
    w.guard = g


# ------------------------------------------------------------------ (a) global translation
def _band_points(plan, mode: str) -> np.ndarray:
    pts = []
    for w in plan.walls:
        if not ordinary(w):
            continue
        a, b, L, u, n = frame(w.a[:2], w.b[:2])
        t = float(w.thickness_px)
        s = np.arange(0.0, L + 1e-6, 1.0)
        if mode == "edge":
            for side in (-0.5 * t, 0.5 * t):
                pts.append(a[None, :] + s[:, None] * u[None, :] + side * n[None, :])
        else:
            us = np.arange(-0.5 * t, 0.5 * t + 1e-6, 1.0)
            P = a[None, None, :] + s[:, None, None] * u[None, None, :] + us[None, :, None] * n[None, None, :]
            pts.append(P.reshape(-1, 2))
    return np.concatenate(pts, 0) if pts else np.zeros((0, 2))


def _score_shift(D, pts, dx, dy, mode) -> float:
    n = len(pts)
    C = 4096                                   # cv2.remap maps must stay below 32767 columns
    R_ = -(-n // C)
    X = np.zeros(R_ * C)
    Y = np.zeros(R_ * C)
    X[:n], Y[:n] = pts[:, 0] + dx, pts[:, 1] + dy
    v = sample_px(D, X.reshape(R_, C), Y.reshape(R_, C)).ravel()[:n]
    if mode == "chamfer":                      # D is the clipped distance map: smaller is better
        return -float(v.mean())
    return float(v.mean()) if mode == "edge" else float(v.sum())


def chamfer_map(D: np.ndarray, thr: float = 0.5, clip: float = 5.0) -> np.ndarray:
    """Distance (px) of every pixel to the nearest ink pixel (D >= thr), clipped at `clip`."""
    free = (D < thr).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    return np.minimum(dist, clip).astype(np.float32)


def global_shift(gray, state, R: int = 6, mode: str = "edge"):
    D, paper = darkness(gray)
    if mode == "chamfer":
        D = chamfer_map(D)
    out = copy.deepcopy(state)
    recs = []
    for plan in out.plans:
        pts = _band_points(plan, "edge" if mode == "chamfer" else mode)
        if len(pts) == 0:
            recs.append({"plan": plan.plan_id, "dx": 0.0, "dy": 0.0, "n_points": 0})
            continue
        best = None
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                sc = _score_shift(D, pts, dx, dy, mode)
                key = (sc, -(dx * dx + dy * dy))
                if best is None or key > best[0]:
                    best = (key, dx, dy)
        bx, by = best[1], best[2]
        fine = best
        for ddy in np.arange(-1.0, 1.0 + 1e-9, 0.25):
            for ddx in np.arange(-1.0, 1.0 + 1e-9, 0.25):
                x, y = bx + ddx, by + ddy
                if abs(x) > R or abs(y) > R:
                    continue
                sc = _score_shift(D, pts, x, y, mode)
                key = (sc, -(x * x + y * y))
                if key > fine[0]:
                    fine = (key, float(x), float(y))
        dx, dy = float(fine[1]), float(fine[2])
        sc0 = _score_shift(D, pts, 0.0, 0.0, mode)
        shift_plan(plan, dx, dy)
        recs.append({"plan": plan.plan_id, "dx": dx, "dy": dy, "score": fine[0][0], "score0": sc0,
                     "n_points": int(len(pts)), "paper": paper})
    return out, {"global_shift": recs}


def shift_plan(plan, dx: float, dy: float) -> None:
    d = np.array([dx, dy])
    for w in plan.walls:
        w.a = [float(v) for v in np.asarray(w.a[:2], float) + d]
        w.b = [float(v) for v in np.asarray(w.b[:2], float) + d]
        if w.polygon:
            w.polygon = [[float(p[0] + dx), float(p[1] + dy)] for p in w.polygon]
    for o in plan.doors + plan.windows:
        if o.a is not None and o.b is not None:
            o.a = [float(o.a[0] + dx), float(o.a[1] + dy)] + list(o.a[2:])
            o.b = [float(o.b[0] + dx), float(o.b[1] + dy)] + list(o.b[2:])
    for c in plan.columns:
        c.polygon = [[float(p[0] + dx), float(p[1] + dy)] for p in c.polygon]
    for r in plan.rooms:
        r.polygon = [[float(p[0] + dx), float(p[1] + dy)] for p in r.polygon]


# ------------------------------------------------------------------ (b) centroid snapping
def centroid_snap(gray, state, margin: float = 2.0):
    D, paper = darkness(gray)
    out = copy.deepcopy(state)
    n_moved = 0
    for plan in out.plans:
        ops = openings_of(plan)
        for w in plan.walls:
            if not ordinary(w):
                continue
            st, (a, b, L, u, n) = stations(w, ops)
            if st.size == 0:
                continue
            half = 0.5 * float(w.thickness_px) + margin
            offs = np.arange(-half, half + 1e-6, STEP)
            P = a[None, None, :] + st[:, None, None] * u[None, None, :] + offs[None, :, None] * n[None, None, :]
            v = sample_px(D, P[..., 0], P[..., 1])
            s = float(v.sum())
            if s <= 0:
                continue
            c = float((v * offs[None, :]).sum() / s)
            _move(w, c, n)
            _rec(w, "centroid_snap", {"shift_px": round(c, 4), "margin": margin})
            n_moved += 1
    return out, {"n_moved": n_moved, "paper": paper}


# ------------------------------------------------------------------ (c) wall-mask fitting
class MaskFrame:
    """A binary wall mask with its map to the sheet: mask pixel (c, r) covers sheet x in [x0 + c / fx,
    x0 + (c + 1) / fx] and y in [y0 + r / fy, y0 + (r + 1) / fy]."""

    def __init__(self, mask: np.ndarray, x0: float, y0: float, fx: float, fy: float, label: str):
        self.m = mask.astype(bool)
        self.x0, self.y0, self.fx, self.fy, self.label = x0, y0, fx, fy, label

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = np.floor((x - self.x0) * self.fx).astype(np.int64)
        r = np.floor((y - self.y0) * self.fy).astype(np.int64)
        H, W = self.m.shape
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        out = np.zeros(x.shape, bool)
        out[ok] = self.m[r[ok], c[ok]]
        return out


def load_mask_fullres(d: Path) -> MaskFrame:
    meta = json.loads((d / "meta.json").read_text())
    seg = cv2.imread(str(d / "room_seg_input.png"), cv2.IMREAD_UNCHANGED)
    x0, y0 = meta["crop"][0], meta["crop"][1]
    return MaskFrame(seg == 2, x0, y0, meta["fx"], meta["fy"], "input")


def load_mask_canvas(raw_dir: Path, sheet_size: tuple[int, int]) -> MaskFrame:
    seg = cv2.imread(str(raw_dir / "room_seg.png"), cv2.IMREAD_UNCHANGED)
    s = 1024.0 / max(sheet_size)
    return MaskFrame(seg == 2, 0.0, 0.0, s, s, "canvas")


def canvas_from_fullres(d: Path, sheet_size: tuple[int, int]) -> MaskFrame:
    """The canvas map that the stored procedure writes (cubicasa_parser_infer.to_canvas_map: canvas pixel centre
    (c + .5) reads input pixel floor((c + .5 - ox) / fx_c), fx_c = s / fx, ox = x0 s) from a full-resolution map."""
    meta = json.loads((d / "meta.json").read_text())
    seg = cv2.imread(str(d / "room_seg_input.png"), cv2.IMREAD_UNCHANGED)
    W, H = sheet_size
    s = 1024.0 / max(W, H)
    fxc, fyc = s / meta["fx"], s / meta["fy"]
    ox, oy = meta["crop"][0] * s, meta["crop"][1] * s
    cc = np.arange(1024) + 0.5
    ix = np.floor((cc - ox) / fxc).astype(int)
    iy = np.floor((cc - oy) / fyc).astype(int)
    h, w = seg.shape
    can = np.full((1024, 1024), 255, np.uint8)
    okx, oky = (ix >= 0) & (ix < w), (iy >= 0) & (iy < h)
    can[np.ix_(oky, okx)] = seg[np.ix_(iy[oky], ix[okx])]
    return MaskFrame(can == 2, 0.0, 0.0, s, s, "canvas")


def mask_fit(gray, state, mask: MaskFrame, margin: float = 2.0):
    out = copy.deepcopy(state)
    n_fit = n_none = 0
    for plan in out.plans:
        ops = openings_of(plan)
        for w in plan.walls:
            if not ordinary(w):
                continue
            st, (a, b, L, u, n) = stations(w, ops)
            if st.size == 0:
                n_none += 1
                continue
            half = 0.5 * float(w.thickness_px) + margin
            offs = np.arange(-half, half + 1e-6, STEP)
            P = a[None, None, :] + st[:, None, None] * u[None, None, :] + offs[None, :, None] * n[None, None, :]
            M = mask.at(P[..., 0], P[..., 1])
            cs, ws = [], []
            K = len(offs)
            for row in M:
                rr = [(s0, e0) for s0, e0 in runs(row) if s0 > 0 and e0 < K]
                if not rr:
                    continue
                lo_hi = [(offs[s0] - STEP / 2, offs[e0 - 1] + STEP / 2) for s0, e0 in rr]
                near = min(lo_hi, key=lambda x: 0.0 if x[0] <= 0 <= x[1] else min(abs(x[0]), abs(x[1])))
                cs.append(0.5 * (near[0] + near[1]))
                ws.append(near[1] - near[0])
            if not cs:
                n_none += 1
                continue
            c, t = float(np.median(cs)), float(np.median(ws))
            t_before = float(w.thickness_px)
            _move(w, c, n)
            w.thickness_px = t
            _rec(w, "mask_fit", {"shift_px": round(c, 4), "t_before_px": round(t_before, 4), "t_px": round(t, 4),
                                 "n_stations": int(len(st)), "n_runs": len(cs), "margin": margin,
                                 "mask": mask.label})
            n_fit += 1
    return out, {"n_fit": n_fit, "n_none": n_none, "mask": mask.label}


# ------------------------------------------------------------------ (d) paired edges
def paired_edge(gray, state, margin: float = 2.0, along: float = 8.0, keep_thickness: bool = False):
    D, paper = darkness(gray)
    out = copy.deepcopy(state)
    n_fit = n_none = 0
    alo = np.arange(-along, along + 1e-6, 1.0)
    for plan in out.plans:
        ops = openings_of(plan)
        for w in plan.walls:
            if not ordinary(w):
                continue
            st, (a, b, L, u, n) = stations(w, ops)
            if st.size == 0:
                n_none += 1
                continue
            half = 0.5 * float(w.thickness_px) + margin
            offs = np.arange(-half, half + 1e-6, STEP)
            P = (a[None, None, None, :] + (st[:, None, None, None] + alo[None, :, None, None]) * u
                 + offs[None, None, :, None] * n)
            prof = sample_px(D, P[..., 0].reshape(-1, len(offs)), P[..., 1].reshape(-1, len(offs)))
            prof = prof.reshape(len(st), len(alo), len(offs)).mean(1)
            g = np.gradient(prof, STEP, axis=1)
            left, right = offs < 0, offs > 0
            cs, ws = [], []
            for gi in g:
                il = np.flatnonzero(left)[int(np.argmax(gi[left]))]
                ir = np.flatnonzero(right)[int(np.argmin(gi[right]))]
                if gi[il] <= 0 or gi[ir] >= 0:
                    continue
                cs.append(0.5 * (offs[il] + offs[ir]))
                ws.append(offs[ir] - offs[il])
            if not cs:
                n_none += 1
                continue
            c, t = float(np.median(cs)), float(np.median(ws))
            t_before = float(w.thickness_px)
            _move(w, c, n)
            if not keep_thickness:              # diagnostic variant: the axis moves, the thickness stays
                w.thickness_px = t
            _rec(w, "paired_edge", {"shift_px": round(c, 4), "t_before_px": round(t_before, 4), "t_px": round(t, 4),
                                    "n_stations": int(len(st)), "n_pairs": len(cs), "margin": margin})
            n_fit += 1
    return out, {"n_fit": n_fit, "n_none": n_none, "paper": paper}


# ------------------------------------------------------------------ runner
def read_manifest(path: Path) -> dict:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    return {r["plan_id"]: r for r in (dict(zip(head, ln.split("\t"))) for ln in lines[1:])}


def parse_params(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = float(v) if "." in v else int(v)
        except ValueError:
            pass
        out[k] = v
    return out


def apply(method: str, gray: np.ndarray, st, params: dict, mask_dir: Path | None = None, pid: str | None = None):
    """(refined State, info) of one alternative on one drawing."""
    if method == "global_shift":
        return global_shift(gray, st, R=int(params.get("R", 6)), mode=params.get("mode", "edge"))
    if method == "centroid_snap":
        return centroid_snap(gray, st, margin=float(params.get("margin", 2.0)))
    if method == "paired_edge":
        return paired_edge(gray, st, margin=float(params.get("margin", 2.0)),
                           keep_thickness=bool(int(params.get("keep_t", 0))))
    if method == "mask_fit":
        if mask_dir is None:
            raise SystemExit("mask_fit needs --mask-dir")
        H, W = gray.shape
        mask = (load_mask_fullres(mask_dir / pid) if params.get("mask") == "fullres"
                else load_mask_canvas(mask_dir / pid, (W, H)))
        return mask_fit(gray, st, mask, margin=float(params.get("margin", 2.0)))
    raise ValueError(method)


def one(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    from l5.build import build_ifc
    from l5.io import load_sheet
    from l5.state import load_state, save_state
    pid, image, start, out_dir, method, params, mask_dir = job
    t0 = time.time()
    st = load_state(start)
    rec = {"plan_id": pid, "method": method, "params": params}
    if method == "start":
        out = st
    else:
        out, info = apply(method, load_sheet(image).gray, st, params, Path(mask_dir) if mask_dir else None, pid)
        rec["info"] = info
    sp = out_dir / "state" / pid / "guarded.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    save_state(out, sp)
    build_ifc(out, out_dir / "ifc" / pid / "model.ifc")
    rec["seconds"] = round(time.time() - t0, 2)
    (out_dir / "rec").mkdir(exist_ok=True)
    (out_dir / "rec" / f"{pid}.json").write_text(json.dumps(rec, default=str))
    return pid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Apply one simple alternative to the stage-1 states of a run and build "
                                             "the IFC model of each drawing.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--start-run", required=True, help="run folder with state/<plan_id>/guarded.json after stage 1")
    ap.add_argument("--method", required=True, choices=("start", "global_shift", "centroid_snap", "mask_fit",
                                                        "paired_edge"))
    ap.add_argument("--param", nargs="*", default=[], help="k=v parameters (see the module docstring)")
    ap.add_argument("--out", required=True, help="output run folder")
    ap.add_argument("--plans", default=None, help="plan ids (default: every row of the manifest with a start state)")
    ap.add_argument("--mask-dir", default=None, help="mask_fit: folder of <plan_id>/ mask files")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    rows = read_manifest(Path(a.manifest))
    start = Path(a.start_run) / "state"
    ids = (Path(a.plans).read_text().split() if a.plans
           else [k for k in rows if (start / k / "guarded.json").exists()])
    out_dir = Path(a.out)
    if (out_dir / "arm.json").exists():
        raise SystemExit(f"{out_dir} exists; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    params = parse_params(a.param)

    def img(r):
        p = Path(r["image"])
        return str(p if p.is_absolute() else ROOT / p)
    jobs = [(pid, img(rows[pid]), str(start / pid / "guarded.json"), out_dir, a.method, params, a.mask_dir)
            for pid in ids]
    t0 = time.time()
    done, errors = [], {}
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        futs = {ex.submit(one, j): j[0] for j in jobs}
        for f, pid in futs.items():
            try:
                done.append(f.result())
            except Exception as e:  # noqa: BLE001  one drawing's failure must not stop the others
                errors[pid] = f"{type(e).__name__}: {e}"
    meta = {"method": a.method, "params": params, "n": len(jobs), "done": len(done), "errors": errors,
            "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "arm.json").write_text(json.dumps(meta, indent=1))
    print(f"{out_dir.name}: {len(done)}/{len(jobs)} built, {len(errors)} errors, {meta['seconds']} s")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
