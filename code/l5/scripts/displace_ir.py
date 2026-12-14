"""Controlled displacement sets: reference IRs with every wall moved across its band and its thickness rescaled.

The test generator of the capture-range analysis of DGWM. For a rendered drawing, the reference state (gt/state.json,
sheet pixels) becomes an interpretation (IR) in which every wall is moved along its normal by d drawn band widths and
its thickness is set to f t_ref + w_s; doors, windows, rooms, columns, element ids and the scale stay as in the
reference. Measuring these IRs with DGWM (cli.py pipeline-from-state, the full flags) and scoring the built models
gives the residual wall offset as a function of the initial displacement.

Definitions
  band width  b = t_ref + w_s, the drawn width of an outlined wall band: the renderer draws a 0.50 mm outline centred
              on each polygon edge, so the visible band exceeds the thickness by one stroke (w_s = 0.50 mm at 300 dpi
              = 5.906 px).
  normal      n = (-u_y, u_x), u = (b - a) / |b - a|, the left normal of the axis a -> b (sheet pixels, y down).
  side        +1 or -1 per wall, drawn once per drawing from numpy default_rng([20261214, crc32(plan_id)]) in the
              order of the walls in the reference state; a wall keeps its side in every condition and on the
              outlined and the filled render of the same drawing.
Grids (condition label d<d>_f<f>; 'ref' = the reference state unchanged)
  main     ref + d in {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0} x f in {0.5, 1.0, 1.5, 2.0}     (sample S90)
  reduced  ref + d in {0, 0.25, 0.5, 0.75, 1.0, 1.5} x f in {1.0, 2.0}                    (sample F54)
  f1       ref + d in {0, 0.25, 0.5, 0.75, 1.0, 1.5} x f = 1                              (F54, filled renders)
Samples (fixed before any measurement; `samples` rewrites them from the manifests and checks the stored lists)
  S90  the 270 holdout drawings (data/manifest_h1_rendered.tsv) form 90 (building, storey, tier, scale) cells of three
       noise levels; one drawing per cell: within each building the cells are sorted by (storey, tier, scale) and take
       the noise levels (clean, printscan, photocopy) in rotation from an offset drawn per building with
       default_rng(20261027), buildings in alphabetical order.                         -> data/subset_S90_holdout.txt
  F54  for each (tier, scale, noise) cell of the 462 test drawings (data/manifest_r2_full462.tsv), three drawings
       from three different buildings: the buildings of the cell permuted with default_rng(20261027 + cell index), the
       first three taken, and one drawing of each drawn with the same generator. The same 54 drawings are measured on
       their outlined and on their solid-filled render (scripts/render_filled.py).    -> data/subset_F54_test.txt

  python scripts/displace_ir.py samples
  python scripts/displace_ir.py make --manifest ../../data/manifest_h1_rendered.tsv --plans ../../data/subset_S90_holdout.txt \
      --grid main --runs-root ../../runs --prefix s90
      -> ../../runs/s90_<condition>/state/<plan_id>/refine2.json, one source run per condition
  python cli.py pipeline-from-state --source-run s90_d0.5_f1 --source-state refine2 --manifest ../../data/manifest_h1_rendered.tsv \
      --plans ../../data/subset_S90_holdout.txt --run s90_d0.5_f1_dgwm --mode drafting --stages guard,build --fit --scale-estimate
  python scripts/score_run.py --run s90_d0.5_f1_dgwm --manifest ../../data/manifest_h1_rendered.tsv --states guarded --out <dir>
(the filled renders: --manifest <filled manifest of render_filled.py> and --wall-convention filled.)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
sys.path.insert(0, str(CODE))

WS_NOM = 0.50 * 300.0 / 25.4          # renderer outline weight at 300 dpi, px
SIDE_SEED = 20261214
SAMPLE_SEED = 20261027
NOISES = ("clean", "printscan", "photocopy")
DS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FS = (0.5, 1.0, 1.5, 2.0)
GRIDS = {"main": [("ref", None, None)] + [(f"d{d:g}_f{f:g}", d, f) for d in DS for f in FS],
         "reduced": [("ref", None, None)] + [(f"d{d:g}_f{f:g}", d, f) for d in DS[:-1] for f in (1.0, 2.0)],
         "f1": [("ref", None, None)] + [(f"d{d:g}_f1", d, 1.0) for d in DS[:-1]]}
SAMPLES = {"S90": ("data/manifest_h1_rendered.tsv", "data/subset_S90_holdout.txt"),
           "F54": ("data/manifest_r2_full462.tsv", "data/subset_F54_test.txt")}


def read_manifest(path) -> dict:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    return {r["plan_id"]: r for r in (dict(zip(head, ln.split("\t"))) for ln in lines[1:])}


def parts(pid: str) -> dict:
    from l5.eval.clustered import sheet_parts
    return sheet_parts(pid)


def frame(a, b):
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-9:
        return a, b, 0.0, None, None
    u = d / L
    return a, b, L, u, np.array([-u[1], u[0]])


def sides(pid: str, walls) -> dict:
    rng = np.random.default_rng([SIDE_SEED, zlib.crc32(pid.encode())])
    s = rng.integers(0, 2, size=len(walls)) * 2 - 1
    return {w.id: int(v) for w, v in zip(walls, s)}


def make_ir(gst, pid: str, d: float | None, f: float | None, ws: float = WS_NOM):
    """The reference state with every wall moved across by d band widths (side per `sides`) and its thickness set to
    f t_ref + ws; d = None and f = None: the reference state unchanged."""
    st = copy.deepcopy(gst)
    if d is None and f is None:
        return st
    pl = st.plans[0]
    sd = sides(pid, pl.walls)
    for w in pl.walls:
        t_ref = float(w.thickness_px)
        a, b, L, u, n = frame(w.a, w.b)
        if u is not None and d:
            shift = d * (t_ref + ws) * sd[w.id] * n
            w.a = [float(v) for v in a + shift]
            w.b = [float(v) for v in b + shift]
        w.thickness_px = float(f * t_ref + ws)
    return st


def sample_s90(ids: list[str]) -> list[str]:
    cells = defaultdict(dict)
    for pid in ids:
        p = parts(pid)
        cells[(p["building"], int(p["storey"]), p["tier"], int(p["scale"]))][p["noise"]] = pid
    assert all(set(v) == set(NOISES) for v in cells.values()), "a holdout cell lacks a noise level"
    rng = np.random.default_rng(SAMPLE_SEED)
    out = []
    for b in sorted({k[0] for k in cells}):
        off = int(rng.integers(0, 3))
        for i, k in enumerate(sorted(k for k in cells if k[0] == b)):
            out.append(cells[k][NOISES[(i + off) % 3]])
    return out


def sample_f54(ids: list[str]) -> list[str]:
    by = defaultdict(lambda: defaultdict(list))
    for pid in ids:
        p = parts(pid)
        by[(p["tier"], int(p["scale"]), p["noise"])][p["building"]].append(pid)
    out = []
    for ci, cell in enumerate(sorted(by)):
        r = np.random.default_rng(SAMPLE_SEED + ci)
        bs = sorted(by[cell])
        for b in [bs[j] for j in r.permutation(len(bs))[:3]]:
            ds = sorted(by[cell][b])
            out.append(ds[int(r.integers(0, len(ds)))])
    return out


def cmd_samples(a) -> int:
    bad = 0
    for name, (man, lst) in SAMPLES.items():
        ids = list(read_manifest(ROOT / man))
        s = sample_s90(ids) if name == "S90" else sample_f54(ids)
        p = ROOT / lst
        if p.exists() and not a.overwrite:
            same = p.read_text().split() == s
            bad += not same
            print(f"{name}: {len(s)} drawings; equal to {lst}: {same}")
        else:
            p.write_text("\n".join(s) + "\n")
            print(f"{name}: {len(s)} drawings -> {lst}")
    return 1 if bad else 0


def cmd_make(a) -> int:
    from l5.state import load_state, save_state
    man = read_manifest(a.manifest)
    ids = Path(a.plans).read_text().split() if a.plans else list(man)
    if a.grid:
        conds = GRIDS[a.grid]
    else:
        d = None if a.d == "none" else float(a.d)
        f = None if a.f == "none" else float(a.f)
        conds = [("ref" if d is None and f is None else f"d{d:g}_f{f:g}", d, f)]
    root = Path(a.runs_root)
    n = 0
    for cond, d, f in conds:
        run = root / (f"{a.prefix}_{cond}" if a.prefix else cond)
        for pid in ids:
            gt = Path(man[pid]["gt_dir"])
            gt = gt if gt.is_absolute() else ROOT / gt
            gst = load_state(gt / "state.json", validate=False)
            out = run / "state" / pid / "refine2.json"
            if out.exists() and not a.overwrite:
                raise SystemExit(f"{out} exists; pass --overwrite to replace it")
            save_state(make_ir(gst, pid, d, f), out)
            n += 1
        (run / "displacement.json").write_text(json.dumps({"condition": cond, "d_band_widths": d, "f": f,
                                                           "ws_px": WS_NOM, "side_seed": SIDE_SEED,
                                                           "drawings": len(ids)}, indent=1))
        print(f"{run.name}: {len(ids)} IRs")
    print(json.dumps({"conditions": len(conds), "states": n}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("samples", help="write (or check) the S90 and F54 lists from the manifests")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_samples)
    p = sub.add_parser("make", help="write the displaced IRs as source runs for cli.py pipeline-from-state")
    p.add_argument("--manifest", required=True, help="manifest of the rendered drawings (gt_dir column)")
    p.add_argument("--plans", default=None, help="plan ids (default: every row of the manifest)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--grid", choices=tuple(GRIDS), help="every condition of a grid, one source run each")
    g.add_argument("--d", help="one condition: displacement in band widths ('none' with --f none: the reference)")
    p.add_argument("--f", default="1", help="thickness factor of the one condition (default 1)")
    p.add_argument("--runs-root", required=True, help="folder of the source runs")
    p.add_argument("--prefix", default="", help="prefix of the run names (<prefix>_<condition>)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_make)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
