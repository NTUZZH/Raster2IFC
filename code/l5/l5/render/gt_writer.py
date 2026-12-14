"""Ground truth for the rendered benchmark sheets (the render module's ground-truth export).

For one sheet directory ``<building>/storey_<i>/<tier>/<scale>/<noise>/`` written by
``l5.render.benchmark`` (sheet.png or sheet.jpg, map.json, noise.json, render.json), ``write_gt``
writes ``gt/``:

* ``state.json``: the geometry-v1 State built by ``l5.build.state_from_map`` from the sheet's
  map.json and the source IFC (sheet frame of THIS sheet: the noise step has already mapped every
  primitive and the model -> pixel affine of map.json into the noised pixel frame, so the state is
  aligned with the noised image); ``sheet.path`` = the sheet file; ``contract.source`` =
  "ground_truth".
* ``label.png``: the canvas-1024-v1 four-class label of that state from ``l5.raster.render_canvas``,
  the same rasteriser that draws predictions (0 background, 1 boundary, 2 door, 3 window, 4 room).
* ``rooms.json``: {"rooms": [{"id", "polygon" (canvas px), "name" (printed label or null),
  "ifc_name", "counts_as_room": true, "globalid"}]}, the format ``l5.eval.instances`` reads.
* ``openings.json``: {"openings": [{"id", "type": "door" | "window", "polygon" (canvas px: the
  jamb-to-jamb segment buffered to its wall's thickness, as drawn in label.png), "a", "b", "globalid"}]}.
* ``meta.json`` (written last): counts, px_per_m, scale, IFC file name and SHA-1, the canvas factor,
  the wall ids per scoring group (``below_cut``, ``curtain``), and the input SHA-1s.

The IFC path always comes from the benchmark manifest (building id -> ifc_path), never from the
file name that map.json carries.  A sheet directory is skipped when gt/meta.json exists and is newer
than map.json.

CLI: ``python -m l5.render.gt_writer --manifest data/rendered_manifest.json --root data/rendered
[--cores 4-7]``: every complete sheet directory under ``--root`` whose building is in the manifest.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from ..build.state_from_map import IfcSource, state_from_map
from ..raster import render_canvas, seg_geom
from ..state import save_state
from .benchmark import DATA_FILES, load_manifest, parse_cores, sha1_file

log = logging.getLogger(__name__)

GT_DIR = "gt"
SHEET_CANDIDATES = ("sheet.png", "sheet.jpg")
_SOURCES: dict[str, IfcSource] = {}       # per worker process: opened IFCs, most recent last


def _source(ifc_path: str, threads: int) -> IfcSource:
    key = str(Path(ifc_path).resolve())
    if key not in _SOURCES:
        while len(_SOURCES) >= 2:                      # keep at most two opened IFCs per process
            _SOURCES.pop(next(iter(_SOURCES)))
        _SOURCES[key] = IfcSource(key, threads)
    return _SOURCES[key]


def sheet_file(sheet_dir: Path) -> Path | None:
    """The sheet image of a sheet directory (render.json's ``sheet_file`` when present)."""
    try:
        sf = json.loads((sheet_dir / "render.json").read_text()).get("sheet_file")
    except (OSError, ValueError):
        sf = None
    for name in ([sf] if sf else []) + list(SHEET_CANDIDATES):
        if name and (sheet_dir / name).exists():
            return sheet_dir / name
    return None


def complete(sheet_dir: Path) -> bool:
    """True when the benchmark has finished this directory (render.json is written last)."""
    return all((sheet_dir / f).exists() for f in DATA_FILES) and sheet_file(sheet_dir) is not None


def up_to_date(sheet_dir: Path) -> bool:
    meta = sheet_dir / GT_DIR / "meta.json"
    return meta.exists() and meta.stat().st_mtime > (sheet_dir / "map.json").stat().st_mtime


def _r1(p) -> list[float]:
    return [round(float(p[0]), 2), round(float(p[1]), 2)]


def write_gt(sheet_dir: str | Path, ifc_path: str | Path, threads: int = 1, force: bool = False,
             ifc_source: IfcSource | None = None) -> dict:
    """Write gt/{state.json, label.png, rooms.json, openings.json, meta.json} for one sheet directory.

    Returns the meta dict (with ``skipped: True`` when the directory was already up to date).
    Frames: state.json in sheet pixels of this sheet; label.png, rooms.json and openings.json in
    canvas pixels (s = 1024 / max(W, H)).
    """
    sd = Path(sheet_dir)
    out = sd / GT_DIR
    if not force and up_to_date(sd):
        meta = json.loads((out / "meta.json").read_text())
        return dict(meta, skipped=True)
    sf = sheet_file(sd)
    if sf is None:
        raise FileNotFoundError(f"no sheet image in {sd}")
    src = ifc_source or _source(str(ifc_path), threads)
    st = state_from_map(sd / "map.json", sheet_png=sf, ifc_source=src)
    plan = st.plans[0]
    info = st.contract.get("element_info", {}).get(plan.plan_id, {})
    st.contract["ifc"] = Path(src.path).name              # no machine path in the shipped state
    st.contract["map_json"] = "map.json"
    out.mkdir(parents=True, exist_ok=True)
    save_state(st, out / "state.json")

    W, H = st.sheet["size_px"]
    lab, rooms, rinfo = render_canvas(st, [W, H])
    Image.fromarray(lab).save(out / "label.png", optimize=True)
    gid = {r.id: r.globalid for r in plan.rooms}
    ifc_name = {r.id: (info.get(r.id) or {}).get("ifc_name") for r in plan.rooms}
    room_rows = [{"id": r["id"], "polygon": r["polygon"], "name": r["name"], "ifc_name": ifc_name.get(r["id"]),
                  "counts_as_room": not r["outdoor"], "globalid": gid.get(r["id"])} for r in rooms]
    (out / "rooms.json").write_text(json.dumps({"canvas_version": "canvas-1024-v1", "rooms": room_rows}, indent=1))
    ogid = {o.id: o.globalid for o in plan.doors + plan.windows}
    op_rows = []
    for o in rinfo["openings"]:
        g = seg_geom(o["a"], o["b"], o["thickness_px"])
        if g is None or g.is_empty:
            continue
        op_rows.append({"id": o["id"], "type": o["type"], "polygon": [_r1(q) for q in g.exterior.coords[:-1]],
                        "a": _r1(o["a"]), "b": _r1(o["b"]), "thickness_px": round(float(o["thickness_px"]), 3),
                        "globalid": ogid.get(o["id"])})
    (out / "openings.json").write_text(json.dumps({"canvas_version": "canvas-1024-v1", "openings": op_rows}, indent=1))

    groups = {"below_cut": [w.id for w in plan.walls if "below" in (getattr(w, "part", None) or (info.get(w.id) or {}).get("part") or "")],
              "curtain": [w.id for w in plan.walls if w.kind == "curtain"]}
    m = json.loads((sd / "map.json").read_text())
    meta = {"version": "gt-v1", "sheet_file": sf.name, "sheet_size_px": [W, H], "canvas_scale": rinfo["scale_s"],
            "px_per_m": plan.scale.px_per_m, "scale": m["sheet"].get("scale"),
            "scale_denominator": m["sheet"].get("scale_denominator"), "style": m["sheet"].get("style"),
            "storey": m["sheet"].get("storey"), "storey_globalid": m["sheet"].get("storey_globalid"),
            "ifc_name": Path(src.path).name, "ifc_sha1": src.sha1,
            "counts": {"walls": len(plan.walls), "columns": len(plan.columns), "doors": len(plan.doors),
                       "windows": len(plan.windows), "rooms": len(plan.rooms),
                       "rooms_named": sum(r.name is not None for r in plan.rooms),
                       "doors_without_host": sum(o.host_wall is None for o in plan.doors),
                       "windows_without_host": sum(o.host_wall is None for o in plan.windows),
                       "label_px": {str(k): int((lab == k).sum()) for k in range(5)}},
            "groups": groups, "excluded_subframes": st.contract.get("excluded"),
            "map_sha1": sha1_file(sd / "map.json"), "sheet_sha1": st.sheet.get("sha1"),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------ batch
def find_sheet_dirs(root: Path, buildings: set[str]) -> list[Path]:
    """Complete sheet directories under root whose building id is in ``buildings`` (sorted)."""
    out = []
    for mp in sorted(root.glob("*/storey_*/*/*/*/map.json")):
        sd = mp.parent
        if sd.relative_to(root).parts[0] in buildings and complete(sd):
            out.append(sd)
    return out


def _init(core: list[int]) -> None:
    try:
        os.sched_setaffinity(0, core)
    except (AttributeError, OSError):
        pass
    os.environ["OMP_NUM_THREADS"] = "1"


def _job(sheet_dirs: list[str], ifc_path: str) -> list[dict]:
    res = []
    for sd in sheet_dirs:
        try:
            meta = write_gt(sd, ifc_path, threads=1)
            res.append({"dir": sd, "skipped": bool(meta.get("skipped")), "ok": True})
        except Exception as e:  # one sheet's failure must not stop the others
            res.append({"dir": sd, "ok": False, "error": f"{type(e).__name__}: {e}"})
    return res


def run(manifest: str | Path, root: str | Path, cores: str = "4-7") -> dict:
    """Write ground truth for every complete sheet directory under ``root``; one job per storey."""
    root = Path(root)
    ifc_of = {b["id"]: b["ifc_path"] for b in load_manifest(manifest)}
    dirs = find_sheet_dirs(root, set(ifc_of))
    jobs: dict[tuple, list[str]] = {}
    for sd in dirs:
        b, st = sd.relative_to(root).parts[:2]
        jobs.setdefault((b, st), []).append(str(sd))
    cs = parse_cores(cores)
    results = []
    with ProcessPoolExecutor(max_workers=len(cs), initializer=_init, initargs=(cs,)) as ex:
        futs = [ex.submit(_job, v, ifc_of[k[0]]) for k, v in sorted(jobs.items())]
        for f in as_completed(futs):
            results += f.result()
    summary = {"root": str(root), "sheet_dirs": len(dirs), "written": sum(r["ok"] and not r["skipped"] for r in results),
               "skipped_up_to_date": sum(r["ok"] and r["skipped"] for r in results),
               "failed": [r for r in results if not r["ok"]],
               "buildings": sorted({Path(r["dir"]).relative_to(root).parts[0] for r in results})}
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m l5.render.gt_writer")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cores", default="4-7")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = run(a.manifest, a.root, a.cores)
    print(json.dumps(s, indent=1))
    return 0 if not s["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
