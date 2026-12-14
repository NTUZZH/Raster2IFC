"""Generator of the rendered benchmark: storeys x tiers x scales x noise levels.

Layout under ``out_root``::

    <building>/storey_<i>/<tier>/<scale>/<noise>/
        sheet.png    the degraded sheet, greyscale PNG (clean, photocopy), or
        sheet.jpg    the print-scan sheet: the JPEG the noise model produced, quality in
                     noise.json; render.json and index.jsonl name the file as sheet_file
        map.json     the renderer's map moved into this sheet's pixel frame (noise affine)
        noise.json   the noise record (level, seed, parameters drawn, affine_px)
        render.json  the render record (building, storey, tier, scale, renderer summary, fit)
    <building>/storey_<i>/<tier>/<scale>/not_rendered.json   when the plan does not fit
    index.jsonl          one line per sheet
    not_rendered.jsonl   one line per (storey, tier, scale) that was not drawn, with the reason

The renderer is deterministic, so each storey is drawn once per tier and scale and every
noise level is applied to that clean render.  Scales are tried from the largest
denominator down: the plan extent measured on the first render predicts which smaller
denominators cannot fit, and those are recorded without rendering.  A sheet whose four
files exist is skipped.  Free disk space is checked before each building and each storey;
below ``min_free_gb`` the run stops cleanly (running storeys finish, the indexes are
written, ``DiskSpaceError`` is raised).

Ground truth beyond map.json is produced elsewhere: pass ``gt_hook`` (a picklable
callable taking the sheet directory) and it is called once for each new sheet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .. import paths
from .noise import NOISE_LEVELS, apply_noise, derive_seed, load_params, transform_map
from .sheet import RenderError, fits_scale, list_storeys, plan_extent_m, render_sheet

log = logging.getLogger(__name__)

DATA_FILES = ("map.json", "noise.json", "render.json")
SHEET_NAMES = {"printscan": "sheet.jpg"}       # every other level: sheet.png


def sheet_file_for(noise: str) -> str:
    """File name of the sheet image for a noise level."""
    return SHEET_NAMES.get(noise, "sheet.png")


class DiskSpaceError(RuntimeError):
    """Free space on the output file system is below the configured floor."""


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------
def free_gb(path: str | os.PathLike) -> float:
    """Free space available to this user on the file system holding ``path``, in GiB
    (2**30 bytes, the unit ``df -h`` prints as G, so the floor reads as it does there)."""
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2 ** 30


def check_free_space(path: str | os.PathLike, min_free_gb: float) -> float:
    """Return the free space in GB; raise DiskSpaceError when it is below ``min_free_gb``."""
    f = free_gb(path)
    if f < min_free_gb:
        raise DiskSpaceError(f"free space {f:.1f} GB below the floor of {min_free_gb:.1f} GB at {path}")
    return f


def sha1_file(path: str | os.PathLike) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj, indent: int | None = 1) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def _write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _write_png(path: Path, gray: np.ndarray, compress_level: int) -> None:
    import cv2
    tmp = path.with_name(path.name + ".tmp.png")
    if not cv2.imwrite(str(tmp), gray, [cv2.IMWRITE_PNG_COMPRESSION, int(compress_level)]):
        raise OSError(f"could not write {tmp}")
    os.replace(tmp, path)


def parse_cores(spec: str | Sequence[int]) -> list[int]:
    """'8-11' or '8,9,10,11' or a sequence of ints -> sorted list of core ids."""
    if not isinstance(spec, str):
        return sorted(int(c) for c in spec)
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def storey_indices(building: dict) -> list[int] | None:
    """Storey indices to draw: ``storeys`` as plain indices, or as select_storeys records
    (only those with ``chosen`` true); None when the entry has no ``storeys``."""
    st = building.get("storeys")
    if st is None:
        return None
    return [int(s["index"]) if isinstance(s, dict) else int(s) for s in st
            if not isinstance(s, dict) or s.get("chosen")]


def load_manifest(manifest_json) -> list[dict]:
    """A list of buildings (id, ifc_path, licence, optional storeys) from a path or a list."""
    if isinstance(manifest_json, (str, os.PathLike)):
        with open(manifest_json) as f:
            data = json.load(f)
    else:
        data = manifest_json
    if isinstance(data, dict):
        if "development" in data or "test" in data:
            # the frozen benchmark manifest: development and test buildings, never ``excluded``
            data = [dict(b, split=split) for split in ("development", "test") for b in data.get(split, [])]
        else:
            data = data.get("buildings", [])
    for b in data:
        if "id" not in b or "ifc_path" not in b:
            raise ValueError(f"manifest entry without id or ifc_path: {str(b)[:200]}")
    return list(data)


def sheet_key(rec: dict) -> tuple:
    return (rec["building"], rec["storey_index"], rec["tier"], rec["scale"], rec.get("noise"))


# ----------------------------------------------------------------------------------------
# One sheet from one clean render
# ----------------------------------------------------------------------------------------
def write_noised_sheet(gray: np.ndarray, map_json: dict, render_rec: dict, noise: str, seed: int,
                       sheet_dir: Path, params: dict, params_sha1: str,
                       compress_level: int | None = None) -> None:
    """Apply one noise level to a clean render and write the four sheet files.

    Print-scan sheets are written as the JPEG the noise model encoded (``sheet.jpg``);
    the others as PNG (``sheet.png``, zlib ``compress_level``, default 9).
    ``render.json`` is written last, names the image as ``sheet_file`` and marks the
    sheet as complete.
    """
    sheet_dir.mkdir(parents=True, exist_ok=True)
    img, rec, encoded = apply_noise(gray, noise, seed, params, params_sha1, return_encoded=True)
    sheet_file = "sheet.jpg" if encoded is not None else "sheet.png"
    if sheet_file != sheet_file_for(noise):
        raise RuntimeError(f"noise level {noise} produced {sheet_file}, expected {sheet_file_for(noise)}")
    if encoded is not None:
        _write_bytes(sheet_dir / sheet_file, encoded)
    else:
        _write_png(sheet_dir / sheet_file, img, 9 if compress_level is None else compress_level)
    m = transform_map(map_json, rec["affine_px"], noise, render_rec.get("clean_map_sha1"))
    m["sheet"]["ifc"] = render_rec.get("ifc_name")      # file name only, no machine path
    _write_json(sheet_dir / "map.json", m)
    _write_json(sheet_dir / "noise.json", rec)
    _write_json(sheet_dir / "render.json", dict(render_rec, noise=noise, sheet_file=sheet_file))


def sheet_record(sheet_dir: Path, out_root: Path) -> dict:
    """The index line of a complete sheet directory, read back from its files."""
    with open(sheet_dir / "render.json") as f:
        r = json.load(f)
    with open(sheet_dir / "noise.json") as f:
        n = json.load(f)
    s = r.get("renderer", {})
    sf = r.get("sheet_file", "sheet.png")
    return {"building": r["building"], "storey_index": r["storey_index"], "storey": r.get("storey_name"),
            "tier": r["tier"], "scale": r["scale"], "noise": n["level"], "status": "ok",
            "path": str(sheet_dir.relative_to(out_root)), "split": r.get("split"), "licence": r.get("licence"),
            "ifc_name": r.get("ifc_name"), "ifc_sha1": r.get("ifc_sha1"),
            "stats": s.get("stats"), "primitives": s.get("primitives"), "skipped_elements": s.get("skipped"),
            "render_seconds": s.get("seconds"), "render_wall_seconds": s.get("wall_seconds"),
            "model_rotation_deg": s.get("rotation"), "image_rotation_deg": n["drawn"].get("rotation_deg"),
            "noise_seed": n["seed"], "noise_params_sha1": n.get("params_sha1"),
            "extent_m": s.get("fit", {}).get("extent_m"),
            "sheet_file": sf,
            "bytes": {k: (sheet_dir / k).stat().st_size for k in (sf,) + DATA_FILES},
            "sheet_sha1": sha1_file(sheet_dir / sf), "map_sha1": sha1_file(sheet_dir / "map.json")}


def extent_from_dir(scale_dir: Path) -> list[float] | None:
    """Plan extent (m) under the current fit rule, from a map.json already written under a
    tier/scale directory (the clean one when present: its frame is the renderer's)."""
    cands = [scale_dir / "clean" / "map.json"] + sorted(scale_dir.glob("*/map.json"))
    for c in cands:
        if c.exists():
            with open(c) as f:
                e = plan_extent_m(json.load(f))
            return None if e is None else [round(v, 3) for v in e]
    return None


def _complete(sheet_dir: Path) -> bool:
    """True when render.json (written last) and every file it implies exist."""
    if not all((sheet_dir / f).exists() for f in DATA_FILES):
        return False
    try:
        with open(sheet_dir / "render.json") as f:
            sf = json.load(f).get("sheet_file", "sheet.png")
    except (OSError, ValueError):
        return False
    return (sheet_dir / sf).exists()


# ----------------------------------------------------------------------------------------
# One storey (runs in a worker process)
# ----------------------------------------------------------------------------------------
def _init_worker(cores: list[int], threads: int) -> None:
    os.sched_setaffinity(0, set(cores))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    import cv2
    cv2.setNumThreads(threads)


def _write_levels(job, gray, clean_map, render_rec, todo, ndirs, key, params, params_sha1, errors, base):
    """Write every missing noise level of one tier and scale from its clean render."""
    for n in todo:
        seed = derive_seed(job["seed"], *key, n)
        write_noised_sheet(gray, clean_map, render_rec, n, seed, ndirs[n], params, params_sha1,
                           job["compress_level"])
        if job.get("gt_hook") is not None:
            try:
                job["gt_hook"](ndirs[n])
            except Exception as e:  # the hook belongs to another module; record and go on
                errors.append(dict(base, noise=n, status="gt_hook_error", reason=repr(e)[:400]))


def render_storey(job: dict) -> dict:
    """Render one storey in every tier and scale and write every noise level.

    ``job`` keys: building (manifest entry), storey_index, out_root, tiers, scales, noises,
    seed, threads, min_free_gb, compress_level, gt_hook, renderer_sha1, render_timeout_s.
    A render that runs longer than ``render_timeout_s`` is killed; that tier and scale and
    every later one of the storey are recorded as ``render_timeout`` (persisted in
    not_rendered.json; delete those files to retry with a longer limit).
    Returns {"sheets": [index records], "not_rendered": [records], "errors": [...]}.
    """
    import cv2
    b = job["building"]
    bid, ifc = b["id"], b["ifc_path"]
    st = int(job["storey_index"])
    out_root = Path(job["out_root"])
    storey_dir = out_root / bid / f"storey_{st}"
    check_free_space(out_root, job["min_free_gb"])
    params, params_sha1 = load_params()
    ifc_sha1 = job.get("ifc_sha1") or sha1_file(ifc)
    t_start = time.time()
    sheets, skipped, errors = [], [], []
    timed_out = None
    for tier in job["tiers"]:
        extent = None
        for scale in sorted(job["scales"], reverse=True):
            sdir = storey_dir / tier / str(scale)
            nr_path = sdir / "not_rendered.json"
            if nr_path.exists():
                with open(nr_path) as f:
                    rec = json.load(f)
                skipped.append(rec)
                extent = extent or rec.get("extent_m")
                continue
            ndirs = {n: sdir / n for n in job["noises"]}
            todo = [n for n, d in ndirs.items() if not _complete(d)]
            if not todo:
                for n, d in ndirs.items():
                    sheets.append(sheet_record(d, out_root))
                if extent is None:
                    extent = extent_from_dir(sdir)
                continue
            base = {"building": bid, "storey_index": st, "tier": tier, "scale": scale}
            if timed_out is not None:
                rec = dict(base, status="render_timeout", predicted=True,
                           reason=f"skipped: the render of {timed_out} of this storey ran past the time limit")
                sdir.mkdir(parents=True, exist_ok=True)
                _write_json(nr_path, rec)
                skipped.append(rec)
                continue
            if extent is not None and not fits_scale(tuple(extent), scale):
                rec = dict(base, status="does_not_fit", predicted=True, extent_m=extent,
                           reason=f"plan extent {extent} m exceeds the drawing area at 1:{scale}")
                sdir.mkdir(parents=True, exist_ok=True)
                _write_json(nr_path, rec)
                skipped.append(rec)
                continue
            clean_dir = sdir / "clean"
            if "clean" not in todo and _complete(clean_dir):
                # the clean sheet of this tier and scale is on disk: derive the missing noise
                # levels from it (same pixels and map as a fresh render; the renderer is
                # deterministic) instead of drawing the storey again
                with open(clean_dir / "render.json") as f:
                    rr = json.load(f)
                with open(clean_dir / "map.json") as f:
                    clean_map = json.load(f)
                gray = cv2.imread(str(clean_dir / rr.get("sheet_file", "sheet.png")), cv2.IMREAD_GRAYSCALE)
                render_rec = {k: v for k, v in rr.items() if k not in ("noise", "sheet_file")}
                _write_levels(job, gray, clean_map, render_rec, todo, ndirs, (bid, st, tier, scale),
                              params, params_sha1, errors, base)
                for n, d in ndirs.items():
                    sheets.append(sheet_record(d, out_root))
                continue
            tmp = sdir / "_clean"
            if tmp.exists():
                shutil.rmtree(tmp)
            limit = float(job.get("render_timeout_s") or 1800)
            try:
                summ = render_sheet(ifc, st, tier, scale, tmp, threads=job["threads"], timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = f"{tier} 1:{scale}"
                rec = dict(base, status="render_timeout", predicted=False,
                           reason=f"render ran longer than {limit:.0f} s and was stopped")
                sdir.mkdir(parents=True, exist_ok=True)
                _write_json(nr_path, rec)
                skipped.append(rec)
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            except (RenderError, OSError) as e:
                msg = str(e).replace(str(Path(ifc).parent), "<ifc_dir>")[-600:]
                rec = dict(base, status="render_error", reason=msg)
                errors.append(rec)
                skipped.append(rec)
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            extent = summ["fit"].get("extent_m") or extent
            if not summ["fit"]["fits"]:
                rec = dict(base, status="does_not_fit", predicted=False, extent_m=summ["fit"].get("extent_m"),
                           fit=summ["fit"], reason="clipped or outside the drawing area at the forced scale")
                sdir.mkdir(parents=True, exist_ok=True)
                _write_json(nr_path, rec)
                skipped.append(rec)
                shutil.rmtree(tmp, ignore_errors=True)
                continue
            with open(tmp / "map.json") as f:
                clean_map = json.load(f)
            gray = cv2.imread(str(tmp / "sheet.png"), cv2.IMREAD_GRAYSCALE)
            render_rec = dict(base, storey_name=clean_map["sheet"]["storey"],
                              storey_globalid=clean_map["sheet"].get("storey_globalid"),
                              licence=b.get("licence"), source=b.get("source"), split=b.get("split"),
                              ifc_name=Path(ifc).name, ifc_sha1=ifc_sha1,
                              renderer_sha1=job.get("renderer_sha1"),
                              clean_sheet_sha1=sha1_file(tmp / "sheet.png"),
                              clean_map_sha1=sha1_file(tmp / "map.json"),
                              renderer={k: v for k, v in summ.items() if k != "out"})
            _write_levels(job, gray, clean_map, render_rec, todo, ndirs, (bid, st, tier, scale),
                          params, params_sha1, errors, base)
            shutil.rmtree(tmp, ignore_errors=True)
            for n, d in ndirs.items():
                sheets.append(sheet_record(d, out_root))
    return {"building": bid, "storey_index": st, "seconds": round(time.time() - t_start, 1),
            "sheets": sheets, "not_rendered": skipped, "errors": errors}


# ----------------------------------------------------------------------------------------
# Indexes
# ----------------------------------------------------------------------------------------
def _merge_jsonl(path: Path, new: Iterable[dict], key: Callable[[dict], tuple]) -> int:
    rows: dict = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[key(r)] = r
    for r in new:
        rows[key(r)] = r
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for k in sorted(rows, key=lambda t: tuple(str(x) for x in t)):
            f.write(json.dumps(rows[k], sort_keys=True) + "\n")
    os.replace(tmp, path)
    return len(rows)


def _nr_key(r: dict) -> tuple:
    return (r["building"], r["storey_index"], r["tier"], r["scale"])


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------
def generate_benchmark(manifest_json, out_root, tiers: Sequence[str] = ("tier0", "tier1"),
                       scales: Sequence[int] = (100, 200, 300), noises: Sequence[str] = NOISE_LEVELS,
                       cores: str | Sequence[int] = (8, 9, 10, 11), seed: int = 0,
                       threads_per_render: int = 2, min_free_gb: float = 31.0,
                       compress_level: int | None = None, gt_hook: Callable[[Path], None] | None = None,
                       render_timeout_s: float = 1800.0, small_first: bool = False,
                       buildings_only: Sequence[str] | None = None) -> dict:
    """Render every listed storey of every building in the manifest and write the benchmark.

    ``manifest_json``: path to (or list of) entries {id, ifc_path, licence, storeys?}; without
    ``storeys`` every storey the renderer lists is drawn.  ``cores``: the CPU cores the
    worker pool (and its renderer subprocesses) may use; the pool has
    len(cores) // threads_per_render workers.  ``small_first`` orders the buildings by IFC
    file size, smallest first; ``buildings_only`` keeps only those ids.  Returns a summary.
    """
    for n in noises:
        if n not in NOISE_LEVELS:
            raise ValueError(f"unknown noise level {n!r}")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cores = parse_cores(cores)
    workers = max(1, len(cores) // max(1, threads_per_render))
    renderer_sha1 = sha1_file(paths.RENDERER_SCRIPT)
    buildings = load_manifest(manifest_json)
    if buildings_only is not None:
        keep = set(buildings_only)
        buildings = [b for b in buildings if b["id"] in keep]
    if small_first:
        buildings = sorted(buildings, key=lambda b: os.path.getsize(b["ifc_path"]))
    common = dict(out_root=str(out_root), tiers=list(tiers), scales=[int(s) for s in scales],
                  noises=list(noises), seed=int(seed), threads=int(threads_per_render),
                  min_free_gb=float(min_free_gb), compress_level=compress_level, gt_hook=gt_hook,
                  renderer_sha1=renderer_sha1, render_timeout_s=float(render_timeout_s))
    t0 = time.time()
    own_affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, set(cores))      # storey listing subprocesses run on the same cores
    try:
        sheets, not_rendered, errors, aborted = _run_pool(buildings, common, out_root, cores, workers,
                                                          threads_per_render, min_free_gb)
    finally:
        os.sched_setaffinity(0, own_affinity)
    n_index = _merge_jsonl(out_root / "index.jsonl", sheets, sheet_key)
    n_nr = _merge_jsonl(out_root / "not_rendered.jsonl", not_rendered, _nr_key)
    summary = {"sheets_this_run": len(sheets), "not_rendered_this_run": len(not_rendered),
               "errors": errors, "index_lines": n_index, "not_rendered_lines": n_nr,
               "seconds": round(time.time() - t0, 1), "free_gb_after": round(free_gb(out_root), 2),
               "aborted": aborted}
    log.info("benchmark: %s", {k: v for k, v in summary.items() if k != "errors"})
    if aborted:
        raise DiskSpaceError(aborted)
    return summary


def _run_pool(buildings, common, out_root, cores, workers, threads_per_render, min_free_gb):
    """Submit one job per storey, building by building, with a disk check before each building."""
    sheets, not_rendered, errors = [], [], []
    aborted = None
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(cores, threads_per_render)) as pool:
        pending = set()
        for b in buildings:
            try:
                check_free_space(out_root, min_free_gb)
            except DiskSpaceError as e:
                aborted = str(e)
                log.error("stopping before building %s: %s", b["id"], e)
                break
            storeys = storey_indices(b)
            if storeys is None:
                storeys = [s["index"] for s in list_storeys(b["ifc_path"], threads=threads_per_render)]
            ifc_sha1 = sha1_file(b["ifc_path"])
            for st in storeys:
                pending.add(pool.submit(render_storey, dict(common, building=b, storey_index=int(st),
                                                            ifc_sha1=ifc_sha1)))
            # keep the queue short so a disk stop takes effect before the next building
            while len(pending) > 2 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                aborted = _collect(done, sheets, not_rendered, errors, out_root) or aborted
            if aborted:
                break
        if aborted:
            for f in pending:
                f.cancel()
        done, _ = wait(pending)
        aborted = _collect([f for f in done if not f.cancelled()], sheets, not_rendered, errors,
                           out_root) or aborted
    return sheets, not_rendered, errors, aborted


def _collect(done, sheets: list, not_rendered: list, errors: list, out_root: Path | None = None) -> str | None:
    """Gather finished storey jobs, log one line each and fold them into the indexes on disk;
    return a disk-stop message if one of them hit the floor."""
    stop = None
    new_sheets, new_nr = [], []
    for f in done:
        try:
            r = f.result()
        except DiskSpaceError as e:
            stop = str(e)
            continue
        except Exception as e:  # one storey failing must not lose the rest of the run
            errors.append({"status": "worker_error", "reason": repr(e)[:600]})
            log.error("storey job failed: %r", e)
            continue
        new_sheets.extend(r["sheets"])
        new_nr.extend(r["not_rendered"])
        errors.extend(r["errors"])
        log.info("done %s storey_%s: %d sheets, %d not rendered (%s), %.1f s", r.get("building"),
                 r.get("storey_index"), len(r["sheets"]), len(r["not_rendered"]),
                 ", ".join(sorted({x["status"] for x in r["not_rendered"]})) or "-", r.get("seconds", 0.0))
    sheets.extend(new_sheets)
    not_rendered.extend(new_nr)
    if out_root is not None and (new_sheets or new_nr):
        _merge_jsonl(out_root / "index.jsonl", new_sheets, sheet_key)
        _merge_jsonl(out_root / "not_rendered.jsonl", new_nr, _nr_key)
    return stop

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Generate the rendered benchmark.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=str(paths.RENDERED_DIR))
    ap.add_argument("--tiers", default="tier0,tier1")
    ap.add_argument("--scales", default="100,200,300")
    ap.add_argument("--noises", default=",".join(NOISE_LEVELS))
    ap.add_argument("--cores", default="8-11")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads-per-render", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=31.0)
    ap.add_argument("--render-timeout-s", type=float, default=1800.0)
    ap.add_argument("--small-first", action="store_true")
    ap.add_argument("--buildings", default=None, help="comma-separated ids to keep")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = generate_benchmark(a.manifest, a.out, tiers=a.tiers.split(","),
                           scales=[int(x) for x in a.scales.split(",")], noises=a.noises.split(","),
                           cores=a.cores, seed=a.seed, threads_per_render=a.threads_per_render,
                           min_free_gb=a.min_free_gb, render_timeout_s=a.render_timeout_s,
                           small_first=a.small_first,
                           buildings_only=a.buildings.split(",") if a.buildings else None)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
