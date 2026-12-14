"""Wrapper over the drafting renderer (code/renderer/render.py) and the sheet-fit test.

The renderer draws one IFC storey on an A3 landscape sheet at 300 dpi (4961 x 3508 px,
greyscale) and writes ``sheet.png``, ``sheet.svg`` and ``map.json`` (every primitive's
pixel polygon in the sheet frame with its GlobalId).  It runs as a subprocess in the
interpreter named by ``l5.paths.RENDER_PYTHON``.

A forced ``--scale`` is applied by the renderer without any fit check, so a plan that is
too large for the sheet at that scale comes back clipped or drawn over the title strip.
``plan_fit`` detects this from the map with the renderer's own placement rule: the plan's
extent (the bounding box of the cut walls and the spaces of the storey) must fit in the
drawing area minus the annotation margin, and every plan primitive (tags, dimensions and
grids included) must lie inside the drawing area; both with 1 % slack.  The sheet constants are read from the renderer's source, so
there is one definition of the drawing area.
"""
from __future__ import annotations

import ast
import functools
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .. import paths

# The plan extent of the fit test: the walls cut by the plan plane and the storey's spaces,
# so that columns, openings, walls below the cut and stray elements do not inflate it.
# map.json carries no space footprints; each space is represented by its label box and
# anchor (placed inside the space by the renderer).
EXTENT_WALL_PARTS = ("cut", "cut_fallback", "curtain_cut")
EXTENT_SPACE_KINDS = ("room_name",)
# Sheet furniture, placed by the renderer in the title strip and never part of the plan.
FURNITURE_KINDS = ("title_block", "north_arrow", "scale_bar")
FIT_TOL_FRAC = 0.01       # relative slack on both rules (1 % of the allowed size)


class RenderError(RuntimeError):
    """The renderer exited with an error or printed no summary."""


@functools.lru_cache(maxsize=4)
def renderer_constants(script: str | None = None) -> dict:
    """Module-level sheet constants of the renderer, read from its source without importing it.

    Returns DPI, W_PX, H_PX, DRAW_AREA (paper mm: x0, y0, x1, y1), PLAN_PAD_MM and MM
    (sheet px per paper mm).
    """
    src = Path(script or paths.RENDERER_SCRIPT).read_text()
    wanted = {"DPI", "W_PX", "H_PX", "DRAW_AREA", "PLAN_PAD_MM", "TITLE_X0"}
    out: dict = {}
    for node in ast.parse(src).body:
        if not isinstance(node, ast.Assign):
            continue
        targets = node.targets[0]
        names = [t.id for t in (targets.elts if isinstance(targets, ast.Tuple) else [targets])
                 if isinstance(t, ast.Name)]
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            # simple arithmetic on constants found earlier, e.g. (24.0, 14.0, TITLE_X0 - 4.0, 283.0)
            if not all(isinstance(n, ast.Name) and n.id in out
                       for n in ast.walk(node.value) if isinstance(n, ast.Name)):
                continue
            if any(isinstance(n, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda))
                   for n in ast.walk(node.value)):
                continue
            value = eval(compile(ast.Expression(node.value), "<renderer constants>", "eval"),
                         {"__builtins__": {}}, dict(out))
        if len(names) == 1 and names[0] in wanted:
            out[names[0]] = value
        elif len(names) > 1 and isinstance(value, tuple) and len(value) == len(names):
            out.update({n: v for n, v in zip(names, value) if n in wanted})
    missing = {"DPI", "W_PX", "H_PX", "DRAW_AREA", "PLAN_PAD_MM"} - set(out)
    if missing:
        raise RenderError(f"renderer constants not found: {sorted(missing)}")
    out["MM"] = out["DPI"] / 25.4
    return out


def _iter_xy(value) -> Iterable[tuple[float, float]]:
    """Yield every (x, y) pair inside a nested list of pixel coordinates."""
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            yield float(value[0]), float(value[1])
        else:
            for v in value:
                yield from _iter_xy(v)


def _points(prims: Sequence[dict], kinds: Sequence[str] | None = None,
            exclude: Sequence[str] = ()) -> np.ndarray:
    """All pixel points (sheet frame) of the primitives of the given kinds, as an (N, 2) array."""
    pts = []
    for p in prims:
        if (kinds is not None and p["kind"] not in kinds) or p["kind"] in exclude:
            continue
        for key, val in p.items():
            if key.endswith("_px"):
                pts.extend(_iter_xy(val))
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def _extent_points(prims: Sequence[dict]) -> np.ndarray:
    walls = [p for p in prims if p["kind"] == "wall_outline" and p.get("part") in EXTENT_WALL_PARTS]
    spaces = [p for p in prims if p["kind"] in EXTENT_SPACE_KINDS]
    return _points(walls + spaces)


def plan_extent_m(map_json: dict) -> tuple[float, float] | None:
    """Width and height in model metres (rotated sheet axes) of the bounding box of the cut
    walls and the space labels of the storey (sheet-frame points / px_per_m)."""
    pts = _extent_points(map_json["primitives"])
    if len(pts) == 0:
        return None
    ppm = float(map_json["sheet"]["px_per_m"])
    w, h = pts.max(0) - pts.min(0)
    return float(w / ppm), float(h / ppm)


def fits_scale(extent_m: tuple[float, float] | None, scale_den: int) -> bool:
    """The renderer's placement rule: the plan extent at 1:scale_den fits in the drawing area
    minus the annotation margin on each side (paper mm, FIT_TOL_FRAC relative slack)."""
    if extent_m is None:
        return False
    c = renderer_constants()
    x0, y0, x1, y1 = c["DRAW_AREA"]
    aw, ah = x1 - x0 - 2 * c["PLAN_PAD_MM"], y1 - y0 - 2 * c["PLAN_PAD_MM"]
    w_mm, h_mm = (e * 1000.0 / scale_den for e in extent_m)
    k = 1.0 + FIT_TOL_FRAC
    return w_mm <= aw * k and h_mm <= ah * k


def plan_fit(map_json: dict) -> dict:
    """Decide whether a rendered sheet shows its whole plan without clipping.

    ``margin_ok``: the plan extent satisfies the renderer's placement rule at the sheet's
    scale.  ``inside_drawing_area``: every non-furniture primitive point lies inside the
    drawing area grown by FIT_TOL_FRAC of its size on each side (this stays inside the sheet
    border, so nothing drawn is cut).  ``fits`` is both.
    """
    c = renderer_constants()
    sheet = map_json["sheet"]
    scale_den = int(sheet["scale_denominator"])
    ext = plan_extent_m(map_json)
    x0, y0, x1, y1 = (v * c["MM"] for v in c["DRAW_AREA"])
    pts = _points(map_json["primitives"], None, exclude=FURNITURE_KINDS)
    tx, ty = FIT_TOL_FRAC * (x1 - x0), FIT_TOL_FRAC * (y1 - y0)
    outside = ((pts[:, 0] < x0 - tx) | (pts[:, 0] > x1 + tx) |
               (pts[:, 1] < y0 - ty) | (pts[:, 1] > y1 + ty)) if len(pts) else np.zeros(0, bool)
    margin_ok = fits_scale(ext, scale_den)
    inside = not bool(outside.any())
    return {"fits": bool(margin_ok and inside), "margin_ok": bool(margin_ok),
            "inside_drawing_area": inside, "n_points_outside": int(outside.sum()),
            "extent_m": None if ext is None else [round(e, 3) for e in ext],
            "extent_mm": None if ext is None else [round(e * 1000.0 / scale_den, 1) for e in ext],
            "scale_denominator": scale_den}


def _env(threads: int) -> dict:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = str(threads)
    return env


def _run(cmd: list[str], threads: int, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(paths.RENDERER_DIR), env=_env(threads), capture_output=True,
                          text=True, timeout=timeout)


def list_storeys(ifc_path: str | os.PathLike, threads: int = 2, timeout: float = 900) -> list[dict]:
    """Storeys of an IFC file as the renderer indexes them (sorted by elevation, from 0).

    Returns a list of dicts: index, elevation_m, name, globalid.
    """
    cmd = [str(paths.RENDER_PYTHON), str(paths.RENDERER_SCRIPT), "--ifc", str(ifc_path), "--list",
           "--threads", str(threads)]
    r = _run(cmd, threads, timeout)
    if r.returncode != 0:
        raise RenderError(f"--list failed ({r.returncode}): {r.stderr.strip()[-500:]}")
    out = []
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 4 and parts[0].strip().lstrip("-").isdigit():
            out.append({"index": int(parts[0]), "elevation_m": float(parts[1]), "name": parts[2],
                        "globalid": parts[3]})
    return out


def render_sheet(ifc_path: str | os.PathLike, storey: int | str, tier: str, scale: int | None,
                 out_dir: str | os.PathLike, threads: int = 4, extra_args: Sequence[str] = (),
                 timeout: float = 1800, draw_railings: bool = False) -> dict:
    """Render one storey with the drafting renderer and return its JSON summary.

    ``tier`` is 'tier0' or 'tier1'; ``scale`` the forced scale denominator (None lets the
    renderer choose).  The summary is the renderer's last stdout line (out, storey, scale,
    rotation, primitives, stats, skipped, seconds) plus ``wall_seconds`` (subprocess wall
    clock), ``scale_denominator`` and ``fit`` (``plan_fit`` of the written map.json).
    Raises RenderError when the renderer fails or forces a scale other than the one asked.
    ``draw_railings`` (verification's render-back of a built model only) runs
    code/renderer/render_back.py, which is render.py plus every IfcRailing of the storey drawn as a
    below-cut footprint outline; the default runs render.py unchanged, as the benchmark does.
    """
    if tier not in ("tier0", "tier1"):
        raise ValueError(f"tier must be tier0 or tier1, got {tier!r}")
    out_dir = Path(out_dir)
    script = paths.RENDER_BACK_SCRIPT if draw_railings else paths.RENDERER_SCRIPT
    cmd = [str(paths.RENDER_PYTHON), str(script), "--ifc", str(ifc_path),
           "--storey", str(storey), "--out", str(out_dir), "--style", tier, "--threads", str(threads)]
    if scale:
        cmd += ["--scale", str(int(scale))]
    cmd += list(extra_args)
    t0 = time.time()
    r = _run(cmd, threads, timeout)
    wall = time.time() - t0
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if r.returncode != 0 or not lines:
        raise RenderError(f"renderer failed ({r.returncode}) for storey {storey!r}: "
                          f"{(r.stderr or r.stdout).strip()[-800:]}")
    try:
        summary = json.loads(lines[-1])
    except json.JSONDecodeError as e:
        raise RenderError(f"renderer printed no JSON summary: {lines[-1][:300]}") from e
    with open(out_dir / "map.json") as f:
        m = json.load(f)
    den = int(m["sheet"]["scale_denominator"])
    if scale and den != int(scale):
        raise RenderError(f"asked for 1:{scale}, renderer drew 1:{den}")
    summary["wall_seconds"] = round(wall, 2)
    summary["scale_denominator"] = den
    summary["fit"] = plan_fit(m)
    return summary


# ----------------------------------------------------------------------------------------
# Storey selection from the IFC model (no rendering)
# ----------------------------------------------------------------------------------------
COUNT_CLASSES = {"walls": "IfcWall", "doors": "IfcDoor", "windows": "IfcWindow", "spaces": "IfcSpace"}


def _storey_of(el, uel):
    """The storey an element belongs to, as the renderer resolves it: spatial containment
    (IfcRelContainedInSpatialStructure), then aggregation (IfcRelAggregates), then a door or
    window's filled opening and its host wall; at most 10 steps."""
    cur = el
    for _ in range(10):
        if cur is None:
            return None
        if cur.is_a("IfcBuildingStorey"):
            return cur
        try:
            nxt = uel.get_container(cur)
        except Exception:
            nxt = None
        if nxt is None:
            nxt = uel.get_aggregate(cur)
        if nxt is None:
            for r in getattr(cur, "FillsVoids", ()) or ():
                try:
                    nxt = r.RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement
                except Exception:
                    pass
        cur = nxt
    return None


def _spread(n: int, cap: int) -> list[int]:
    """``cap`` positions out of ``n`` spread evenly over 0..n-1, the first and last included."""
    if n <= cap:
        return list(range(n))
    if cap <= 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (cap - 1))) for i in range(cap)})


def select_storeys(ifc_path: str | os.PathLike, cap: int = 4, min_doors: int = 1, min_windows: int = 1,
                   min_spaces: int = 2) -> list[dict]:
    """Storeys of an IFC model with element counts and a ``chosen`` flag, without rendering.

    Storeys are indexed as the renderer indexes them (IfcBuildingStorey sorted by placement
    elevation, then name).  Walls (IfcWall, subtypes included), doors, windows and spaces
    are assigned to a storey through spatial containment, aggregation and, for doors and
    windows, the host wall of the filled opening.  A storey qualifies when it holds at
    least ``min_doors`` doors, ``min_windows`` windows and ``min_spaces`` spaces; when more
    than ``cap`` qualify, ``cap`` are chosen evenly over the elevation order, the lowest
    and the highest qualifying storey always among them.

    Returns one dict per storey: index, name, globalid, elevation_m, walls, doors, windows,
    spaces, qualifies, chosen.
    """
    import ifcopenshell
    import ifcopenshell.util.element as uel
    import ifcopenshell.util.placement as uplace
    import ifcopenshell.util.unit as uunit

    f = ifcopenshell.open(str(ifc_path))
    unit = uunit.calculate_unit_scale(f)

    def z_of(st):
        try:
            return float(uplace.get_local_placement(st.ObjectPlacement)[2, 3]) * unit
        except Exception:
            return float(st.Elevation or 0.0) * unit

    storeys = sorted(f.by_type("IfcBuildingStorey"), key=lambda s: (z_of(s), s.Name or ""))
    pos = {s.id(): i for i, s in enumerate(storeys)}
    counts = [{k: 0 for k in COUNT_CLASSES} for _ in storeys]
    for key, cls in COUNT_CLASSES.items():
        for el in f.by_type(cls):
            st = _storey_of(el, uel)
            if st is not None and st.id() in pos:
                counts[pos[st.id()]][key] += 1
    out = []
    for i, st in enumerate(storeys):
        c = counts[i]
        q = c["doors"] >= min_doors and c["windows"] >= min_windows and c["spaces"] >= min_spaces
        out.append({"index": i, "name": st.Name, "globalid": st.GlobalId, "elevation_m": round(z_of(st), 4),
                    **c, "qualifies": bool(q), "chosen": False})
    qual = [r for r in out if r["qualifies"]]
    for k in _spread(len(qual), cap):
        qual[k]["chosen"] = True
    return out
