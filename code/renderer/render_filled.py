#!/usr/bin/env python
"""Solid-filled wall convention of the benchmark renderer: render.py with two more styles, tier0fill and tier1fill.

Usage: the arguments of render.py (``render_filled.py --ifc <file> --storey <i> --out <dir> --style tier0fill ...``).

tier0fill and tier1fill draw the same sheets as tier0 and tier1, except that every cut, non-curtain wall polygon is
filled solid black (its holes left unfilled) and its outline lines are not drawn (its drawn_lines_px in map.json is
empty). Below-cut walls, curtain walls and every other element are drawn as in tier0 and tier1, in the same frame
(scale, rotation, origin), so a filled sheet and its outlined original share their reference geometry.

render.py itself stays unchanged (the benchmark's drawings record its SHA-1). This script reads render.py, applies the
edits listed in EDITS (each must match exactly once, else it stops), adds fill_with_holes and runs the result. With
--style tier0 or tier1 it draws exactly what render.py draws. The test generator that uses it is
code/l5/scripts/render_filled.py.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SOURCE = HERE / "render.py"

EDITS = [
    ('    ap.add_argument("--style", default="tier1", choices=["tier0", "tier1"])\n',
     '    ap.add_argument("--style", default="tier1", choices=["tier0", "tier1", "tier0fill", "tier1fill"])\n'),
    ('    tier1 = args.style != "tier0"\n',
     '    tier1 = args.style in ("tier1", "tier1fill")       # annotation tier (room names, tags, grids, dims, title)\n'
     '    filled = args.style in ("tier0fill", "tier1fill")  # cut, non-curtain wall bands filled black, no outline\n'),
    ('                if tier1 and not w["curtain"]:\n'
     '                    sh.poly(ring, w=0, fill="white", hatch=',
     '                if filled and not w["curtain"]:\n'
     '                    fill_with_holes(sh, ring, [T(np.asarray(h.coords)) for h in pg.interiors])\n'
     '                elif tier1 and not w["curtain"]:\n'
     '                    sh.poly(ring, w=0, fill="white", hatch='),
    ('                if ln.distance(pg) < 1e-6:\n',
     '                if ln.distance(pg) < 1e-6 and not (filled and not below and not w["curtain"]):\n'),
]

FILL_WITH_HOLES = '''

def fill_with_holes(sh, ring, holes):
    """Fill a cut wall polygon solid black (no edge stroke), leaving its holes unfilled (filled styles)."""
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch
    def area2(r):                      # twice the signed area (shoelace)
        return float(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]))
    verts, codes = [], []
    for k, r in enumerate([np.asarray(ring)] + [np.asarray(h) for h in holes]):
        if len(r) < 3:
            continue
        if (area2(r) > 0) != (k == 0):     # exterior and holes of opposite orientation (nonzero rule)
            r = r[::-1]
        verts.extend(r.tolist())
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(r) - 2) + [MplPath.CLOSEPOLY])
    sh.ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="black", edgecolor="none", lw=0))
'''


def patched_source() -> str:
    s = SOURCE.read_text()
    for old, new in EDITS:
        n = s.count(old)
        if n != 1:
            raise RuntimeError(f"render.py does not contain this text exactly once ({n} times): {old.strip()[:80]}")
        s = s.replace(old, new)
    return s + FILL_WITH_HOLES


def load() -> types.ModuleType:
    """The patched renderer as a module (render.py's functions, with the filled styles)."""
    mod = types.ModuleType("render_filled_impl")
    mod.__file__ = str(SOURCE)
    exec(compile(patched_source(), str(SOURCE), "exec"), mod.__dict__)
    return mod


if __name__ == "__main__":
    load().main()
