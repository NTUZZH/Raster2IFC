#!/usr/bin/env python
"""Render-back of a BUILT model for verification: render.py, plus every IfcRailing of the storey
drawn as a below-cut footprint outline.

Usage: the same arguments as render.py (``render_back.py --ifc <file> --storey <i> --out <dir> ...``).

Why: render.py draws walls (IfcWall, IfcCurtainWall), columns, doors, windows and spaces.  The
build (code/l5/l5/build/ifc_writer.py) writes a wall that the model traced as a railing (a low wall,
drawn on the sheet below the plan cut) as an IfcRailing, 1.0 m high.  With render.py alone such an
element draws nothing on the rendered-back sheet, so verification could only list it as absent.
This wrapper adds the railings to the wall list that render.py collects, with the part "below_cut"
that render.py gives a wall whose body stays below the cut plane: the outline of the plan footprint
of its mesh, in the thin line weight ``wall_below``, written to map.json as a ``wall_outline``
primitive with ``ifc_class`` IfcRailing and ``part`` "below_cut".  A railing is drawn this way
whatever its height, because the build always writes it below the cut.

The benchmark never calls this script: the rendered sheets of the source models come from render.py
alone (l5.render.benchmark), and render.py itself is unchanged.  Only verification sets the option
that selects this script (l5.render.sheet.render_sheet(..., draw_railings=True), used by
l5.pipeline._render_back).

Selection: an IfcRailing whose storey (render.storey_of: containment, then aggregation) is the
rendered storey.  A railing without geometry or with an empty footprint is listed in map.json
``skipped`` (reasons "no_geometry" and "empty_footprint").
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as R  # noqa: E402

_collect = R.collect


def collect_with_railings(model, st, cut_rel):
    """render.collect, plus the storey's railings as below-cut walls (module docstring)."""
    out = _collect(model, st, cut_rel)
    rails = list(model.f.by_type("IfcRailing"))
    if not rails:
        return out
    model.mesh_all(rails)
    st_gid = st.GlobalId
    for r in rails:
        s = R.storey_of(r)
        if s is None or s.GlobalId != st_gid:
            continue
        m = model.meshes.get(r.GlobalId)
        if m is None:
            out["skipped"].append({"globalid": r.GlobalId, "class": "IfcRailing", "reason": "no_geometry"})
            continue
        g = R.footprint(*m)
        if g is None or g.is_empty:
            out["skipped"].append({"globalid": r.GlobalId, "class": "IfcRailing", "reason": "empty_footprint"})
            continue
        out["walls"].append({"el": r, "geom": g, "part": "below_cut", "curtain": False})
    return out


R.collect = collect_with_railings

if __name__ == "__main__":
    R.main()
