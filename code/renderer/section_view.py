"""Vertical section sheets for render.py (``--section x=<m>`` or ``--section y=<m>``).

A vertical plane x = c (or y = c) cuts every product that has a body (walls, slabs, roofs,
beams, columns, members, plates, stairs, railings, footings, doors, windows, proxies).
The cut polygons are drawn with drafting weights; storey levels are drawn as datum lines
with a level mark.  Only the cut is drawn, nothing beyond the plane (tier 0/1 probe).

Sheet coordinates: s is the model coordinate along the plane (y for an x-cut, x for a
y-cut) and z the height; px = px_per_m*(s - origin_sz_m[0]), py = px_per_m*(origin_sz_m[1] - z).
map.json carries the same 2x3 matrices as a plan (model_to_px maps (s, z)).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

import render as R

SECTION_CLASSES = ("IfcWall", "IfcCurtainWall", "IfcSlab", "IfcRoof", "IfcBeam", "IfcColumn", "IfcMember",
                   "IfcPlate", "IfcStair", "IfcStairFlight", "IfcRamp", "IfcRampFlight", "IfcRailing",
                   "IfcFooting", "IfcPile", "IfcCovering", "IfcDoor", "IfcWindow", "IfcBuildingElementProxy")
CORE = ("IfcWall", "IfcSlab", "IfcRoof", "IfcColumn", "IfcBeam", "IfcStair", "IfcStairFlight", "IfcDoor",
        "IfcWindow")
CLIP_MARGIN = 2.0                     # m kept around the building fabric
HATCHED = ("IfcWall", "IfcSlab", "IfcRoof", "IfcFooting", "IfcColumn", "IfcBeam", "IfcStairFlight", "IfcStair",
           "IfcRamp", "IfcRampFlight", "IfcPile")


def render_section(args, axis, value):
    t0 = time.time()
    model = R.Model(args.ifc, threads=args.threads)
    st, st_idx = model.pick_storey(args.storey) if args.storey is not None else (None, 0)
    prods = []
    seen = set()
    for c in SECTION_CLASSES:
        for e in model.f.by_type(c):
            if e.GlobalId not in seen:
                seen.add(e.GlobalId)
                prods.append(e)
    model.mesh_all(prods)
    k = 0 if axis == "x" else 1            # coordinate held constant by the plane
    j = 1 - k                              # coordinate along the plane
    cuts = []
    for e in prods:
        m = model.meshes.get(e.GlobalId)
        if m is None:
            continue
        v, f = m
        if not (v[:, k].min() < value < v[:, k].max()):
            continue
        # rotate coordinates so the plane normal becomes the "height" used by section()
        v2 = np.c_[v[:, j], v[:, 2], v[:, k]]
        g = R.section(v2, f, value + 1.37e-4)
        if g is not None and not g.is_empty:
            cuts.append((e, g))
    t_geom = time.time() - t0
    if not cuts:
        raise SystemExit(f"plane {axis}={value} cuts nothing")
    # extents from the building fabric only; site, terrain and covering objects are clipped to it
    core = [g for e, g in cuts if any(e.is_a(c) for c in CORE)] or [g for _, g in cuts]
    smin, zmin, smax, zmax = unary_union(core).bounds
    clip = box(smin - CLIP_MARGIN, zmin - CLIP_MARGIN, smax + CLIP_MARGIN, zmax + CLIP_MARGIN)
    cuts = [(e, g.intersection(clip)) for e, g in cuts]
    cuts = [(e, g) for e, g in cuts if not g.is_empty and g.area > 1e-8]
    U = unary_union([g for _, g in cuts])
    smin, zmin, smax, zmax = U.bounds
    aw = R.DRAW_AREA[2] - R.DRAW_AREA[0] - 2 * R.PLAN_PAD_MM - 25.0   # room for level marks
    ah = R.DRAW_AREA[3] - R.DRAW_AREA[1] - 2 * R.PLAN_PAD_MM
    if getattr(args, "reuse", None):
        rs = json.load(open(args.reuse))["sheet"]
        scale_den, origin = rs["scale_denominator"], tuple(rs["origin_sz_m"])
    else:
        scale_den = next((sd for sd in R.SCALES if (smax - smin) * 1000 / sd <= aw and
                          (zmax - zmin) * 1000 / sd <= ah), R.SCALES[-1])
        if args.scale:
            scale_den = args.scale
        ppm0 = 1000.0 / scale_den * R.MM
        cx = (R.DRAW_AREA[0] + R.DRAW_AREA[2] - 25.0) / 2 * R.MM
        cy = (R.DRAW_AREA[1] + R.DRAW_AREA[3]) / 2 * R.MM
        origin = (round((smin + smax) / 2 - cx / ppm0, 3), round((zmin + zmax) / 2 + cy / ppm0, 3))
    sh = R.Sheet(0.0, scale_den, origin)
    T = sh.to_px
    stats = {"cut_elements": 0}
    for e, g in sorted(cuts, key=lambda t: t[0].GlobalId):
        cls = e.is_a()
        thin = cls in ("IfcDoor", "IfcWindow", "IfcRailing", "IfcCovering", "IfcCurtainWall", "IfcPlate", "IfcMember")
        for pg in R.polys_of(g):
            ring = T(np.asarray(pg.exterior.coords))
            holes = [T(np.asarray(h.coords)).round(2).tolist() for h in pg.interiors]
            hatched = any(e.is_a(h) for h in HATCHED) and not thin
            sh.poly(ring, w=R.lw("window" if thin else "wall_cut"), fill="white",
                    hatch=("//////" if scale_den <= 100 else "////////") if hatched else None)
            for h in pg.interiors:
                sh.line(T(np.asarray(h.coords)), R.lw("window" if thin else "wall_cut"))
            sh.add("section_cut", e.GlobalId, ring[:-1], cls=cls, closed=True, holes_px=holes)
        stats["cut_elements"] += 1
    # storey datum lines with level marks on the right
    xr = T([[smax, 0]])[0][0] + 8 * R.MM
    xl = T([[smin, 0]])[0][0] - 4 * R.MM
    for s_ in model.storeys():
        z = model.storey_z(s_)
        if not (zmin - 1.0 <= z <= zmax + 1.0):
            continue
        y = T([[smin, z]])[0][1]
        sh.line(np.array([[xl, y], [xr, y]]), R.lw("grid"), dashes=[12 * R.lw("grid"), 3 * R.lw("grid")])
        tri = np.array([[xr, y], [xr + 1.6 * R.MM, y - 2.4 * R.MM], [xr - 1.6 * R.MM, y - 2.4 * R.MM]])
        sh.poly(tri, w=R.lw("tag"), fill="white")
        sh.text(xr + 2.5 * R.MM, y - 1.2 * R.MM, f"{s_.Name}\n{z:+.3f}", R.FONT["tag"], ha="left")
        sh.add("level", s_.GlobalId, [[xl, y], [xr, y]], cls="IfcBuildingStorey", text=f"{s_.Name} {z:+.3f}",
               elevation_m=round(z, 4))
    # title block (reuse the plan title with a section label)
    label = f"SECTION {axis.upper()} = {value:.3f} m"
    R.draw_title(sh, model, st if st is not None else model.storeys()[0], st_idx, scale_den,
                 model.storey_z(st) if st is not None else 0.0, 0.0, 0.0, args, drawing=label)
    os.makedirs(args.out, exist_ok=True)
    size = sh.save(args.out)
    t_total = time.time() - t0
    meta = {"sheet": {
        "view": "section", "plane": {"axis": axis, "value_m": value,
                                     "along": "y" if axis == "x" else "x", "up": "z",
                                     "view_direction": "-x" if axis == "x" else "+y"},
        "storey": st.Name if st is not None else None, "cut_height_m": None,
        "scale": f"1:{scale_den}", "scale_denominator": scale_den, "origin_sz_m": list(origin),
        "origin_xy_m": list(origin), "px_per_m": round(sh.ppm, 6), "rotation_deg": 0.0,
        "model_to_px": np.round(sh.A, 9).tolist(), "px_to_model": np.round(sh.Ainv, 9).tolist(),
        "transform": "s = model coordinate along the plane, z = height; px = px_per_m*(s-origin_sz_m[0]); "
                     "py = px_per_m*(origin_sz_m[1]-z); the matrices map (s, z)",
        "image_size_px": list(size), "dpi": R.DPI, "paper": "A3 landscape", "svg_units_per_px": 72 / R.DPI,
        "style": args.style, "ifc": os.path.abspath(args.ifc),
        "ifc_sha1": hashlib.sha1(open(args.ifc, "rb").read()).hexdigest(), "schema": model.f.schema,
        "units": "m"},
        "stats": stats, "skipped": [],
        "timing_s": {"geometry": round(t_geom, 2), "total": round(t_total, 2)},
        "primitives": sh.prims}
    json.dump(meta, open(os.path.join(args.out, "map.json"), "w"), indent=1)
    print(json.dumps({"out": args.out, "view": "section", "plane": f"{axis}={value}", "scale": f"1:{scale_den}",
                      "primitives": len(sh.prims), "stats": stats, "seconds": round(t_total, 1)}))
