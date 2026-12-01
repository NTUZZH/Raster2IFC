"""Read a built IFC back into model metres and sheet pixels (round trip, scorer, render-back checks).

Frames and units
----------------
Model frame: IFC world coordinates in metres (the build writes SI metres).  Sheet frame: pixels of
the sheet the model was built from (x right, y down), reached through the 2 x 3 affine
``ModelToSheet`` stored in the ``Raster2IFC_Source`` property set of each storey (the project's copy is
used when a storey has none).  Elements of a storey are mapped with that storey's affine.

What is read
------------
* walls (IfcWall and subtypes, IfcCurtainWall, IfcRailing): axis end points from the 'Axis'
  representation (IfcPolyline, first and last point) placed by the object placement; thickness =
  extent, across the axis, of the 'Body' extrusion profile; when there is no 'Axis' representation
  the long side of the profile's bounding rectangle is used as the axis.
* doors and windows: the segment from the object placement's origin along its local x axis over
  OverallWidth; host = the element voided by the opening the door or window fills.
* spaces: Name, LongName and the footprint = the Body extrusion profile placed in the world.
* columns: the Body extrusion profile placed in the world.
* storeys: name, elevation, px_per_m and both affines.
Every element also returns its ``Raster2IFC_Source`` properties (``element_id``, ``plan_id``, ...).
A file built before 2026-10-28 carries the same properties under the earlier set name
``L5_Source``, which is read as well, so the IFC files of the recorded runs keep their scores.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

WALL_CLASSES = ("IfcWall", "IfcCurtainWall", "IfcRailing")


def _psets(el) -> dict:
    import ifcopenshell.util.element as uel
    try:
        return uel.get_psets(el)
    except Exception:
        return {}


# The builder's provenance property set: the current name first, then the name builds before
# 2026-10-28 wrote, which the IFC files of the recorded runs carry.
SOURCE_PSETS = ("Raster2IFC_Source", "L5_Source")


def source_props(psets: dict) -> dict:
    """The provenance properties of one element from its property sets, under either name."""
    for name in SOURCE_PSETS:
        if name in psets:
            return psets[name] or {}
    return {}


def _l5(el) -> dict:
    return {k: v for k, v in source_props(_psets(el)).items() if k != "id"}


def _matrix(el) -> np.ndarray:
    import ifcopenshell.util.placement as upl
    if getattr(el, "ObjectPlacement", None) is None:
        return np.eye(4)
    return np.asarray(upl.get_local_placement(el.ObjectPlacement), float)


def _rep(el, ident: str):
    rep = getattr(el, "Representation", None)
    if rep is None:
        return None
    for r in rep.Representations:
        if r.RepresentationIdentifier == ident:
            return r
    return None


def _a2p_matrix(pl) -> np.ndarray:
    import ifcopenshell.util.placement as upl
    if pl is None:
        return np.eye(4)
    return np.asarray(upl.get_axis2placement(pl), float)


def _profile_points(profile) -> np.ndarray | None:
    """2-D points of an extrusion profile in the solid's frame."""
    if profile.is_a("IfcArbitraryClosedProfileDef"):
        c = profile.OuterCurve
        if c.is_a("IfcPolyline"):
            return np.asarray([p.Coordinates[:2] for p in c.Points], float)
        if c.is_a("IfcIndexedPolyCurve"):
            return np.asarray(c.Points.CoordList, float)[:, :2]
        return None
    if profile.is_a("IfcRectangleProfileDef"):
        x, y = profile.XDim / 2.0, profile.YDim / 2.0
        pts = np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
        if profile.Position is not None:
            M = _a2p_matrix(profile.Position)
            pts = pts @ M[:2, :2].T + M[:2, 3]
        return pts
    return None


def _body_footprint_local(el) -> np.ndarray | None:
    """Plan polygon (object-local metres) of the first extruded solid of the 'Body' representation."""
    r = _rep(el, "Body")
    if r is None:
        return None
    for it in r.Items:
        if it.is_a("IfcExtrudedAreaSolid"):
            pts = _profile_points(it.SweptArea)
            if pts is None:
                return None
            M = _a2p_matrix(it.Position)
            return pts @ M[:2, :2].T + M[:2, 3]
    return None


def _to_world(M: np.ndarray, pts_local: np.ndarray) -> np.ndarray:
    P = np.c_[pts_local[:, :2], np.zeros(len(pts_local)), np.ones(len(pts_local))]
    return (P @ M.T)[:, :2]


def _drop_closing(pts: np.ndarray) -> np.ndarray:
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        return pts[:-1]
    return pts


def _storey_of(el):
    import ifcopenshell.util.element as uel
    cur = el
    for _ in range(8):
        if cur is None:
            return None
        if cur.is_a("IfcBuildingStorey"):
            return cur
        nxt = uel.get_container(cur) or uel.get_aggregate(cur)
        if nxt is None:
            for r in getattr(cur, "FillsVoids", ()) or ():
                try:
                    nxt = r.RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement
                except Exception:
                    pass
        cur = nxt
    return None


def _apply(A: np.ndarray | None, pts: np.ndarray) -> list | None:
    if A is None:
        return None
    pts = np.atleast_2d(pts)[:, :2]
    return np.round(pts @ A[:, :2].T + A[:, 2], 4).tolist()


def read_back(ifc_path: str | Path) -> dict[str, Any]:
    """Walls, openings, spaces, columns and storeys of a built IFC in model metres and sheet pixels.

    Returns a dict with keys ``ifc_path``, ``schema``, ``project`` (the provenance properties of the project),
    ``storeys``, ``walls``, ``openings``, ``spaces``, ``columns``.  Coordinates ending in ``_m`` are
    model metres (x, y in the world frame); those ending in ``_px`` are sheet pixels.
    """
    import ifcopenshell
    f = ifcopenshell.open(str(ifc_path))
    proj = f.by_type("IfcProject")
    proj_l5 = _l5(proj[0]) if proj else {}

    def affines(props: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
        m2s = props.get("ModelToSheet")
        s2m = props.get("SheetToModel")
        return (np.asarray(json.loads(m2s), float) if m2s else None,
                np.asarray(json.loads(s2m), float) if s2m else None)

    storeys, st_aff = [], {}
    for st in f.by_type("IfcBuildingStorey"):
        props = _l5(st) or proj_l5
        m2s, s2m = affines(props)
        st_aff[st.GlobalId] = (m2s, props)
        storeys.append({"globalid": st.GlobalId, "name": st.Name, "elevation_m": float(st.Elevation or 0.0),
                        "plan_id": props.get("PlanId"), "px_per_m": props.get("PxPerM"),
                        "scale_basis": props.get("ScaleBasis"),
                        "model_to_sheet": None if m2s is None else m2s.tolist(),
                        "sheet_to_model": None if s2m is None else s2m.tolist()})

    def aff_of(el):
        st = _storey_of(el)
        if st is not None and st.GlobalId in st_aff:
            return st_aff[st.GlobalId][0], st.GlobalId
        m2s, _ = affines(proj_l5)
        return m2s, (st.GlobalId if st is not None else None)

    walls = []
    seen = set()
    for cls in WALL_CLASSES:
        for el in f.by_type(cls):
            if el.id() in seen:
                continue
            seen.add(el.id())
            M = _matrix(el)
            A, sg = aff_of(el)
            fp = _body_footprint_local(el)
            ax = _rep(el, "Axis")
            if ax is not None and ax.Items and ax.Items[0].is_a("IfcPolyline"):
                pl = np.asarray([p.Coordinates[:2] for p in ax.Items[0].Points], float)
                a_l, b_l = pl[0], pl[-1]
            elif fp is not None:
                from shapely.geometry import Polygon
                rect = np.asarray(Polygon(fp).minimum_rotated_rectangle.exterior.coords)[:4]
                e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
                if np.hypot(*e1) >= np.hypot(*e2):
                    a_l, b_l = 0.5 * (rect[0] + rect[3]), 0.5 * (rect[1] + rect[2])
                else:
                    a_l, b_l = 0.5 * (rect[0] + rect[1]), 0.5 * (rect[2] + rect[3])
            else:
                continue
            d = b_l - a_l
            L = float(np.hypot(*d))
            u = d / L if L > 1e-12 else np.array([1.0, 0.0])
            n = np.array([-u[1], u[0]])
            t = None
            if fp is not None:
                tt = (fp - a_l) @ n
                t = float(tt.max() - tt.min())
            ends = _to_world(M, np.vstack([a_l, b_l]))
            l5 = _l5(el)
            t_px = None
            if A is not None and t is not None:
                t_px = float(t * np.sqrt(abs(np.linalg.det(A[:, :2]))))
            kind = "curtain" if (el.is_a("IfcCurtainWall") or (getattr(el, "ObjectType", None) or "") == "CURTAIN") \
                else ("railing" if el.is_a("IfcRailing") else "wall")
            walls.append({"globalid": el.GlobalId, "ifc_class": el.is_a(), "kind": kind, "storey": sg,
                          "a_m": ends[0].round(6).tolist(), "b_m": ends[1].round(6).tolist(),
                          "length_m": L, "thickness_m": t,
                          "a_px": _apply(A, ends[0])[0] if A is not None else None,
                          "b_px": _apply(A, ends[1])[0] if A is not None else None,
                          "thickness_px": t_px, "element_id": l5.get("ElementId"),
                          "member_ids": json.loads(l5["MemberIds"]) if l5.get("MemberIds") else None,
                          "plan_id": l5.get("PlanId"), "source_globalid": l5.get("SourceGlobalId"),
                          "thickness_source": l5.get("ThicknessSource"), "part": l5.get("Part")})

    openings = []
    for cls in ("IfcDoor", "IfcWindow"):
        for el in f.by_type(cls):
            M = _matrix(el)
            A, sg = aff_of(el)
            w = float(el.OverallWidth or 0.0)
            ends = _to_world(M, np.array([[0.0, 0.0], [w, 0.0]]))
            host, op_gid = None, None
            for r in getattr(el, "FillsVoids", ()) or ():
                op = r.RelatingOpeningElement
                op_gid = op.GlobalId
                for v in getattr(op, "VoidsElements", ()) or ():
                    host = v.RelatingBuildingElement.GlobalId
                    break
                break
            l5 = _l5(el)
            openings.append({"globalid": el.GlobalId, "ifc_class": cls, "storey": sg, "width_m": w,
                             "height_m": float(el.OverallHeight or 0.0),
                             "a_m": ends[0].round(6).tolist(), "b_m": ends[1].round(6).tolist(),
                             "a_px": _apply(A, ends[0])[0] if A is not None else None,
                             "b_px": _apply(A, ends[1])[0] if A is not None else None,
                             "host_globalid": host, "opening_globalid": op_gid,
                             "element_id": l5.get("ElementId"), "plan_id": l5.get("PlanId"),
                             "source_globalid": l5.get("SourceGlobalId")})

    spaces = []
    for el in f.by_type("IfcSpace"):
        fp = _body_footprint_local(el)
        if fp is None:
            continue
        A, sg = aff_of(el)
        pw = _drop_closing(_to_world(_matrix(el), fp))
        l5 = _l5(el)
        spaces.append({"globalid": el.GlobalId, "name": el.Name, "long_name": getattr(el, "LongName", None),
                       "storey": sg, "polygon_m": pw.round(6).tolist(), "polygon_px": _apply(A, pw),
                       "element_id": l5.get("ElementId"), "plan_id": l5.get("PlanId"),
                       "printed_name": l5.get("PrintedName"), "source_globalid": l5.get("SourceGlobalId")})

    columns = []
    for el in f.by_type("IfcColumn"):
        fp = _body_footprint_local(el)
        if fp is None:
            continue
        A, sg = aff_of(el)
        pw = _drop_closing(_to_world(_matrix(el), fp))
        l5 = _l5(el)
        columns.append({"globalid": el.GlobalId, "storey": sg, "polygon_m": pw.round(6).tolist(),
                        "polygon_px": _apply(A, pw), "element_id": l5.get("ElementId"),
                        "plan_id": l5.get("PlanId"), "source_globalid": l5.get("SourceGlobalId")})

    return {"ifc_path": str(ifc_path), "schema": f.schema, "project": proj_l5, "storeys": storeys,
            "walls": walls, "openings": openings, "spaces": spaces, "columns": columns}
