"""windIO v2 parametric anchors: arc positions from plane intersections, widths and offsets.

windIO anchors may be given as explicit non-dimensional arc tables (``start_nd_arc``,
``end_nd_arc``) or parametrically. This module resolves the parametric forms on the blade's
own sections, following WISDEM's construction (``wisdem.glue_code.gc_WT_DataStruc``), so a
file that defines layers by widths and offsets (or a windIO v1 file mapped onto them) yields
the arcs WISDEM would compute:

* ``plane_intersection`` (``plane_type1``: a plane at ``offset`` [m] from the reference axis,
  normal to the chord rotated by ``rotation`` [deg]): its intersection with the ``side``
  surface (``suction``, ``pressure`` or ``both``: start on the suction, end on the pressure
  side) defines ``midpoint_nd_arc`` or ``start_nd_arc``/``end_nd_arc``. The section frame is
  WISDEM's: x along the chord from the reference (pitch) axis, positive towards the trailing
  edge, sections untwisted. WISDEM takes the nearest discrete surface point; this module
  interpolates along the surface;
* ``width`` [m] with ``defines``: start and end at -/+ width / 2 (along the arc) about the
  midpoint, or the end at ``width`` from the trailing edge's start (``end_nd_arc`` only), or
  the start at ``width`` before its end (``start_nd_arc`` only);
* ``midpoint_nd_arc``: another anchor's handle (e.g. the leading edge) or a table; a band
  centred on the trailing edge (``TE``) runs through the seam (start near 1, end near 0);
* ``offset_arc`` [m] / ``offset_nd_arc``: another anchor's handle plus an offset;
* ``start_nd_arc`` / ``end_nd_arc`` given as another anchor's handle (windIO v1 ``fixed``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..core.errors import ParameterError
from ..core.types import FloatArray


def _table(d: Mapping[str, Any], grid: FloatArray) -> FloatArray:
    g = np.asarray(d["grid"], dtype=np.float64)
    v = np.asarray(d["values"], dtype=np.float64)
    return np.asarray(np.interp(grid, g, v))


def surface_arc(section: FloatArray, side: str, offset: float, rotation_deg: float = 0.0
                ) -> float:
    """Non-dimensional arc (0 at the trailing edge, suction side first) of the point on one
    surface whose x, in the chord frame rotated by ``rotation_deg``, equals ``offset``.
    ``section``: the dimensional section TE -> suction -> LE -> pressure -> TE, x along the
    chord from the reference axis (towards the TE)."""
    xy = np.asarray(section, dtype=np.float64)
    th = np.radians(rotation_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xr = (xy @ rot.T)[:, 0]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    le = int(np.argmin(xy[:, 0]))
    if side == "suction":
        xs, ss = xr[: le + 1], arc[: le + 1]
    elif side == "pressure":
        xs, ss = xr[le:], arc[le:]
    else:
        raise ParameterError(f"side must be 'suction' or 'pressure', got {side!r}")
    order = np.argsort(xs, kind="stable")
    return float(np.interp(offset, xs[order], ss[order])) / float(arc[-1])


def resolve(defs: Mapping[str, Mapping[str, Any]], known: dict[str, dict[str, FloatArray]],
            grid: FloatArray, section: Callable[[float], FloatArray]
            ) -> dict[str, dict[str, FloatArray]]:
    """Arcs (on ``grid``) of every parametric anchor in ``defs``; ``known`` holds the anchors
    with explicit arcs (name -> {handle: values on grid}) and receives the resolved ones; an
    anchor in both keeps its explicit arcs (others depend on those) and gains the rest.
    ``section(s)`` gives the dimensional section at span fraction s."""
    sections = [np.asarray(section(float(s))) for s in grid]
    lengths = np.array([float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
                        for p in sections])
    pending = dict(defs)
    while pending:
        progressed = False
        for name, d in list(pending.items()):
            out = _resolve_one(d, known, grid, sections, lengths, known.get(name, {}))
            if out is None:
                continue
            known[name] = {**out, **known.get(name, {})}
            del pending[name]
            progressed = True
        if not progressed:
            raise ParameterError(f"anchors reference unresolved anchors: {sorted(pending)}")
    return known


def provides(d: Mapping[str, Any]) -> set[str]:
    """The arc handles (``start_nd_arc``, ``end_nd_arc``) a parametric definition gives."""
    out: set[str] = set()
    pi = d.get("plane_intersection")
    if pi is not None:
        out |= {"start_nd_arc", "end_nd_arc"} if pi["side"] == "both" else \
            set(pi["defines"]) - {"midpoint_nd_arc"}
    for key in ("offset_arc", "offset_nd_arc"):
        if key in d:
            out.add(d[key]["defines"])
    for edge in ("start_nd_arc", "end_nd_arc"):
        e = d.get(edge)
        if isinstance(e, Mapping) and "anchor" in e:
            out.add(edge)
    if "width" in d:
        out |= set(d["width"]["defines"])
    elif "midpoint_nd_arc" in d or (pi is not None and "midpoint_nd_arc" in pi["defines"]):
        out.add("start_nd_arc")
    return out


def _handle(ref: Mapping[str, Any], known: dict[str, dict[str, FloatArray]]
            ) -> FloatArray | None:
    a = known.get(ref["name"])
    return None if a is None else a.get(ref["handle"])


def _resolve_one(d: Mapping[str, Any], known: dict[str, dict[str, FloatArray]],
                 grid: FloatArray, sections: list[FloatArray], lengths: FloatArray,
                 own: Mapping[str, FloatArray]) -> dict[str, FloatArray] | None:
    """One anchor's arcs; ``own``: its explicit arcs (a width runs from those)."""
    out: dict[str, FloatArray] = dict(own)
    mid: FloatArray | None = None
    pi = d.get("plane_intersection")
    if pi is not None:
        if "plane_type1" not in pi:
            raise ParameterError("only plane_type1 plane intersections are supported")
        p1 = pi["plane_type1"]
        if p1.get("anchor_curve", "reference_axis") != "reference_axis":
            raise ParameterError("plane_type1 must be anchored on the reference axis")
        rot = float(p1.get("rotation", 0.0))
        off = _table(pi["offset"], grid)
        side = pi["side"]
        defines = list(pi["defines"])
        if side == "both":
            out["start_nd_arc"] = np.array([surface_arc(p, "suction", o, rot)
                                            for p, o in zip(sections, off, strict=True)])
            out["end_nd_arc"] = np.array([surface_arc(p, "pressure", o, rot)
                                          for p, o in zip(sections, off, strict=True)])
        else:
            vals = np.array([surface_arc(p, side, o, rot)
                             for p, o in zip(sections, off, strict=True)])
            for k in defines:
                if k == "midpoint_nd_arc":
                    mid = vals
                else:
                    out[k] = vals
    for edge in ("start_nd_arc", "end_nd_arc"):
        e = d.get(edge)
        if isinstance(e, Mapping) and "anchor" in e:
            base = _handle(e["anchor"], known)
            if base is None:
                return None
            out[edge] = base
    m = d.get("midpoint_nd_arc")
    seam = False
    if m is not None:
        if "anchor" in m:
            mid = _handle(m["anchor"], known)
            if mid is None:
                return None
            seam = m["anchor"]["name"] == "TE"
        else:
            mid = _table(m, grid)
    for key, scale in (("offset_arc", True), ("offset_nd_arc", False)):
        o = d.get(key)
        if o is not None:
            base = _handle(o["anchor"], known)
            if base is None:
                return None
            delta = _table(o, grid)
            out[o["defines"]] = base + (delta / lengths if scale else delta)
    w = d.get("width")
    if w is not None:
        width = _table(w, grid) / lengths
        defines = list(w["defines"])
        if mid is not None and set(defines) == {"start_nd_arc", "end_nd_arc"}:
            out["start_nd_arc"] = mid - 0.5 * width
            out["end_nd_arc"] = mid + 0.5 * width
            if seam:  # centred on the trailing edge: the band runs through the seam
                return {k: np.mod(v, 1.0) for k, v in out.items()}
        elif defines == ["end_nd_arc"]:
            out["end_nd_arc"] = out.get("start_nd_arc", np.zeros_like(width)) + width
        elif defines == ["start_nd_arc"]:
            out["start_nd_arc"] = out.get("end_nd_arc", np.ones_like(width)) - width
        else:
            raise ParameterError(f"unsupported width definition {defines}")
    if mid is not None and "start_nd_arc" not in out:
        out["start_nd_arc"] = mid
    if not out:
        raise ParameterError("anchor has no explicit or parametric arc definition")
    return {k: np.clip(v, 0.0, 1.0) for k, v in out.items()}
