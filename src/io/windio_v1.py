"""windIO version 1 turbine files mapped onto the version 2 layout read by
:func:`tidalshell.io.windio.read_windio`.

Version 1 (WISDEM 3 and pyNuMAD-era files) differs from version 2 in names, units and
in how the structure places its layers. The mapping follows the official converter
(windIO's ``windIO2windIO.py``, v1.0 -> v2.1) and WISDEM's version 1 semantics:

* outer shape: ``outer_shape_bem`` -> ``outer_shape``, its reference axis -> the blade's;
  twist rad -> deg; ``pitch_axis`` (chord fraction) -> ``section_offset_y`` = pitch_axis x
  chord on the chord grid; ``rthick`` = PCHIP of the airfoils' relative thicknesses over
  ``airfoil_position``, at most 1;
* airfoils: ``relative_thickness`` -> ``rthick``; polars ``c_l``/``c_d``/``c_m`` (angle of
  attack in rad) -> ``re_sets`` with ``cl``/``cd``/``cm`` in deg; hub cone rad -> deg;
* control: the fields version 1 gives (``torque.VS_minspd`` and ``VS_maxspd`` rad/s -> rpm,
  ``torque.tsr``, ``pitch.min_pitch`` rad -> deg as the fine pitch);
* structure (``internal_structure_2d_fem`` -> ``structure``): every web and layer becomes
  an anchor of its own name holding its explicit arcs and its parametric definition;
  ``start_nd_arc: {fixed: X}`` starts at X's end (``TE``: arc 0), ``end_nd_arc: {fixed: X}``
  ends at X's start (``TE``: arc 1); ``width`` with one fixed edge places the other edge,
  with ``midpoint_nd_arc: {fixed: LE|TE}`` it is a band centred there; ``rotation:
  {fixed: twist}`` with ``offset_y_pa`` is a plane through the reference axis normal to the
  local chord (version 2 ``plane_type1``, rotation 0) cutting the ``side`` surface (webs:
  both). A layer or web spans its table's grid (``start_nd_grid``/``end_nd_grid``). The
  ``LE`` anchor is the midpoint of the arcs of the layer centred on the leading edge (the
  leading edge those arcs were computed with), as in the converter.

Not mapped (refused, rather than guessed): tabulated plane rotations other than ``fixed:
twist``, and non-zero version 1 fibre orientations (their unit is not confirmed here).
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np

from ..core.errors import ParameterError


def is_v1(d: Mapping[str, Any]) -> bool:
    """Whether a parsed turbine file is windIO version 1."""
    b = d.get("components", {}).get("blade", {})
    return "outer_shape_bem" in b or "internal_structure_2d_fem" in b


def to_v2(d: Mapping[str, Any]) -> dict[str, Any]:
    """A version 1 turbine dictionary in the version 2 layout (a new dictionary)."""
    out = deepcopy(dict(d))
    comp = out["components"]
    b = comp["blade"]
    osb = b.pop("outer_shape_bem")
    b["reference_axis"] = osb.pop("reference_axis")
    b["outer_shape"] = _outer_shape(osb, out["airfoils"])
    b["structure"] = _structure(b.pop("internal_structure_2d_fem"))
    ep = b.pop("elastic_properties_mb", {}).get("six_x_six")
    if ep is not None:
        b["structure"]["elastic_properties"] = _six_x_six(ep)
    hub = comp.get("hub", {})
    if "outer_shape_bem" in hub:
        h = hub["outer_shape_bem"]
        comp["hub"] = {k: v for k, v in h.items() if k != "cone_angle"}
        if "cone_angle" in h:
            comp["hub"]["cone_angle"] = float(np.rad2deg(h["cone_angle"]))
    out["airfoils"] = [_airfoil(a) for a in out["airfoils"]]
    out["control"] = _control(out.get("control", {}), out.get("assembly", {}))
    return out


def _outer_shape(osb: Mapping[str, Any], airfoils: list[Mapping[str, Any]]
                 ) -> dict[str, Any]:
    from scipy.interpolate import PchipInterpolator

    chord = osb["chord"]
    g = np.asarray(chord["grid"], dtype=np.float64)
    c = np.asarray(chord["values"], dtype=np.float64)
    pa = np.interp(g, osb["pitch_axis"]["grid"], osb["pitch_axis"]["values"])
    pos = osb["airfoil_position"]
    rt_of = {a["name"]: float(a["relative_thickness"]) for a in airfoils}
    missing = [n for n in pos["labels"] if n not in rt_of]
    if missing:
        raise ParameterError(f"airfoil_position names airfoils not in the file: {missing}")
    rthick = PchipInterpolator(pos["grid"], [rt_of[n] for n in pos["labels"]])(g)
    out = {k: v for k, v in osb.items() if k not in ("pitch_axis", "airfoil_position")}
    out["twist"] = {"grid": list(osb["twist"]["grid"]),
                    "values": np.rad2deg(osb["twist"]["values"]).tolist()}
    out["section_offset_y"] = {"grid": g.tolist(), "values": (pa * c).tolist()}
    out["rthick"] = {"grid": g.tolist(), "values": np.minimum(rthick, 1.0).tolist()}
    out["airfoils"] = [{"name": n, "spanwise_position": float(s)}
                       for n, s in zip(pos["labels"], pos["grid"], strict=True)]
    return out


#: version 1 lists each 6x6 matrix as its upper triangle, row by row
_KIJ = tuple(f"K{i}{j}" for i in range(1, 7) for j in range(i, 7))


def _six_x_six(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Version 1 ``six_x_six`` beam properties in the version 2 layout (as the official
    converter: K33 = EA, K44 = EI edgewise, K55 = EI flapwise, K66 = GJ; mass = M11)."""
    k = np.asarray(ep["stiff_matrix"]["values"], dtype=np.float64)
    m = np.asarray(ep["inertia_matrix"]["values"], dtype=np.float64)
    stiff: dict[str, Any] = {"grid": list(ep["stiff_matrix"]["grid"])}
    stiff.update({name: k[:, i].tolist() for i, name in enumerate(_KIJ)})
    inertia = {"grid": list(ep["inertia_matrix"]["grid"]), "mass": m[:, 0].tolist(),
               "cm_x": (m[:, 10] / m[:, 0]).tolist(), "cm_y": (-m[:, 5] / m[:, 0]).tolist(),
               "i_edge": m[:, 15].tolist(), "i_flap": m[:, 18].tolist(),
               "i_plr": m[:, 20].tolist(), "i_cp": (-m[:, 16]).tolist()}
    return {"stiffness_matrix": stiff, "inertia_matrix": inertia}


def _airfoil(a: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in a.items() if k not in ("relative_thickness", "polars")}
    out["rthick"] = float(a["relative_thickness"])

    def deg(t: Mapping[str, Any]) -> dict[str, Any]:
        return {"grid": np.rad2deg(t["grid"]).tolist(), "values": list(t["values"])}

    out["polars"] = [{"configuration": p.get("configuration", "default"),
                      "re_sets": [{"re": float(p["re"]), "cl": deg(p["c_l"]),
                                   "cd": deg(p["c_d"]), "cm": deg(p["c_m"])}]}
                     for p in a.get("polars", [])]
    return out


def _control(c: Mapping[str, Any], assembly: Mapping[str, Any]) -> dict[str, Any]:
    torque, pitch = c.get("torque", {}), c.get("pitch", {})
    out: dict[str, Any] = {}
    if "rated_power" in assembly:
        out["rated_power"] = assembly["rated_power"]
    if "VS_minspd" in torque:
        out["min_rotor_speed"] = float(torque["VS_minspd"]) * 30.0 / np.pi
    if "VS_maxspd" in torque:
        out["rated_rotor_speed"] = float(torque["VS_maxspd"]) * 30.0 / np.pi
    if "tsr" in torque:
        out["optimal_tsr"] = torque["tsr"]
    if "min_pitch" in pitch:
        out["fine_pitch"] = float(np.rad2deg(pitch["min_pitch"]))
    return out


def _structure(st: Mapping[str, Any]) -> dict[str, Any]:
    anchors: list[dict[str, Any]] = [
        {"name": "TE", "start_nd_arc": {"grid": [0.0, 1.0], "values": [0.0, 0.0]},
         "end_nd_arc": {"grid": [0.0, 1.0], "values": [1.0, 1.0]}}]
    webs = []
    for w in st.get("webs", []):
        anchor = _anchor(w, web=True)
        if anchor is None:
            raise ParameterError(f"web {w['name']!r} has no position (no arcs, no plane)")
        anchors.append(anchor)
        g = _extent(w, ("start_nd_arc", "offset_y_pa", "end_nd_arc"))
        webs.append({"name": w["name"],
                     "start_nd_arc": {"anchor": {"name": w["name"], "handle": "start_nd_arc"}},
                     "end_nd_arc": {"anchor": {"name": w["name"], "handle": "end_nd_arc"}},
                     "start_nd_grid": g[0], "end_nd_grid": g[1]})
    layers = []
    for L in st["layers"]:
        fo = L.get("fiber_orientation")
        if fo is not None and np.any(np.asarray(fo["values"], dtype=np.float64) != 0.0):
            raise ParameterError(f"layer {L['name']!r}: non-zero windIO v1 fibre orientations "
                                 "are not mapped (unit not confirmed)")
        g = _extent(L, ("thickness",))
        layer: dict[str, Any] = {
            "name": L["name"], "material": L["material"], "thickness": L["thickness"],
            "fiber_orientation": fo or {"grid": [0.0, 1.0], "values": [0.0, 0.0]},
            "start_nd_grid": g[0], "end_nd_grid": g[1]}
        if "n_plies" in L:
            layer["n_plies"] = L["n_plies"]
        if "web" in L:
            layer["web"] = L["web"]
            layer["start_nd_arc"] = {"grid": [0.0, 1.0], "values": [0.0, 0.0]}
            layer["end_nd_arc"] = {"grid": [0.0, 1.0], "values": [1.0, 1.0]}
        else:
            anchor = _anchor(L, web=False)
            if anchor is not None:
                anchors.append(anchor)
            layer["start_nd_arc"] = {"anchor": _edge_ref(L, "start_nd_arc", anchor)}
            layer["end_nd_arc"] = {"anchor": _edge_ref(L, "end_nd_arc", anchor)}
        layers.append(layer)
    le = _le_anchor(st["layers"])
    if le is not None:
        anchors.insert(1, le)
    return {"anchors": anchors, "webs": webs, "layers": layers}


def _le_anchor(layers: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The leading edge the file's arcs were computed with: the midpoint of the tabulated
    arcs of the first layer centred on it (``midpoint_nd_arc: {fixed: LE}``), as the
    official converter takes it. None when no layer gives it (the reader then takes the
    section's most forward point)."""
    for L in layers:
        s0, s1 = L.get("start_nd_arc"), L.get("end_nd_arc")
        if (_fixed(L, "midpoint_nd_arc") == "LE" and isinstance(s0, Mapping) and "grid" in s0
                and isinstance(s1, Mapping) and "grid" in s1):
            g = np.union1d(s0["grid"], s1["grid"])
            mid = 0.5 * (np.interp(g, s0["grid"], s0["values"])
                         + np.interp(g, s1["grid"], s1["values"]))
            return {"name": "LE", "start_nd_arc": {"grid": g.tolist(), "values": mid.tolist()}}
    return None


def _extent(e: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[float, float]:
    for k in keys:
        t = e.get(k)
        if isinstance(t, Mapping) and "grid" in t:
            return float(t["grid"][0]), float(t["grid"][-1])
    return 0.0, 1.0


def _fixed(e: Mapping[str, Any], key: str) -> str | None:
    v = e.get(key)
    return str(v["fixed"]) if isinstance(v, Mapping) and "fixed" in v else None


def _ref(name: str, edge: str) -> dict[str, str]:
    """Version 1 ``fixed``: a start fixed to X is X's end, an end fixed to X is X's start;
    the trailing edge (TE) is arc 0 at a start and arc 1 at an end."""
    if name == "TE":
        return {"name": "TE", "handle": edge}
    return {"name": name,
            "handle": "end_nd_arc" if edge == "start_nd_arc" else "start_nd_arc"}


def _edge_ref(L: Mapping[str, Any], edge: str, anchor: Mapping[str, Any] | None
              ) -> dict[str, str]:
    f = _fixed(L, edge)
    if f is not None:
        return _ref(f, edge)
    if anchor is None:
        raise ParameterError(f"layer {L['name']!r} has no {edge} (no arc, no fixed anchor, "
                             "no parametric definition)")
    return {"name": L["name"], "handle": edge}


def _anchor(e: Mapping[str, Any], web: bool) -> dict[str, Any] | None:
    """The anchor holding an entity's own arcs: explicit tables and the parametric
    definition (None when both edges are fixed to other anchors)."""
    a: dict[str, Any] = {"name": e["name"]}
    for edge in ("start_nd_arc", "end_nd_arc"):
        t = e.get(edge)
        if isinstance(t, Mapping) and "grid" in t:
            a[edge] = {"grid": list(t["grid"]), "values": list(t["values"])}
        elif _fixed(e, edge) is not None:
            a[edge] = {"anchor": _ref(str(_fixed(e, edge)), edge)}
    if "offset_y_pa" in e:
        rot = e.get("rotation")
        if not (isinstance(rot, Mapping) and rot.get("fixed") == "twist"):
            raise ParameterError(f"{e['name']!r}: only 'rotation: {{fixed: twist}}' planes are "
                                 "mapped")
        a["plane_intersection"] = {
            "side": "both" if web else e["side"],
            "defines": ["start_nd_arc", "end_nd_arc"] if web else ["midpoint_nd_arc"],
            "plane_type1": {"anchor_curve": "reference_axis", "rotation": 0.0},
            "offset": e["offset_y_pa"]}
    mid = _fixed(e, "midpoint_nd_arc")
    if mid is not None:
        a["midpoint_nd_arc"] = {"anchor": {"name": mid, "handle": "start_nd_arc"}}
    if "width" in e:
        start, end = _fixed(e, "start_nd_arc"), _fixed(e, "end_nd_arc")
        if start is not None and end is not None:
            raise ParameterError(f"{e['name']!r} fixes both edges and also gives a width")
        defines = (["end_nd_arc"] if start is not None else
                   ["start_nd_arc"] if end is not None else ["start_nd_arc", "end_nd_arc"])
        if defines == ["start_nd_arc", "end_nd_arc"] and mid is None and "offset_y_pa" not in e:
            if not all(k in a and "grid" in a[k] for k in ("start_nd_arc", "end_nd_arc")):
                raise ParameterError(f"{e['name']!r} gives a width but no midpoint, plane or "
                                     "fixed edge")
        else:
            a["width"] = {"defines": defines, "grid": list(e["width"]["grid"]),
                          "values": list(e["width"]["values"])}
    own = [k for k in a if k != "name"]
    if not own or all(isinstance(a[k], Mapping) and "anchor" in a[k] for k in own):
        return None
    return a
