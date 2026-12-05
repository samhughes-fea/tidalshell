"""Sector-layup blade files: layups published as chordwise sectors and station tables.

Many design reports (and PreComp inputs) describe a blade's structure not by surface arc
positions, as windIO does, but by **chord fractions**: a sector of the suction or pressure
surface between two x/c positions (measured from the leading edge), a stack of laminates in
each sector with thicknesses tabulated at span stations, and shear webs at given x/c. This
module reads such a description (one YAML file holding all its data, so a file hash
identifies the model) and converts it into the windIO blade description
(:class:`~tidalshell.io.windio.WindIOBlade`), so the reference-blade domain builds it like any
windIO blade.

File layout (lengths in metres, angles in degrees, SI material data)::

    format: sector_layup/1
    name: ...
    source: ...                       # citation(s), free text
    hub_radius: 1.0
    planform:                         # z from the blade root along the (straight) axis
      z: [...]
      chord: [...]
      twist_deg: [...]
      pitch_axis: {z: [...], values: [...]}   # chord fraction of the axis from the LE
      rthick: {z: [...], values: [...]}
      missing: [...]                  # planform items the source does not give
    airfoils: [{name, rthick, x: [...], y: [...]}]         # unit chord
    station_shapes: [{z, x: [...], y: [...]}]   # optional: the section at each station,
                                      # interpolated in z (replaces the airfoil family)
    materials: [{name, orth, E, G, nu, rho, Xt, Xc, S, ply_t, non_structural, missing}]
                                      # windIO conventions; non_structural: mass and
                                      # thickness only (no E needed); missing: properties
                                      # the source does not give (entries are placeholders)
    layers:                           # outer to inner, in stacking order
      - name: skin
        material: double_bias
        region: {from: [suction, 1.0], to: [pressure, 1.0]}   # (surface, x/c) to (surface, x/c);
                                      # x/c may be a table {z: [...], values: [...]}
        thickness: {z: [...], values: [...]}
        fiber_deg: 0.0
    webs:
      - name: fore_web
        x_c: 0.128                    # same x/c on both surfaces
        span: [z0, z1]
        layers: [{name, material, thickness: {z, values}, fiber_deg}]

A region runs along the outer mould line from its ``from`` point to its ``to`` point in the
windIO direction (trailing edge -> suction side -> leading edge -> pressure side -> trailing
edge); ``[suction, 1.0]`` is the trailing edge at the start of the loop, ``[pressure, 1.0]``
its end. Points are converted to arc positions on the same section polygons the domain
meshes, so sector edges land exactly where the file puts them. A web's x/c is where its
centreline meets the wall (``attach="mid_surface"``), the reference of the sector edges: a
web and a sector edge at the same x/c (a box spar's caps ending at its webs) are one line at
every station, however thick and curved the wall.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import ParameterError
from ..reference.arc import Loop
from .windio import (
    Airfoil,
    Curve,
    Layer,
    Material,
    Web,
    WindIOBlade,
    blade_geometry,
)

FORMAT = "sector_layup/1"
SURFACES = ("suction", "pressure")


def _curve(d: Mapping[str, Any], length: float) -> Curve:
    z = np.asarray(d["z"], dtype=np.float64)
    v = np.asarray(d["values"], dtype=np.float64)
    if z.size != v.size or z.size < 2:
        raise ParameterError("a tabulated quantity needs matching z and values (>= 2)")
    if np.any(np.diff(z) <= 0.0):
        raise ParameterError("z must increase")
    return Curve(z / length, v)


def _tuple(v: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in v) if isinstance(v, list) else (float(v),)


def arc_of(loop: Loop, surface: str, x_c: float) -> float:
    """Non-dimensional arc position of the point at chord fraction ``x_c`` (from the leading
    edge) on one surface of a section loop."""
    if surface not in SURFACES:
        raise ParameterError(f"surface must be one of {SURFACES}, got {surface!r}")
    if not 0.0 <= x_c <= 1.0:
        raise ParameterError(f"x/c must lie in [0, 1], got {x_c}")
    c = (loop.points - loop.origin) @ loop.axis  # chord coordinate, 0 at the TE midpoint
    target = (1.0 - x_c) * float(c[loop.le])
    side = slice(0, loop.le + 1) if surface == "suction" else slice(loop.le, None)
    cs, ss = c[side], loop.cum[side]
    order = np.argsort(cs, kind="stable")
    return float(np.interp(target, cs[order], ss[order])) / loop.length


def read_sector_layup(path: str | Path, n_z: int = 121,
                      allow_missing: bool = False) -> WindIOBlade:
    """Read a sector-layup file into the windIO blade description.

    Materials may list properties their source does not give (``missing``); such a file
    describes geometry and mass but not stiffness or strength, so it is refused unless
    ``allow_missing`` (geometry and mass checks only)."""
    import yaml

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if d.get("format") != FORMAT:
        raise ParameterError(f"{path}: not a {FORMAT} file")
    gaps = {m["name"]: m["missing"] for m in d["materials"] if m.get("missing")}
    if d["planform"].get("missing"):
        gaps["planform"] = d["planform"]["missing"]
    if gaps and not allow_missing:
        raise ParameterError(f"{path}: material properties not given by the source: {gaps}")
    pf = d["planform"]
    z = np.asarray(pf["z"], dtype=np.float64)
    length = float(z[-1])
    if z[0] != 0.0:
        raise ParameterError("planform z must start at the blade root (0)")
    grid = z / length
    airfoils = tuple(Airfoil(a["name"], float(a["rthick"]),
                             np.column_stack([a["x"], a["y"]]).astype(np.float64), ())
                     for a in d["airfoils"])
    materials = {m["name"]: Material(
        m["name"], bool(m.get("orth", 0)), _tuple(m.get("E", 0.0)), _tuple(m.get("G", 0.0)),
        _tuple(m.get("nu", 0.3)), float(m["rho"]), _tuple(m.get("Xt", 0.0)),
        _tuple(m.get("Xc", 0.0)), _tuple(m["S"]) if "S" in m else None,
        float(m["ply_t"]) if "ply_t" in m else None, bool(m.get("non_structural", False)))
        for m in d["materials"]}
    zero = Curve(np.array([0.0, 1.0]), np.zeros(2))
    base = WindIOBlade(
        name=str(d.get("name", Path(path).stem)), length=length,
        hub_radius=float(d.get("hub_radius", 0.0)), cone_deg=0.0,
        ref_z=Curve(grid, z), ref_x=zero, ref_y=zero,
        chord=Curve(grid, np.asarray(pf["chord"], dtype=np.float64)),
        twist_deg=Curve(grid, np.asarray(pf["twist_deg"], dtype=np.float64)),
        pitch_offset=Curve(grid, np.zeros_like(grid)),
        rthick=_curve(pf["rthick"], length), airfoils=airfoils, anchors={}, layers=(),
        webs=(), materials=materials)
    pa = _curve(pf["pitch_axis"], length)
    sg = np.unique(np.concatenate([grid, pa.grid]))
    base = _replace(base, pitch_offset=Curve(sg, pa(sg) * base.chord(sg)))
    if d.get("station_shapes"):
        from ..blade.airfoil import StationShapes
        from .windio import TabulatedAirfoilFamily, normalise_airfoil

        n_pts = TabulatedAirfoilFamily().n_points
        zs_shape, shapes = [], []
        for sh in d["station_shapes"]:
            psi, ys, yp = normalise_airfoil(np.asarray(sh["x"], float), np.asarray(sh["y"], float),
                                            n_pts)
            upper = np.column_stack([psi[::-1], ys[::-1]])
            lower = np.column_stack([psi[1:], yp[1:]])
            zs_shape.append(float(sh["z"]))
            shapes.append(tuple(map(tuple, np.vstack([upper, lower]).tolist())))
        base = _replace(base, station_shapes=StationShapes(tuple(zs_shape), tuple(shapes)))

    # arc positions of every (surface, x/c) point used, on the meshed section polygons
    geometry = blade_geometry(base)
    s_grid = np.linspace(0.0, 1.0, n_z)
    loops = [Loop.of(geometry.section_polygon(float(zk))) for zk in s_grid * length]
    anchors: dict[str, dict[str, Curve]] = {}

    def anchor(surface: str, x_c: Any) -> tuple[Curve, str]:
        if isinstance(x_c, Mapping):  # x/c along the span
            xc = _curve(x_c, length)
            name = f"{surface}@{x_c.get('name', 'table' + str(id(x_c)))}"
            values = np.array([arc_of(lp, surface, float(np.clip(xc(sk), 0.0, 1.0)))
                               for lp, sk in zip(loops, s_grid, strict=True)])
        elif surface == "suction" and float(x_c) == 1.0:
            name, values = "TE.suction", np.zeros(n_z)
        elif surface == "pressure" and float(x_c) == 1.0:
            name, values = "TE.pressure", np.ones(n_z)
        else:
            name = f"{surface}@{float(x_c):g}"
            values = np.array([arc_of(lp, surface, float(x_c)) for lp in loops])
        c = anchors.setdefault(name, {"start_nd_arc": Curve(s_grid, values)})["start_nd_arc"]
        return c, f"{name}.start_nd_arc"

    def point(p: Sequence[Any]) -> tuple[str, Any]:
        return str(p[0]), p[1] if isinstance(p[1], Mapping) else float(p[1])

    le = np.array([arc_of(lp, "suction", 0.0) for lp in loops])
    anchors["LE"] = {"start_nd_arc": Curve(s_grid, le)}
    layers = []
    for L in d.get("layers", []):
        r = L["region"]
        a0, n0 = anchor(*point(r["from"]))
        a1, n1 = anchor(*point(r["to"]))
        t = _curve(L["thickness"], length)
        layers.append(Layer(L["name"], L["material"], t,
                            Curve(np.array([0.0, 1.0]), np.full(2, float(L.get("fiber_deg", 0.0)))),
                            a0, a1, n0, n1, (float(t.grid[0]), float(t.grid[-1]))))
    webs = []
    for W in d.get("webs", []):
        x_c = W["x_c"] if isinstance(W["x_c"], Mapping) else float(W["x_c"])
        s0, _ = anchor("suction", x_c)
        s1, _ = anchor("pressure", x_c)
        span = (float(W["span"][0]) / length, float(W["span"][1]) / length)
        webs.append(Web(W["name"], s0, s1, span, attach="mid_surface"))
        for L in W["layers"]:
            t = _curve(L["thickness"], length)
            layers.append(Layer(f"{W['name']}.{L['name']}", L["material"], t,
                                Curve(np.array([0.0, 1.0]),
                                      np.full(2, float(L.get("fiber_deg", 0.0)))),
                                s0, s1, "", "", span, W["name"]))
    unknown = {L.material for L in layers} - set(materials)
    if unknown:
        raise ParameterError(f"layers use undefined materials: {sorted(unknown)}")
    return _replace(base, anchors=anchors, layers=tuple(layers), webs=tuple(webs))


def _replace(w: WindIOBlade, **changes: Any) -> WindIOBlade:
    from dataclasses import replace

    return replace(w, **changes)


__all__ = ["FORMAT", "arc_of", "read_sector_layup"]
