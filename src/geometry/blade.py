"""Kernel ``BladeGeometry`` from tidalshell's inputs (plan step T2): a parametric blade
(``kernel_blade_from_params``) or a windIO file (``kernel_blade_from_windio``).

A windIO file is read by the kernel (``blade_from_windio``): spar caps are the
one-sided bands between the outer web feet (``cap_id="between_webs"``) and the skin
gauge is every layer that covers the whole loop. tidalshell adds only the partition
stacks. A blade another format's adapter built has no file; it still goes through the
loft below, which is deprecated.

For a parametric blade the kernel owns the loft. ``BladeGeometry.from_section``
refines stations until a linear loft of tidalshell's section lies within
``OML_TOLERANCE``. Twist is tidalshell's number with ``twist_sense="nose_down"``.
Webs and cap edges are metres from the pitch axis (``web_x_from_pitch``,
``cap_x_from_pitch``); a stringer's span laws are ``position_law`` and
``depth_law``. Each web and each cap side has its own thickness. ``wall_reference``
is ``mid`` or ``oml``, and a chord-fraction web takes ``web_tilt_deg``.

**Still here.** A cap layup has to be the skin layup plus the cap's own plies:
the kernel stacks that extra on the skin, and there is no other reading. Cap edges
stay on the kernel mid-plane (``cap_edge_reference`` default). A stringer's
thickness is one number. The trailing-edge bond and the core are not walls.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ..blade.airfoil import BladeGeometry as PlanformGeometry
from ..composite.materials import LayupLibrary
from ..core.errors import ParameterError
from ..core.laws import ZLaw
from ..core.types import FloatArray
from ..params import LawSpec, ModelParams
from .kernel import kernel_version
from .layers import windio_blade_layers
from .stacks import ParametricStacks, WindioStacks, install_stacks, reference_gauges

#: spanwise knots handed to the kernel loft (law knots and topology events are added)
N_STATIONS = 81
#: points per surface of each station airfoil
N_AIRFOIL_POINTS = 161
#: the same for a windIO blade, matching tidalshell's own windIO sections
N_WINDIO_AIRFOIL_POINTS = 241
#: largest departure [m] of the kernel's linear loft from tidalshell's section
OML_TOLERANCE = 1e-4
#: how the kernel's windIO reader picks a file's spar caps: the one-sided bands between
#: the outer web feet, whatever their names
CAP_ID = "between_webs"


def _knots(law: ZLaw) -> list[float]:
    return [float(z) for z in getattr(law, "z", ())]


def planform_stations(g: PlanformGeometry, extra: Sequence[float] = (),
                      n_stations: int = N_STATIONS) -> FloatArray:
    """Station z the loft must keep: ``n_stations`` evenly spaced, every law knot, the
    ends of the root-circle blend and ``extra`` (topology events), inside ``[0, span]``."""
    zs = list(np.linspace(0.0, g.span, n_stations))
    for law in (g.chord, g.twist_deg, g.thickness_ratio, g.pitch_axis, g.te_thickness,
                g.prebend_x, g.prebend_y):
        zs.extend(_knots(law))
    zs.extend((g.root_cylinder_end, g.transition_end))
    if g.station_shapes is not None:
        zs.extend(g.station_shapes.z)
    zs.extend(float(z) for z in extra)
    span = float(g.span)
    tol = 1e-9 * max(1.0, span)
    kept = sorted({round(float(z), 9) for z in zs if -tol <= z <= span + tol})
    return np.clip(np.asarray(kept, dtype=np.float64), 0.0, span)


def _station_frame(g: PlanformGeometry, z: float) -> tuple[FloatArray, float, float]:
    """tidalshell's local section at z as a unit airfoil, its x extent and pitch fraction."""
    local = g.local_section(z)
    x0, x1 = float(local[:, 0].min()), float(local[:, 0].max())
    extent = x1 - x0
    if extent <= 0.0:
        raise ParameterError(f"the section at z = {z:g} has no chordwise extent")
    unit = np.column_stack([(local[:, 0] - x0) / extent, local[:, 1] / extent])
    return unit, extent, -x0 / extent


def polyline_gap(points: FloatArray, loop: FloatArray) -> float:
    """Largest distance from ``points`` to the closed polyline ``loop`` (both (n, 2))."""
    from scipy.spatial import cKDTree

    loop = np.asarray(loop, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    n = len(loop)
    _, near = cKDTree(loop).query(pts, k=min(4, n))
    near = np.atleast_2d(near)
    seg = np.concatenate([near, (near - 1) % n], axis=1)
    p0 = loop[seg]
    d = loop[(seg + 1) % n] - p0
    q = pts[:, None, :] - p0
    t = np.clip(np.einsum("ijk,ijk->ij", q, d) / np.maximum(np.einsum("ijk,ijk->ij", d, d),
                                                            1e-300), 0.0, 1.0)
    r = np.linalg.norm(q - t[..., None] * d, axis=2).min(axis=1)
    return float(r.max())


def oml_gap(g: PlanformGeometry, blade: Any, z: float) -> float:
    """How far tidalshell's OML vertices at z lie from the kernel's OML there [m]."""
    return polyline_gap(g.section_polygon(z), np.asarray(blade.oml_polyline(z))[:-1, :2])


def _planform_section(g: PlanformGeometry) -> Callable[[float], tuple[Any, ...]]:
    """``section(z)`` for ``BladeGeometry.from_section``: tidalshell's blend, its twist."""
    from implicit_geometry_kernel import Airfoil

    def section(z: float) -> tuple[Any, ...]:
        unit, chord, pivot = _station_frame(g, z)
        twist = float(g.twist_deg.scalar(z))
        offset = (float(g.prebend_x.scalar(z)), float(g.prebend_y.scalar(z)))
        return (chord, twist, pivot, offset, Airfoil(unit, f"z={z:.6g}"))

    return section


def _loft(g: PlanformGeometry, knots: Sequence[float], skin: Any, *,
          n_airfoil_points: int, tolerance: float, **kwargs: Any) -> Any:
    """The kernel loft of ``g`` to ``tolerance``, keeping ``knots``."""
    from implicit_geometry_kernel import BladeGeometry

    z0, z1 = float(knots[0]), float(knots[-1])
    # The kernel stops on its quarter-point distance. The consumer check also
    # samples the eighths, which sit a little further out, so ask for half.
    # The pinched trailing edge, the kernel's default until 0.9.15: the suite's solvers do
    # not take the medial trailing edge's bond yet.
    kwargs.setdefault("trailing_edge", "pinch")
    blade = BladeGeometry.from_section(
        _planform_section(g), (z0, z1), 0.5 * float(tolerance),
        kwargs.pop("layout", "0A-LC-0R"), skin,
        knots=tuple(float(z) for z in knots), n_airfoil_points=n_airfoil_points,
        twist_sense="nose_down", **kwargs,
    )
    _follow_station_pitch(blade)
    return blade


def _follow_station_pitch(blade: Any) -> None:
    """Metre-to-fraction conversion follows the loft's own pitch, not the root station."""
    z = np.asarray([s.z for s in blade.stations], dtype=np.float64)
    pivot = np.asarray([s.pitch_axis for s in blade.stations], dtype=np.float64)
    blade._pitch = lambda zz, _z=z, _p=pivot: float(np.interp(float(zz), _z, _p))


def _metres_to_fraction(blade: Any, metres: Callable[[float], float]) -> Callable[[float], float]:
    """Chord fraction of metres from the pitch axis, on the loft's chord and pivot."""
    from implicit_geometry_kernel.blade.concepts.web_anchoring import chord_fraction_from_pitch

    def frac(z: float, _m: Callable[[float], float] = metres) -> float:
        zz = float(z)
        chord = max(blade._span_scalar(None, [s.chord for s in blade.stations], zz), 1e-12)
        return chord_fraction_from_pitch(float(_m(zz)), chord, float(blade._pitch(zz)))

    return frac


def _law(spec: LawSpec) -> ZLaw:
    return spec.to_law()


def _thickness(library: LayupLibrary, name: str) -> Callable[[float], float]:
    layup = library.layup(name)
    return lambda z: float(layup.thickness(np.asarray([float(z)]))[0])


def _pitch_metres(g: PlanformGeometry, fraction: ZLaw) -> Callable[[float], float]:
    """Metres from the pitch axis toward the trailing edge of a chord-fraction law."""
    return lambda z: ((float(fraction.scalar(z)) - float(g.pitch_axis.scalar(z)))
                      * float(g.chord.scalar(z)))


def _cap_extra(p: ModelParams, library: LayupLibrary, layup: str) -> Callable[[float], float]:
    spec = {L.name: L for L in p.layups}.get(layup)
    if spec is None:
        raise ParameterError(f"unknown layup {layup!r}")
    if spec.base != p.structure.skin_layup:
        raise ParameterError(f"cap layup {layup!r} is not stacked on the skin layup "
                             f"{p.structure.skin_layup!r} (base={spec.base!r}); the kernel "
                             "stacks the cap's own plies on the skin")
    total, base = _thickness(library, layup), _thickness(library, p.structure.skin_layup)
    return lambda z: total(z) - base(z)


def _cap_metres(g: PlanformGeometry, center: LawSpec, width: LawSpec
                ) -> Callable[[float], tuple[float, float]]:
    centre, wide = _law(center), _law(width)

    def metres(z: float) -> tuple[float, float]:
        x = _pitch_metres(g, centre)(z)
        half = 0.5 * float(wide.scalar(z))
        return (x - half, x + half)

    return metres


def _same_window(a: Callable[[float], tuple[float, float]],
                 b: Callable[[float], tuple[float, float]], span: float) -> bool:
    zs = np.linspace(0.0, span, 21)
    return bool(np.allclose([a(z) for z in zs], [b(z) for z in zs], rtol=0.0, atol=1e-9))


def _region_graph(blade: Any, layout: Any,
                  webs: Sequence[tuple[str, Callable[[float], float], float | None, float | None]],
                  cap: tuple[Callable[[float], float], Callable[[float], float]] | None) -> Any:
    from implicit_geometry_kernel import Anchor, WebMember
    from implicit_geometry_kernel.blade import WallRegionGraph

    graph = WallRegionGraph.from_section_layout(layout)
    members, anchors = [], []
    for j, (name, metres, z0, z1) in enumerate(webs):
        frac = _metres_to_fraction(blade, metres)
        members.append(WebMember(j, frac, z0, z1, name=name))
        anchors.append(Anchor(f"web_{j}", frac, z0, z1))
    if cap is not None:
        anchors.append(Anchor("cap_lo", _metres_to_fraction(blade, cap[0])))
        anchors.append(Anchor("cap_hi", _metres_to_fraction(blade, cap[1])))
    keep = [a for a in graph.anchors
            if not a.name.startswith("web_") and a.name not in ("cap_lo", "cap_hi")]
    return replace(graph, webs=tuple(members), anchors=tuple(keep + anchors))


def kernel_blade_from_params(p: ModelParams, library: LayupLibrary | None = None, *,
                             n_stations: int = N_STATIONS,
                             n_airfoil_points: int = N_AIRFOIL_POINTS,
                             oml_tolerance: float = OML_TOLERANCE) -> Any:
    """The parametric blade ``p`` as a kernel ``BladeGeometry``."""
    from implicit_geometry_kernel import Stringer, TipClosure, TransverseMember
    from implicit_geometry_kernel.section.layout.cap_placement import CapPlacementRule
    from implicit_geometry_kernel.section.layout.section_layout import SectionLayout

    from ..factories import geometry_from_params, library_from_params

    kernel_version()
    s = p.structure
    lib = library if library is not None else library_from_params(p)
    g = geometry_from_params(p.blade)
    span = float(g.span)
    if s.wall_reference not in ("mid", "oml"):
        raise ParameterError(f"wall_reference must be 'mid' or 'oml', got {s.wall_reference!r}")

    spans = []
    for w in s.webs:
        z0, z1 = float(w.z_start), span if w.z_end is None else float(w.z_end)
        if not 0.0 <= z0 < z1 <= span:
            raise ParameterError(f"web {w.name}: need 0 <= z_start < z_end <= span")
        spans.append((w, None if z0 <= 0.0 else z0, None if z1 >= span else z1))
    by_side: dict[str, Any] = {}
    windows: dict[str, Callable[[float], tuple[float, float]]] = {}
    for cap in s.caps:
        if cap.side not in ("suction", "pressure"):
            raise ParameterError(f"cap {cap.name}: side must be 'suction' or 'pressure'")
        if cap.side in by_side:
            raise ParameterError("the kernel blade takes at most one cap per side")
        by_side[cap.side] = _cap_extra(p, lib, cap.layup)
        windows[cap.side] = _cap_metres(g, cap.center, cap.width)

    events = [z for _, z0, z1 in spans for z in (z0, z1) if z is not None]
    events += [r.z for r in s.ribs]
    knots = planform_stations(g, events, n_stations)
    skin = _thickness(lib, s.skin_layup)
    mid = 0.5 * span
    webs = sorted(
        ((w.name, _pitch_metres(g, _law(w.position)), z0, z1) for w, z0, z1 in spans),
        key=lambda row: row[1](mid),
    )
    ordered = [w for w, _, _ in spans]
    ordered.sort(key=lambda w: _pitch_metres(g, _law(w.position))(mid))

    def _fraction_at(metres: Callable[[float], float], z: float) -> float:
        _unit, chord, pivot = _station_frame(g, z)
        from implicit_geometry_kernel.blade.concepts.web_anchoring import (
            chord_fraction_from_pitch,
        )
        return chord_fraction_from_pitch(float(metres(z)), chord, pivot)

    fracs = tuple(_fraction_at(metres, mid) for _name, metres, _z0, _z1 in webs)
    if windows and (len(windows) == 1 or _same_window(*tuple(windows.values()), span)):
        shared = next(iter(windows.values()))

        def cap_x(z: float, _w: Callable[[float], tuple[float, float]] = shared
                  ) -> tuple[tuple[float, float], ...]:
            return (_w(z),)

        cap_windows: Any = None
        rule = CapPlacementRule.from_chord_windows(((
            _fraction_at(lambda z: shared(z)[0], mid),
            _fraction_at(lambda z: shared(z)[1], mid),
        ),))
    elif windows:
        cap_x = None

        def cap_windows(z: float, _w: dict[str, Callable[[float], tuple[float, float]]] = windows
                        ) -> dict[str, tuple[float, float]]:
            return {side: (
                _fraction_at(lambda zz, _s=side: _w[_s](zz)[0], z),
                _fraction_at(lambda zz, _s=side: _w[_s](zz)[1], z),
            ) for side in ("suction", "pressure")}

        at = cap_windows(mid)
        rule = CapPlacementRule.from_side_windows(at["suction"], at["pressure"])
    else:
        cap_x = None
        cap_windows = None
        rule = CapPlacementRule.none()

    family = ("A" if not webs else "C" if len(webs) == 1 else "D") if rule.kind == "none" else \
        ("B" if not webs else "D")
    layout = SectionLayout(web_chord_fracs=fracs, orientation="chord_normal",
                           cap_placement=rule, structural_family=family)

    def web_x(z: float) -> tuple[float, ...]:
        return tuple(metres(z) for _name, metres, _z0, _z1 in webs)

    def web_tilt(z: float) -> tuple[float, ...]:
        return tuple(float(w.tilt_deg) for w in ordered)

    if set(by_side) == {"suction", "pressure"}:
        def cap_t(z: float) -> tuple[float, float]:
            return (by_side["suction"](z), by_side["pressure"](z))
    elif by_side:
        cap_t = next(iter(by_side.values()))
    else:
        def cap_t(z: float) -> float:
            return 0.0

    def web_t(z: float) -> float | tuple[float, ...]:
        if not ordered:
            return 0.0
        return tuple(_thickness(lib, w.layup)(z) for w in ordered)

    stringers = []
    for st in s.stringers:
        height = _law(st.height)
        depth0 = float(height.scalar(0.0))
        if depth0 <= 0.0:
            depth0 = float(height.scalar(mid))
        thick = float(_thickness(lib, st.layup)(0.0))
        place = _pitch_metres(g, _law(st.position))
        stringers.append(Stringer(
            st.name, 0.5, thick, depth0, side=st.side,
            position_law=lambda z, _m=place: _fraction_at(_m, z),
            depth_law=lambda z, _h=height: float(_h.scalar(z)),
        ))
    ribs = [TransverseMember(r.name, float(r.z), float(_thickness(lib, r.layup)(r.z)))
            for r in s.ribs]
    cap_edges = None
    if windows:
        def _lo(z: float) -> float:
            return min(fn(z)[0] for fn in windows.values())

        def _hi(z: float) -> float:
            return max(fn(z)[1] for fn in windows.values())

        cap_edges = (_lo, _hi)

    blade = _loft(
        g, knots, skin, n_airfoil_points=n_airfoil_points, tolerance=oml_tolerance,
        layout=layout, spar_cap_thickness=cap_t, shear_web_thickness=web_t,
        web_x_from_pitch=web_x if webs else None, cap_x_from_pitch=cap_x,
        cap_windows=cap_windows, web_tilt_deg=web_tilt if webs else None,
        wall_reference=s.wall_reference, transverse=ribs, stringers=tuple(stringers),
        tip_closure=TipClosure(),
    )
    blade.region_graph = _region_graph(blade, layout, webs, cap_edges)
    return install_stacks(blade, ParametricStacks(lib, s))


def _arc_table(curve: Any, span: tuple[float, float]) -> dict[str, list[float]]:
    """A file's arc curve as a windIO ``{grid, values}`` table on its own span window."""
    lo, hi = float(span[0]), float(span[1])
    grid = np.asarray(curve.grid, dtype=np.float64)
    grid = np.unique(np.concatenate([grid[(grid > lo) & (grid < hi)], [lo, hi]]))
    return {"grid": grid.tolist(), "values": np.asarray(curve(grid), dtype=np.float64).tolist()}


def windio_structure(w: Any) -> dict[str, Any]:
    """The blade's resolved webs and non-web layers as the windIO structure block.

    Every arc is a ``{grid, values}`` table. Caps are not chosen here: the kernel
    decides with ``cap_id="between_webs"`` once the outer surface exists.
    """
    from ..reference.domain import web_material_spans

    spans = web_material_spans(w)
    webs = []
    for web in w.webs:
        if web.name not in spans:
            continue
        if web.attach != "oml":
            raise ParameterError(f"web {web.name}: attached on the {web.attach}; the "
                                 "kernel blade takes webs through their outer-surface "
                                 "points")
        span = spans[web.name]
        webs.append({"name": web.name, "start_nd_arc": _arc_table(web.start_arc, span),
                     "end_nd_arc": _arc_table(web.end_arc, span),
                     "start_nd_span": span[0], "end_nd_span": span[1]})
    layers = [{"name": L.name, "start_nd_arc": _arc_table(L.start_arc, L.span),
               "end_nd_arc": _arc_table(L.end_arc, L.span)}
              for L in w.layers if L.web is None]
    return {"webs": webs, "layers": layers}


def _kernel_caps(structure: dict[str, Any], geo: Any, z_of_s: Any) -> list[dict[str, Any]]:
    """Layers ``cap_id="between_webs"`` keeps, renamed so the region graph's name rule
    sees them. ``from_windio_structure`` has no ``cap_id`` argument."""
    from implicit_geometry_kernel.blade.windio_arc import cap_side_series_from_windio_structure

    kept = []
    for layer in structure["layers"]:
        trial = {"webs": structure["webs"], "layers": [layer]}
        if cap_side_series_from_windio_structure(trial, geo, z_of_s, cap_id="between_webs"):
            kept.append({**layer, "name": f"spar_cap:{layer['name']}"})
    return kept


def kernel_blade_from_windio(w: Any, *, n_stations: int = N_STATIONS,
                             n_airfoil_points: int = N_WINDIO_AIRFOIL_POINTS,
                             oml_tolerance: float = OML_TOLERANCE) -> Any:
    """A windIO blade (:class:`tidalshell.io.windio.WindIOBlade`, or the path of its
    file) as a kernel ``BladeGeometry``.

    The kernel's own reader builds it from the file (``blade_from_windio``): caps
    are the one-sided bands between the outer web feet (``cap_id="between_webs"``)
    and the skin gauge is every layer that covers the whole loop
    (``skin_id="whole_loop"``). tidalshell adds only the partition stacks. A blade
    that another format's adapter built has no windIO file; it still goes through
    tidalshell's own loft (``n_stations``, ``oml_tolerance``), which is deprecated.
    """
    from ..io.windio import read_windio

    kernel_version()
    if not hasattr(w, "layers"):
        w = read_windio(w)
    if getattr(w, "source", None) is None:
        warnings.warn(
            "kernel_blade_from_windio: a blade with no windIO file goes through "
            "tidalshell's own loft, which will be removed; convert the format to windIO "
            "in the blade database and read that file", DeprecationWarning, stacklevel=2)
        return _native_blade_from_windio(w, n_stations=n_stations,
                                         n_airfoil_points=n_airfoil_points,
                                         oml_tolerance=oml_tolerance)
    return _kernel_blade_from_windio_file(w, n_airfoil_points=n_airfoil_points)


def _kernel_blade_from_windio_file(w: Any, *, n_airfoil_points: int) -> Any:
    from implicit_geometry_kernel.blade import (
        blade_from_windio,
        detect_arc_convention,
        read_windio_outer_shape,
    )
    from implicit_geometry_kernel.blade.windio_arc import cap_layer_sides_from_windio_structure
    from implicit_geometry_kernel.blade.windio_blade import read_windio_document

    doc = read_windio_document(w.source)
    shape = read_windio_outer_shape(doc)
    structure = doc["components"]["blade"].get("structure") or {}
    blade = blade_from_windio(doc, cap_id=CAP_ID, skin_id="whole_loop", span_interp="linear",
                              n_airfoil_points=n_airfoil_points, trailing_edge="pinch")
    if blade._inputs["skin_thickness"](0.5 * float(blade.stations[-1].z)) <= 0.0:
        raise ParameterError("the file has no skin thickness")
    convention = detect_arc_convention(structure, blade, shape.z_of_s).convention
    cap_names = set(cap_layer_sides_from_windio_structure(
        structure, blade, shape.z_of_s, cap_id=CAP_ID, arc_convention=convention))
    # the file's layers as kernel layer extents, beside the partition stacks until the
    # two are compared on the reference blades (laminate tool chain, step 7)
    blade.blade_layers = windio_blade_layers(doc, blade, shape.z_of_s, convention)
    return install_stacks(blade, WindioStacks(w, cap_names))


def _native_blade_from_windio(w: Any, *, n_stations: int, n_airfoil_points: int,
                              oml_tolerance: float) -> Any:
    from implicit_geometry_kernel import BladeGeometry, TipClosure
    from implicit_geometry_kernel.blade import WallRegionGraph
    from implicit_geometry_kernel.blade.windio_arc import (
        cap_side_windows_fn_from_windio_structure,
        web_feet_fn_from_windio_structure,
        web_feet_series_from_windio_structure,
    )
    from implicit_geometry_kernel.section.layout.cap_placement import CapPlacementRule
    from implicit_geometry_kernel.section.layout.section_layout import SectionLayout

    from ..io.windio import blade_geometry

    g = blade_geometry(w)
    raw = windio_structure(w)
    events = [float(w.z(s)) for web in raw["webs"]
              for s in (web["start_nd_span"], web["end_nd_span"])]
    knots = planform_stations(g, events, n_stations)
    # the outer shape, before the stack: arc placement does not use the gauge
    loft = _loft(g, knots, lambda z: 1e-3, n_airfoil_points=n_airfoil_points,
                 tolerance=oml_tolerance)
    z_of_s = np.column_stack([w.ref_z.grid, w.ref_z.values])
    caps = _kernel_caps(raw, loft, z_of_s)
    structure = {"webs": raw["webs"], "layers": caps}
    cap_names = {layer["name"].split("spar_cap:", 1)[1] for layer in caps}
    skin, cap_t, web_t = reference_gauges(w, cap_names)
    if skin(float(w.z(0.5))) <= 0.0 and skin(float(w.length)) <= 0.0:
        raise ParameterError("the file has no skin thickness")

    shape = BladeGeometry(
        loft.stations, "0A-LC-0R", skin, n_airfoil_points=n_airfoil_points,
        pitch_axis=float(loft.stations[0].pitch_axis), twist_sense="nose_down",
        span_interp="linear", trailing_edge="pinch",
    )
    shape._section_samples = loft._section_samples
    shape._section_cache.clear()
    _follow_station_pitch(shape)

    series = web_feet_series_from_windio_structure(structure, shape, z_of_s) or []
    web_positions = web_feet_fn_from_windio_structure(structure, shape, z_of_s)
    cap_windows = cap_side_windows_fn_from_windio_structure(
        structure, shape, z_of_s, cap_id="between_webs")
    fracs = tuple(sorted(float(np.median(0.5 * feet.sum(axis=1))) for *_, feet, _w in series))
    mid = 0.5 * float(g.span)
    at_mid = None if cap_windows is None else cap_windows(mid)
    if cap_windows is not None and at_mid is None:
        raise ParameterError("the file's spar caps do not reach mid-span on both sides")
    rule = (CapPlacementRule.none() if at_mid is None
            else CapPlacementRule.from_side_windows(at_mid["suction"], at_mid["pressure"]))
    family = ("A" if not fracs else "C" if len(fracs) == 1 else "D") if at_mid is None else \
        ("B" if not fracs else "D")
    layout = SectionLayout(web_chord_fracs=fracs, orientation="chord_normal",
                           cap_placement=rule, structural_family=family)
    blade = BladeGeometry(
        loft.stations, layout, skin, spar_cap_thickness=cap_t,
        shear_web_thickness=web_t, web_positions=web_positions, cap_windows=cap_windows,
        n_airfoil_points=n_airfoil_points, pitch_axis=float(loft.stations[0].pitch_axis),
        span_interp="linear",
        twist_sense="nose_down",
        region_graph=WallRegionGraph.from_windio_structure(structure, z_of_s, geo=shape),
        tip_closure=TipClosure(),
        trailing_edge="pinch",  # as in _loft
    )
    blade._section_samples = loft._section_samples
    blade._section_cache.clear()
    _follow_station_pitch(blade)
    return install_stacks(blade, WindioStacks(w, cap_names))


__all__ = ["N_AIRFOIL_POINTS", "N_STATIONS", "OML_TOLERANCE", "PlanformGeometry",
           "kernel_blade_from_params", "kernel_blade_from_windio", "oml_areas_b", "oml_gap",
           "planform_stations", "polyline_gap", "windio_structure"]


def chord_points_b(blade: Any, z: Sequence[float] | FloatArray, fraction: float) -> FloatArray:
    """The kernel's point at ``fraction`` of the chord (0 LE, 1 TE) at each ``z`` in B, ``(n, 3)``.

    The section as placed (pitch axis, twist, offset); ``(X, Y, Z)``.
    """
    from implicit_geometry_kernel.blade import chord_point

    return np.asarray(chord_point(blade, np.asarray(z, dtype=float), fraction),
                      dtype=float).reshape(-1, 3)


def oml_areas_b(blade: Any, z: Sequence[float] | FloatArray) -> tuple[FloatArray, FloatArray]:
    """The kernel's area inside the outer mould line at each ``z`` and its centroid ``(X, Y)`` in B.

    Returns ``area`` ``(n,)`` in m**2 and ``centroid`` ``(n, 2)`` in m from the blade
    frame's origin. Walls and cavities are not subtracted (the displaced area of a
    sealed section).
    """
    from implicit_geometry_kernel.blade import oml_area

    zs = np.asarray(z, dtype=float).reshape(-1)
    cuts = [oml_area(blade, float(v)) for v in zs]
    area = np.array([c.area for c in cuts], dtype=float)
    centroid = np.array([c.centroid for c in cuts], dtype=float).reshape(-1, 2)
    return area, centroid


def placed_twist_rad(blade: Any, z: Sequence[float] | FloatArray) -> FloatArray:
    """The kernel's placed twist ``tau`` (radians, nose up positive) at each ``z``.

    ``twist_sense`` applied: a windIO or AeroDyn twist ``theta`` read as ``nose_down``
    gives ``tau = -theta``. The section is turned by ``-tau`` about the span (kernel R1.3).
    """
    from implicit_geometry_kernel.blade import reference_axis

    return np.asarray(reference_axis(blade).placed_twist(np.asarray(z, dtype=float)),
                      dtype=float).reshape(-1)
