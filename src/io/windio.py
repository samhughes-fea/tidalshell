"""windIO (v2) reader: published reference wind-turbine blades.

Reads a windIO turbine file (YAML, safe-loaded) into plain dataclasses and builds the
blade geometry from it:

* **planform** on the blade's span grid — chord, twist [deg], pitch-axis offset from the
  leading edge [m] (``section_offset_y``), relative thickness, reference axis (pre-bend);
* **airfoils** — coordinates normalised to this package's section convention (closed loop
  trailing edge -> suction side -> leading edge -> pressure side, suction side at +y),
  whatever the file's point order: published files differ (some list the pressure side
  first, others the suction side), so the suction side is
  identified from the geometry (positive camber), not from the order; polars (cl, cd, cm
  against alpha in degrees, per Reynolds number);
* **structure** — anchors (non-dimensional arc curves, 0 at the trailing edge, 0.5 at the
  leading edge, along the suction side first), layers (material, thickness and fibre angle
  along the span, between two anchors, outer to inner in file order), webs (shell
  attachment arcs);
* **materials** — orthotropic or isotropic properties with strengths;
* **assembly / hub / control** — turbine class, hub height, rotor diameter, rotor speeds,
  pitch schedule.

Non-dimensional span grids (0 at the root, 1 at the tip) map to z [m] along the reference
axis. The blade geometry is a :class:`~tidalshell.blade.airfoil.BladeGeometry` whose airfoil
family interpolates the file's airfoils in relative thickness (as WISDEM does), cylinders
included, so no separate root-cylinder blend is applied.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..blade.airfoil import AirfoilFamily, BladeGeometry, StationShapes
from ..core.errors import ParameterError
from ..core.laws import ConstantLaw, TableLaw
from ..core.types import FloatArray


@dataclass(frozen=True)
class Curve:
    """A quantity on a non-dimensional span grid (0 root, 1 tip)."""

    grid: FloatArray
    values: FloatArray

    def __call__(self, s: FloatArray | float) -> FloatArray:
        return np.asarray(np.interp(s, self.grid, self.values))

    @classmethod
    def of(cls, d: Mapping[str, Any]) -> Curve:
        g = np.asarray(d["grid"], dtype=np.float64)
        v = np.asarray(d["values"], dtype=np.float64)
        if g.size != v.size:
            raise ParameterError("grid and values differ in length")
        return cls(g, v)


@dataclass(frozen=True)
class Polar:
    re: float
    alpha_deg: FloatArray
    cl: FloatArray
    cd: FloatArray
    cm: FloatArray


@dataclass(frozen=True)
class Airfoil:
    name: str
    rthick: float
    xy: FloatArray  # closed loop TE -> suction (+y) -> LE -> pressure, unit chord
    polars: tuple[Polar, ...]


@dataclass(frozen=True)
class Layer:
    name: str
    material: str
    thickness: Curve
    fiber_deg: Curve
    start_arc: Curve
    end_arc: Curve
    start_anchor: str
    end_anchor: str
    span: tuple[float, float]  # non-dimensional
    web: str | None = None


@dataclass(frozen=True)
class Web:
    name: str
    start_arc: Curve  # attachment on the suction side
    end_arc: Curve  # attachment on the pressure side
    span: tuple[float, float]
    #: where the attachment arcs are measured: "oml" (windIO: the web's line passes through
    #: the outer-mould-line points) or "mid_surface" (its centreline meets the wall's
    #: reference surface at those arcs, as in chord-fraction descriptions where a web and a
    #: sector edge at the same x/c are one line)
    attach: str = "oml"


@dataclass(frozen=True)
class Material:
    name: str
    orth: bool
    e: tuple[float, ...]
    g: tuple[float, ...]
    nu: tuple[float, ...]
    rho: float
    xt: tuple[float, ...]
    xc: tuple[float, ...]
    s: tuple[float, ...] | None
    ply_t: float | None
    #: mass and thickness only, no stiffness (not a windIO key: set by adapters whose
    #: design basis treats a layer as non-load-bearing, e.g. gelcoat)
    non_structural: bool = False


@dataclass(frozen=True)
class WindIOBlade:
    name: str
    length: float  # along the reference axis [m]
    hub_radius: float
    cone_deg: float
    ref_z: Curve  # z [m] against the non-dimensional grid
    ref_x: Curve  # pre-bend (flapwise, downwind positive) [m]
    ref_y: Curve  # sweep [m]
    chord: Curve
    twist_deg: Curve
    pitch_offset: Curve  # reference axis from the leading edge [m]
    rthick: Curve
    airfoils: tuple[Airfoil, ...]
    anchors: Mapping[str, Mapping[str, Curve]]
    layers: tuple[Layer, ...]
    webs: tuple[Web, ...]
    materials: Mapping[str, Material]
    assembly: Mapping[str, Any] = field(default_factory=dict)
    control: Mapping[str, Any] = field(default_factory=dict)
    #: sections given per station (adapters for formats such as NuMAD; windIO interpolates
    #: its airfoils in relative thickness instead)
    station_shapes: StationShapes | None = None
    #: the windIO file this blade was read from (``None`` for a blade another format's
    #: adapter built); the kernel's own windIO reader builds the geometry from it
    source: str | None = None

    def z(self, s: FloatArray | float) -> FloatArray:
        return self.ref_z(s)

    def s(self, z: FloatArray | float) -> FloatArray:
        return np.asarray(np.interp(z, self.ref_z.values, self.ref_z.grid))


# ----------------------------------------------------------------------------- airfoils
def normalise_airfoil(x: FloatArray, y: FloatArray, n: int = 201) -> tuple[FloatArray, FloatArray,
                                                                            FloatArray]:
    """(psi, y_suction, y_pressure) on a cosine grid of the unit chord.

    The surface whose camber contribution is positive (the larger mean y) is the suction
    side; the file's point order is not trusted.

    The file's points are joined by one cubic spline in arc length around the whole section
    (TE -> LE -> TE), so the leading edge is smooth and is the spline's own most forward point,
    not the nearest tabulated one; held-out points of the reference airfoils lie within a
    median 1.1e-4 chord of it from half the data (linear y(x): 3.6e-4, and singular at the
    leading edge where dy/dx is infinite)."""
    from scipy.interpolate import CubicSpline

    p = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    span_x = float(np.ptp(p[:, 0]))
    # a blunt base listed as points (some flatbacks start at the base midpoint, others
    # step from one corner to the other): each surface ends at its own corner,
    # the base being the gap between them; else the base joins a surface, which then ends
    # at the base midpoint and the spline rounds the corner off
    on_base = p[:, 0] >= p[:, 0].max() - 1e-6 * span_x
    first, last = 0, len(p) - 1
    while first < last and on_base[first] and on_base[first + 1]:
        first += 1
    while last > first and on_base[last] and on_base[last - 1]:
        last -= 1
    p = p[first:last + 1]
    # a loop listed without its closing point (one end short of the trailing edge, as a
    # circle tabulated from its trailing edge round to just before it) is closed with its
    # first point; else that surface would stop short of the trailing edge
    if p[-1, 0] < p[0, 0] - 1e-6 * span_x:
        p = np.vstack([p, p[:1]])
    elif p[0, 0] < p[-1, 0] - 1e-6 * span_x:
        p = np.vstack([p[-1:], p])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    p, s = p[keep], s[keep]
    closed = bool(np.allclose(p[0], p[-1], atol=1e-9 * max(span_x, 1e-12)))
    # closed and smooth through the closing point (a circle): periodic; closed with a corner
    # there (a sharp trailing edge) or open (a blunt one): ends kept as they are
    smooth = False
    if closed and len(p) > 3:
        d_in, d_out = p[-1] - p[-2], p[1] - p[0]
        cos = float(np.dot(d_in, d_out) / (np.linalg.norm(d_in) * np.linalg.norm(d_out)))
        smooth = cos > np.cos(np.radians(30.0))
    if smooth:
        p[-1] = p[0]
    dense = CubicSpline(s, p, bc_type="periodic" if smooth else "not-a-knot")(
        np.linspace(0.0, float(s[-1]), max(20000, 40 * n)))
    x, y = dense[:, 0], dense[:, 1]
    i = int(np.argmin(x))
    x0, x1 = float(x[i]), float(max(x[0], x[-1]))
    xs = (x - x0) / (x1 - x0)
    a_x, a_y = xs[: i + 1][::-1], y[: i + 1][::-1]  # first half, LE -> TE
    b_x, b_y = xs[i:], y[i:]  # second half, LE -> TE
    psi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    ya = np.interp(psi, *_increasing(a_x, a_y))
    yb = np.interp(psi, *_increasing(b_x, b_y))
    return (psi, ya, yb) if ya.mean() > yb.mean() else (psi, yb, ya)


def _increasing(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    keep = np.concatenate([[True], np.diff(xs) > 1e-12])
    return xs[keep], ys[keep]


@dataclass(frozen=True)
class TabulatedAirfoilFamily(AirfoilFamily):
    """Airfoils interpolated linearly between the file's sections in their labelled relative
    thickness (the quantity the blade's ``rthick`` distribution refers to), then scaled about
    the camber line to that thickness times the sections' geometric/labelled ratio: at a
    file airfoil's own label its shape is exactly the file's (a label may differ from the
    shape's measured thickness, e.g. SNL-FFA-W3-420FB: 0.420 vs 0.415), between labels the
    blend, beyond them proportionally scaled (cylinders take part like any section)."""

    #: (label t/c, geometric t/c, suction y, pressure y) per section, by label
    tables: tuple[tuple[float, float, tuple[float, ...], tuple[float, ...]], ...] = ()

    @classmethod
    def from_airfoils(cls, airfoils: Sequence[Airfoil], n_points: int = 121
                      ) -> TabulatedAirfoilFamily:
        merged: dict[float, tuple[float, tuple[float, ...], tuple[float, ...]]] = {}
        for af in sorted(airfoils, key=lambda a: a.rthick):
            _, ys, yp = normalise_airfoil(af.xy[:, 0], af.xy[:, 1], n_points)
            # identical labels: keep one section
            merged.setdefault(round(float(af.rthick), 6),
                              (float(np.max(ys - yp)), tuple(ys), tuple(yp)))
        tables = tuple((t, g, upper, lower) for t, (g, upper, lower) in sorted(merged.items()))
        return cls(n_points=n_points, tables=tables)

    def _blend(self, tc: float) -> tuple[FloatArray, FloatArray, float]:
        """Suction and pressure ordinates blended by label at ``tc``, and the geometric
        thickness that label stands for."""
        ts = np.array([t for t, _, _, _ in self.tables])
        if tc <= ts[0]:
            k, w = 0, 0.0
        elif tc >= ts[-1]:
            k, w = len(ts) - 2, 1.0
        else:
            k = int(np.searchsorted(ts, tc) - 1)
            w = (tc - ts[k]) / (ts[k + 1] - ts[k])
        a, b = self.tables[k], self.tables[min(k + 1, len(self.tables) - 1)]
        ys = (1 - w) * np.asarray(a[2]) + w * np.asarray(b[2])
        yp = (1 - w) * np.asarray(a[3]) + w * np.asarray(b[3])
        ratio = (1 - w) * a[1] / a[0] + w * b[1] / b[0]
        return ys, yp, tc * ratio

    def unit_coordinates(self, thickness_ratio: float, te_thickness: float = 0.0) -> FloatArray:
        psi = self.psi()
        ys0, yp0, target = self._blend(float(thickness_ratio))
        yc = 0.5 * (ys0 + yp0)
        t0 = float(np.max(ys0 - yp0))
        f = target / t0 if t0 > 0 else 1.0
        ys = yc + f * (ys0 - yc)
        yp = yc - f * (yc - yp0)
        upper = np.column_stack([psi[::-1], ys[::-1]])
        lower = np.column_stack([psi[1:], yp[1:]])
        return np.vstack([upper, lower])


# ----------------------------------------------------------------------------- reader
def _curve_or_anchor(d: Mapping[str, Any], anchors: Mapping[str, Mapping[str, Curve]]
                     ) -> tuple[Curve, str]:
    if "anchor" in d:
        name, handle = d["anchor"]["name"], d["anchor"]["handle"]
        return anchors[name][handle], f"{name}.{handle}"
    return Curve.of(d), ""


#: inversions smaller than this fraction of the section loop are collapsed to zero width
#: (neighbouring-region fillers whose anchors cross when a reinforcement ends), not treated
#: as a partial wrap through the trailing-edge seam. Published windIO files have
#: LE filler tables that cross by ≤ 1.5 % arc near the tip.
_COLLAPSE_ARC = 0.05


def _through_seam(name: str, s0: Curve, s1: Curve,
                  extent: tuple[float, float]) -> tuple[Curve, Curve, bool]:
    """Whether a layer runs from its start through the trailing edge to its end.

    Returns ``(s0, s1, wrap)``. Stations where the band has zero width say neither. A wrap
    on only part of the span is an error in the file, except when the inversion is small
    (≤ ``_COLLAPSE_ARC`` of the loop): that is a collapsed filler between crossed region
    anchors (tip LE fillers in published files), collapsed here to zero width rather than refused.
    """
    s = np.linspace(extent[0], extent[1], 201)
    u0, u1 = np.asarray(s0(s), float), np.asarray(s1(s), float)
    inv = u0 > u1 + 1e-12
    if inv.any() and not inv.all():
        delta = (u0 - u1)[inv]
        if float(np.max(delta)) > _COLLAPSE_ARC:
            raise ParameterError(f"layer {name!r} starts after its end at only some stations")
        mid = 0.5 * (u0 + u1)
        u0, u1 = u0.copy(), u1.copy()
        u0[inv] = mid[inv]
        u1[inv] = mid[inv]
        s0, s1 = Curve(s, u0), Curve(s, u1)
    after = (u0 > u1)[~np.isclose(u0, u1, rtol=0.0, atol=1e-12)]
    return s0, s1, bool(after.size and after.all())


def _tuple3(v: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in v) if isinstance(v, list) else (float(v),)


def load_turbine(path: str | Path) -> dict[str, Any]:
    """A windIO turbine file as a dictionary in the version 2 layout (version 1 files are
    mapped by :mod:`tidalshell.io.windio_v1`)."""
    import yaml

    from . import windio_v1

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return windio_v1.to_v2(d) if windio_v1.is_v1(d) else dict(d)


def read_windio(path: str | Path, anchors_mode: str = "explicit") -> WindIOBlade:
    d = load_turbine(path)
    comp = d["components"]
    b = comp["blade"]
    ref = b["reference_axis"]
    ref_z = Curve.of(ref["z"])
    os_ = b["outer_shape"]
    airfoils = []
    for a in d["airfoils"]:
        xy = np.column_stack([a["coordinates"]["x"], a["coordinates"]["y"]]).astype(float)
        polars = []
        for p in a.get("polars", []):
            for rs in p.get("re_sets", []):
                polars.append(Polar(float(rs["re"]), np.asarray(rs["cl"]["grid"], float),
                                    np.asarray(rs["cl"]["values"], float),
                                    np.interp(rs["cl"]["grid"], rs["cd"]["grid"],
                                              rs["cd"]["values"]),
                                    np.interp(rs["cl"]["grid"], rs["cm"]["grid"],
                                              rs["cm"]["values"])))
        airfoils.append(Airfoil(a["name"], float(a["rthick"]), xy, tuple(polars)))
    st = b["structure"]
    hub = comp.get("hub", {})
    planform = WindIOBlade(
        name=str(d.get("name", Path(path).stem)), length=float(ref_z.values[-1]),
        hub_radius=0.5 * float(hub.get("diameter", 0.0)),
        cone_deg=float(hub.get("cone_angle", 0.0)), ref_z=ref_z,
        ref_x=Curve.of(ref["x"]), ref_y=Curve.of(ref["y"]),
        chord=Curve.of(os_["chord"]), twist_deg=Curve.of(os_["twist"]),
        pitch_offset=Curve.of(os_["section_offset_y"]), rthick=Curve.of(os_["rthick"]),
        airfoils=tuple(airfoils), anchors={}, layers=(), webs=(), materials={},
        assembly=d.get("assembly", {}), control=d.get("control", {}))
    raw = list(st["anchors"]) + [a for w in st.get("webs", []) for a in w.get("anchors", [])]
    anchors = resolve_anchors(planform, raw, anchors_mode)
    webs = []
    for w in st.get("webs", []):
        s0, _ = _curve_or_anchor(w["start_nd_arc"], anchors)
        s1, _ = _curve_or_anchor(w["end_nd_arc"], anchors)
        webs.append(Web(w["name"], s0, s1, (float(w.get("start_nd_grid", 0.0)),
                                            float(w.get("end_nd_grid", 1.0)))))
    layers = []
    for L in st["layers"]:
        s0, a0 = _curve_or_anchor(L["start_nd_arc"], anchors)
        s1, a1 = _curve_or_anchor(L["end_nd_arc"], anchors)
        args = (L["material"], Curve.of(L["thickness"]), Curve.of(L["fiber_orientation"]))
        extent = (float(L.get("start_nd_grid", 0.0)), float(L.get("end_nd_grid", 1.0)))
        if L.get("web") is None:
            s0, s1, wrap = _through_seam(L["name"], s0, s1, extent)
            if wrap:
                # one band through the trailing edge (the section's seam: arc 1 = arc 0) is
                # its two pieces either side of it
                zero, one = Curve.of({"grid": [0.0, 1.0], "values": [0.0, 0.0]}), \
                    Curve.of({"grid": [0.0, 1.0], "values": [1.0, 1.0]})
                layers.append(Layer(f"{L['name']}~ps", *args, s0, one, a0, "TE.end_nd_arc",
                                    extent, None))
                layers.append(Layer(f"{L['name']}~ss", *args, zero, s1, "TE.start_nd_arc", a1,
                                    extent, None))
                continue
        layers.append(Layer(L["name"], *args, s0, s1, a0, a1, extent, L.get("web")))
    materials = {}
    for m in d["materials"]:
        s = m.get("S")
        # A layer with mass and thickness and no modulus is non-structural. No modulus
        # is invented for it. Sector layup marks the same layers ``non_structural``.
        structural = "E" in m
        materials[m["name"]] = Material(
            m["name"], bool(m.get("orth", 0)),
            _tuple3(m["E"]) if structural else (0.0,), _tuple3(m.get("G", 0.0)),
            _tuple3(m.get("nu", 0.3)), float(m["rho"]), _tuple3(m.get("Xt", 0.0)),
            _tuple3(m.get("Xc", 0.0)), _tuple3(s) if s is not None else None,
            float(m["ply_t"]) if "ply_t" in m else None, not structural)
    from dataclasses import replace as _replace

    return _replace(planform, anchors=anchors, layers=tuple(layers), webs=tuple(webs),
                    materials=materials, source=str(Path(path).resolve()))


#: the parametric anchor fields (windIO v2); see tidalshell.io.windio_anchors
_PARAMETRIC = ("plane_intersection", "width", "midpoint_nd_arc", "offset_arc", "offset_nd_arc")


def resolve_anchors(planform: WindIOBlade, raw: Sequence[Mapping[str, Any]],
                    mode: str = "explicit") -> dict[str, dict[str, Curve]]:
    """Anchor arcs: explicit tables as given; parametric definitions resolved on the blade's
    sections (WISDEM's construction). ``mode`` "explicit": tabulated arcs take precedence and
    a parametric definition gives only the arcs the file does not tabulate; "recompute":
    every anchor with a parametric definition is resolved from it, even where the file also
    lists arcs (to check a file's arcs against its definitions)."""
    from . import windio_anchors as wa

    if mode not in ("explicit", "recompute"):
        raise ParameterError(f"anchors mode must be 'explicit' or 'recompute', got {mode!r}")
    anchors: dict[str, dict[str, Curve]] = {}
    defs: dict[str, Mapping[str, Any]] = {}
    for a in raw:
        explicit = {k: Curve.of(a[k]) for k in ("start_nd_arc", "end_nd_arc")
                    if isinstance(a.get(k), dict) and "grid" in a[k]}
        parametric = any(k in a for k in _PARAMETRIC)
        if parametric and mode == "recompute":
            defs[a["name"]] = a
        elif parametric and not wa.provides(a) <= set(explicit):
            defs[a["name"]] = a
            anchors[a["name"]] = explicit  # kept over the resolved arcs
        else:
            anchors[a["name"]] = explicit
    if not defs:
        return anchors
    grids = [np.asarray(v["grid"], float) for a in defs.values() for k in _PARAMETRIC
             if isinstance(a.get(k), dict)
             for v in ([a[k]] if "grid" in a[k] else [a[k].get(f) for f in ("offset",)
                                                      if isinstance(a[k].get(f), dict)])
             if v is not None and "grid" in v]
    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 101), *grids]))
    geometry = blade_geometry(planform)
    known = {n: {k: c(grid) for k, c in hs.items()} for n, hs in anchors.items()}
    if "LE" not in known or "start_nd_arc" not in known["LE"]:
        known["LE"] = {"start_nd_arc": np.array([_le_arc(geometry.local_section(
            float(planform.z(s)))) for s in grid])}
        anchors["LE"] = {"start_nd_arc": Curve(grid, known["LE"]["start_nd_arc"])}
    resolved = wa.resolve(defs, known, grid,
                          lambda s: geometry.local_section(float(planform.z(s))))
    for name in defs:
        anchors[name] = {**{k: Curve(grid, v) for k, v in resolved[name].items()},
                         **anchors.get(name, {})}
    return anchors


def _le_arc(section: FloatArray) -> float:
    """Arc fraction of the leading edge (the most forward point, as WISDEM's idx_le)."""
    xy = np.asarray(section, dtype=np.float64)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    return float(arc[int(np.argmin(xy[:, 0]))] / arc[-1])


# ----------------------------------------------------------------------------- geometry
def blade_geometry(w: WindIOBlade, n_points: int | None = None) -> BladeGeometry:
    """The windIO planform as a :class:`BladeGeometry` (z from the root along the axis).
    ``n_points``: section points per surface (default 241: the polygon then follows the
    reference airfoils within ~1e-4 chord, 0.4-0.75 mm at a 5-6 m maximum chord;
    121 left 0.8-2 mm); blades given by explicit station shapes keep theirs."""

    def law(c: Curve, scale: float = 1.0) -> TableLaw:
        return TableLaw(tuple(w.z(c.grid).tolist()), tuple((c.values * scale).tolist()),
                        "pchip")

    chord = law(w.chord)
    pa_grid = np.unique(np.concatenate([w.chord.grid, w.pitch_offset.grid]))
    pitch = TableLaw(tuple(w.z(pa_grid).tolist()),
                     tuple((w.pitch_offset(pa_grid) / w.chord(pa_grid)).tolist()), "pchip")
    if n_points is None:
        shapes = w.station_shapes
        n_points = (len(shapes.shapes[0]) + 1) // 2 if shapes is not None else 241
    family = TabulatedAirfoilFamily.from_airfoils(w.airfoils, n_points)
    if w.station_shapes is not None and len(w.station_shapes.shapes[0]) != 2 * n_points - 1:
        raise ParameterError(f"station shapes need {2 * n_points - 1} points per section")
    return BladeGeometry(
        span=w.length, hub_radius=w.hub_radius, chord=chord, twist_deg=law(w.twist_deg),
        thickness_ratio=law(w.rthick), pitch_axis=pitch, te_thickness=ConstantLaw(0.0),
        family=family, root_cylinder_end=-1.0, transition_end=0.0,
        prebend_x=law(w.ref_y), prebend_y=law(w.ref_x), station_shapes=w.station_shapes)
