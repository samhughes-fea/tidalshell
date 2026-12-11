"""Parameter schema (frozen dataclasses) with JSON round-tripping and cache hashing.

The defaults describe a synthetic 12 m tidal rotor blade (3 blades, 1 m hub radius,
TSR 5.5). ``ModelParams.topology_hash`` covers everything that changes the mesh;
``property_hash`` covers materials/layups, which can be swapped on a cached mesh.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core.errors import ParameterError
from .core.laws import ConstantLaw, TableLaw, ZLaw
from .model_options import RUNGS, STAGES, ModelOptions


# ----------------------------------------------------------------------------- laws
@dataclass(frozen=True)
class LawSpec:
    """A spanwise law: a constant (single value) or knots ``z`` with ``values``."""

    z: tuple[float, ...] = (0.0,)
    values: tuple[float, ...] = (0.0,)
    kind: str = "pchip"

    @staticmethod
    def const(v: float) -> LawSpec:
        return LawSpec((0.0,), (float(v),))

    @staticmethod
    def table(z: tuple[float, ...], v: tuple[float, ...], kind: str = "pchip") -> LawSpec:
        return LawSpec(tuple(map(float, z)), tuple(map(float, v)), kind)

    def to_law(self) -> ZLaw:
        if len(self.values) == 1:
            return ConstantLaw(self.values[0])
        return TableLaw(self.z, self.values, self.kind)


# ----------------------------------------------------------------------------- blade
@dataclass(frozen=True)
class BladeParams:
    span: float = 12.0
    hub_radius: float = 1.0
    chord: LawSpec = LawSpec.table((0.0, 0.5, 2.0, 4.0, 7.0, 10.0, 12.0),
                                   (1.0, 1.0, 1.6, 1.4, 1.05, 0.75, 0.5))
    twist_deg: LawSpec = LawSpec.table((0.0, 2.0, 4.0, 7.0, 10.0, 12.0),
                                       (20.0, 19.0, 11.0, 5.0, 2.0, 1.0))
    thickness_ratio: LawSpec = LawSpec.table((0.0, 0.5, 2.0, 4.0, 7.0, 12.0),
                                             (1.0, 1.0, 0.30, 0.24, 0.21, 0.18))
    pitch_axis: LawSpec = LawSpec.table((0.0, 0.5, 2.0, 12.0), (0.5, 0.5, 0.3, 0.3))
    te_thickness: LawSpec = LawSpec.const(0.0025)
    root_cylinder_end: float = 0.5
    transition_end: float = 2.0
    cst_upper: tuple[float, ...] = (0.19, 0.24, 0.22, 0.27, 0.24, 0.27)
    cst_lower: tuple[float, ...] = (-0.19, -0.26, -0.21, -0.10, 0.02, 0.10)
    n_airfoil_points: int = 121


# ----------------------------------------------------------------------------- structure
@dataclass(frozen=True)
class CapParams:
    name: str = "cap_ss"
    side: str = "suction"  # "suction" (+y) | "pressure" (-y)
    center: LawSpec = LawSpec.const(0.325)  # chord fraction
    width: LawSpec = LawSpec.table((0.0, 2.0, 12.0), (0.35, 0.40, 0.12))  # metres
    layup: str = "spar_cap"


@dataclass(frozen=True)
class WebParams:
    name: str = "web_fore"
    position: LawSpec = LawSpec.const(0.25)  # chord fraction
    layup: str = "web"
    #: "shared": the web runs to the wall's node surface (the skin laminate's mid-surface)
    #: and shares its node, its last strip overlapping the skin laminate; "tied": as shared
    #: with a duplicated node and an RBE3
    junction: str = "shared"
    tilt_deg: float = 0.0
    #: spanwise extent of the web (z_end None = to the tip); a web may start and/or end
    #: part-way (topology events: the mesh then has a station at each end)
    z_start: float = 0.0
    z_end: float | None = None


@dataclass(frozen=True)
class StringerParams:
    name: str = "stringer"
    side: str = "suction"
    position: LawSpec = LawSpec.const(0.6)
    height: LawSpec = LawSpec.const(0.03)
    layup: str = "web"


@dataclass(frozen=True)
class RibParams:
    name: str = "rib"
    z: float = 6.0
    layup: str = "rib"


@dataclass(frozen=True)
class BondParams:
    enabled: bool = True
    te_width: float = 0.03
    web_fillet: float = 0.01
    layup: str = "skin"


@dataclass(frozen=True)
class CoreParams:
    enabled: bool = False
    material: str = "foam"


@dataclass(frozen=True)
class StructureParams:
    skin_layup: str = "skin"
    caps: tuple[CapParams, ...] = (
        CapParams("cap_ss", "suction"),
        CapParams("cap_ps", "pressure"),
    )
    webs: tuple[WebParams, ...] = (
        WebParams("web_fore", LawSpec.const(0.25)),
        WebParams("web_aft", LawSpec.const(0.40)),
    )
    stringers: tuple[StringerParams, ...] = ()
    ribs: tuple[RibParams, ...] = (RibParams("rib_root", 0.8), RibParams("rib_mid", 6.0))
    bond: BondParams = BondParams()
    core: CoreParams = CoreParams()
    #: ply-drop ramp ratio (stagger / ply thickness) at partition edges such as spar caps;
    #: tightened (and reported) where the plies of a partition do not fit its width
    ramp_ratio: float = 20.0
    #: where the wall's shell nodes sit: "mid" (the laminate mid-surface: the OML offset
    #: inwards by half the local thickness, so each element's laminate spans exactly the
    #: wall between the OML and the inner surface; walls close where they meet, the excess
    #: is non-structural mass) or "oml" (on the outer mould line, laminates offset inwards,
    #: overlapping where a section is thinner than its two walls: the NuMAD/ANSYS and
    #: PreComp convention)
    wall_reference: str = "mid"
    #: the junction of webs read from a reference file (WebParams.junction for the
    #: parametric blade's own webs)
    web_junction: str = "shared"
    #: material where a wall laminate is deeper than the room it has (a thin trailing edge,
    #: the medial shell where the two sides meet): "full" (owner's decision 2026-10-28)
    #: keeps the whole laminate centred on its shell, overlapping where the two sides meet
    #: (as the section tools of the reference blades do); "fit" keeps what fits in its share
    #: of the section depth (inner plies running out). Properties only: the mesh is the same.
    fill: str = "full"

    def __post_init__(self) -> None:
        if self.fill not in ("fit", "full"):
            raise ValueError(f"fill must be 'fit' or 'full', got {self.fill!r}")

    def wall_reference_depth(self) -> float:
        """``wall_reference`` as the node surface's depth below the OML, in thicknesses."""
        if self.wall_reference not in ("mid", "oml"):
            raise ValueError(f"wall_reference must be 'mid' or 'oml', got "
                             f"{self.wall_reference!r}")
        return 0.5 if self.wall_reference == "mid" else 0.0


# ----------------------------------------------------------------------------- materials
@dataclass(frozen=True)
class MaterialSpec:
    name: str
    kind: str = "mat8"  # "mat8" | "mat1"
    e1: float = 0.0
    e2: float = 0.0
    nu12: float = 0.3
    g12: float = 0.0
    rho: float = 0.0
    g1z: float | None = None
    g2z: float | None = None
    xt: float = 0.0
    xc: float = 0.0
    yt: float = 0.0
    yc: float = 0.0
    s: float = 0.0


@dataclass(frozen=True)
class PlyGroupSpec:
    material: str
    thickness: float
    angle: float = 0.0
    n_start: int = 1
    z_start: float = 0.0
    z_end: float = 1e3
    n_end: int | None = None


@dataclass(frozen=True)
class LayupSpec:
    name: str
    groups: tuple[PlyGroupSpec, ...] = ()
    base: str | None = None
    base_inside: bool = False


def _default_materials() -> tuple[MaterialSpec, ...]:
    # Typical E-glass and core values of the kind published in Resor, "Definition of a
    # 5MW/61.5m wind turbine blade reference model", SAND2013-2569 (Sandia, 2013).
    # Placeholders for the synthetic example blade, not a design basis.
    return (
        MaterialSpec("ud_glass", "mat8", 41.8e9, 14.0e9, 0.28, 5.47e9, 1915.0,
                     xt=903e6, xc=660e6, yt=40e6, yc=141e6, s=63e6),
        MaterialSpec("biax_glass", "mat8", 13.9e9, 13.9e9, 0.53, 11.5e9, 1845.0,
                     xt=144e6, xc=213e6, yt=144e6, yc=213e6, s=50e6),
        MaterialSpec("triax_glass", "mat8", 21.8e9, 14.7e9, 0.48, 9.4e9, 1845.0,
                     xt=460e6, xc=350e6, yt=60e6, yc=140e6, s=60e6),
        MaterialSpec("foam", "mat8", 0.256e9, 0.256e9, 0.3, 0.022e9, 200.0),
        MaterialSpec("adhesive", "mat1", 3.5e9, 0.0, 0.38, 0.0, 1150.0),
    )


def _default_layups() -> tuple[LayupSpec, ...]:
    return (
        LayupSpec("skin", (
            PlyGroupSpec("triax_glass", 0.0012, 0.0, 3, 0.0, 1e3),
            PlyGroupSpec("triax_glass", 0.0012, 0.0, 10, 0.0, 2.5, 0),
        )),
        LayupSpec("spar_cap", (
            PlyGroupSpec("ud_glass", 0.001, 0.0, 30, 0.0, 12.001, 6),
        ), base="skin"),
        LayupSpec("web", (
            PlyGroupSpec("biax_glass", 0.001, 45.0, 2, 0.0, 1e3),
            PlyGroupSpec("foam", 0.015, 0.0, 1, 0.0, 1e3),
            PlyGroupSpec("biax_glass", 0.001, -45.0, 2, 0.0, 1e3),
        )),
        LayupSpec("rib", (PlyGroupSpec("biax_glass", 0.001, 45.0, 8, 0.0, 1e3),)),
    )


# ----------------------------------------------------------------------------- mesh / aero
@dataclass(frozen=True)
class MeshParams:
    chord_element_size: float = 0.025
    span_element_size: float = 0.06
    root_refinement_end: float = 1.0
    root_refinement_factor: float = 0.5
    field_resolution: float = 0.003
    coarse_factor: int = 8
    snap_tolerance: float = 0.002
    loop_bias: float = 1.0
    #: curvature grading of wall nodes: max turning angle per element [deg] (0 = uniform) and
    #: the most an element may be refined relative to uniform spacing along its branch
    curvature_angle_deg: float = 0.0
    max_grading: float = 2.0
    #: curvature drives the wall's element density (core.geometry.curvature_sizes): around
    #: each section an element edge departs from the wall curve by at most this [m], and
    #: (with curvature_angle_deg > 0) turns through at most that angle; the chord element
    #: size becomes the upper bound and max_grading no longer applies (0 = off: uniform or
    #: the capped grading above)
    chordal_tolerance: float = 0.0002
    #: smallest element the curvature may ask for [m], and the arc length [m] over which the
    #: curvature is averaged (at least four field-resolution steps are used)
    min_element_size: float = 0.002
    curvature_smoothing: float = 0.005
    #: with curvature sizing on, adjacent wall elements differ in length by at most this
    #: factor (0 = no limit)
    size_gradation: float = 1.5
    #: the element the chordal tolerance is for: 1 straight edges (CQUAD4, MYSTRAN), 2
    #: quadratic edges with mid-side nodes on the geometry (S8R, Abaqus/CalculiX)
    element_order: int = 1
    #: the station wall curves are refined against the exact surface to this [m] (0: a
    #: quarter of chordal_tolerance when that is on, else off)
    curve_tolerance: float = 0.0
    #: with chordal_tolerance on, stations are inserted mid-way between two of a zone
    #: wherever the row there (interpolated, projected onto the surface) would sag more than
    #: the tolerance, at most this many passes (0 = off); never closer than min_station_gap
    loft_passes: int = 6
    min_station_gap: float = 0.005
    # spanwise zoning (aspect-ratio control with per-zone fixed topology)
    zone_length_ratio: float = 2.0  # max branch-length variation inside one zone
    max_aspect: float = 4.0  # target aspect ratio bound for structured strip elements
    transition_factor: float = 3.0  # transition band height / zone station spacing
    pilot_spacing: float = 0.25  # pilot-station spacing used to plan the zones
    zone_boundaries: tuple[float, ...] = ()  # extra forced zone boundaries (z)
    #: local refinement: (z_start, z_end, factor) bands in which the chord and span element
    #: sizes are multiplied by ``factor`` (< 1 refines); band ends become zone boundaries,
    #: and the transition band into the refined zone lies just inside z_start (allow margin)
    refine_bands: tuple[tuple[float, float, float], ...] = ()
    #: where a skin or web element of the kernel mesh takes its laminate along its bay:
    #: "root" (the bay's root station, the production default) or "mid" (its mid-span).
    #: A study option: with "root" the stepped laminate lags each ply drop by up to one
    #: bay, which lowers the frequencies' observed order of convergence
    laminate_station: str = "root"


@dataclass(frozen=True)
class AeroParams:
    rho: float = 1025.0
    mu: float = 1.08e-3
    velocity: float = 2.5
    tsr: float = 5.5
    pitch_deg: float = 0.0
    n_blades: int = 3
    ncrit: float = 3.0
    n_stations: int = 14
    alpha_min: float = -8.0
    alpha_max: float = 20.0
    alpha_step: float = 0.5
    hub_depth: float = 25.0
    p_atm: float = 101325.0
    p_vapour: float = 1700.0
    gravity: float = 9.81
    xfoil_max_tc: float = 0.40


@dataclass(frozen=True)
class ModelParams:
    name: str = "tidal_12m"
    blade: BladeParams = BladeParams()
    structure: StructureParams = StructureParams()
    materials: tuple[MaterialSpec, ...] = field(default_factory=_default_materials)
    layups: tuple[LayupSpec, ...] = field(default_factory=_default_layups)
    mesh: MeshParams = MeshParams()
    aero: AeroParams = AeroParams()
    #: Beam theory, section source, shell kinematics, loss model, rotation terms.
    #: Defaults are today's production rungs; a higher rung is a labelled variant.
    options: ModelOptions = field(default_factory=ModelOptions)

    # ------------------------------------------------------------------ hashing
    def topology_hash(self) -> str:
        """Hash of everything that changes geometry/topology (layup names excluded)."""
        s = to_dict(self.structure)
        _strip_keys(s, {"layup", "skin_layup"})  # fill places ply stops (fit only)
        return _digest({"blade": to_dict(self.blade), "structure": s,
                        "mesh": to_dict(self.mesh)})

    def property_hash(self) -> str:
        """Hash of material/layup data and layup assignments."""
        return _digest({"materials": to_dict(self.materials), "layups": to_dict(self.layups),
                        "structure": to_dict(self.structure)})

    # ------------------------------------------------------------------ io
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(to_dict(self), indent=2), encoding="utf-8")

    @staticmethod
    def from_json(path: str | Path) -> ModelParams:
        return from_dict(ModelParams, json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- (de)serialise
def to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses/tuples to JSON-compatible structures."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, tuple | list):
        return [to_dict(v) for v in obj]
    return obj


T = typing.TypeVar("T")


def from_dict(cls: type[T], data: Any) -> T:
    """Build dataclass ``cls`` from a (possibly partial) dict; missing keys use defaults."""
    return typing.cast(T, _convert(cls, data, cls.__name__))


def _convert(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _convert(non_none[0], value, where)
    if tp is LawSpec:
        if isinstance(value, int | float):
            return LawSpec.const(float(value))
        if isinstance(value, Mapping):
            return LawSpec(tuple(map(float, value.get("z", (0.0,)))),
                           tuple(map(float, value.get("values", value.get("v", (0.0,))))),
                           str(value.get("kind", "pchip")))
        raise ParameterError(f"{where}: cannot interpret law {value!r}")
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, Mapping):
            raise ParameterError(f"{where}: expected an object, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        names = {f.name for f in dataclasses.fields(tp)}
        unknown = set(value) - names
        if unknown:
            raise ParameterError(f"{where}: unknown keys {sorted(unknown)}")
        kwargs = {k: _convert(hints[k], v, f"{where}.{k}") for k, v in value.items()}
        return tp(**kwargs)
    if origin is tuple:
        item = args[0] if args else Any
        return tuple(_convert(item, v, f"{where}[{i}]") for i, v in enumerate(value))
    if tp is float:
        return float(value)
    if tp is int:
        return int(value)
    if tp is bool:
        return bool(value)
    return value


def _strip_keys(obj: Any, keys: set[str]) -> None:
    if isinstance(obj, dict):
        for k in list(obj):
            if k in keys:
                del obj[k]
            else:
                _strip_keys(obj[k], keys)
    elif isinstance(obj, list):
        for v in obj:
            _strip_keys(v, keys)


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def json_schema(cls: type = ModelParams) -> dict[str, Any]:
    """A JSON-Schema (draft 2020-12) description of the parameter tree."""
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": cls.__name__,
            **_schema(cls)}


def _schema(tp: Any) -> dict[str, Any]:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [_schema(a) for a in args]}
    if tp is type(None):
        return {"type": "null"}
    if tp is LawSpec:
        return {"anyOf": [{"type": "number"}, {
            "type": "object",
            "properties": {"z": {"type": "array", "items": {"type": "number"}},
                           "values": {"type": "array", "items": {"type": "number"}},
                           "kind": {"enum": ["pchip", "linear"]}}}]}
    if tp is ModelOptions:
        return {"type": "object", "additionalProperties": False,
                "properties": {name: {"enum": list(RUNGS[name])} for name in STAGES}}
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        hints = typing.get_type_hints(tp)
        return {"type": "object", "additionalProperties": False,
                "properties": {f.name: _schema(hints[f.name]) for f in dataclasses.fields(tp)}}
    if origin is tuple:
        return {"type": "array", "items": _schema(args[0]) if args else {}}
    return {float: {"type": "number"}, int: {"type": "integer"}, bool: {"type": "boolean"},
            str: {"type": "string"}}.get(tp, {})
