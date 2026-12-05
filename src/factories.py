"""Translate parameter records into domain objects (used by the composition root)."""

from __future__ import annotations

from .blade.airfoil import AirfoilFamily, BladeGeometry, CSTAirfoil
from .composite.materials import (
    IsotropicMaterial,
    LayupDefinition,
    LayupLibrary,
    Material,
    OrthotropicMaterial,
    PlyGroup,
    build_layup,
)
from .core.errors import ParameterError
from .params import BladeParams, LayupSpec, MaterialSpec, ModelParams


def geometry_from_params(p: BladeParams) -> BladeGeometry:
    family = AirfoilFamily(CSTAirfoil(tuple(p.cst_upper), tuple(p.cst_lower)),
                           p.n_airfoil_points)
    return BladeGeometry(
        span=p.span, hub_radius=p.hub_radius, chord=p.chord.to_law(),
        twist_deg=p.twist_deg.to_law(), thickness_ratio=p.thickness_ratio.to_law(),
        pitch_axis=p.pitch_axis.to_law(), te_thickness=p.te_thickness.to_law(),
        family=family, root_cylinder_end=p.root_cylinder_end, transition_end=p.transition_end,
    )


def material_from_spec(m: MaterialSpec) -> Material:
    if m.kind == "mat8":
        return OrthotropicMaterial(m.name, m.e1, m.e2, m.nu12, m.g12, m.rho, m.g1z, m.g2z,
                                   m.xt, m.xc, m.yt, m.yc, m.s)
    if m.kind == "mat1":
        return IsotropicMaterial(m.name, m.e1, m.nu12, m.rho)
    raise ParameterError(f"material {m.name}: unknown kind {m.kind!r}")


def library_from_params(p: ModelParams) -> LayupLibrary:
    materials = {m.name: material_from_spec(m) for m in p.materials}
    specs = {s.name: s for s in p.layups}
    layups: dict[str, LayupDefinition] = {}

    def resolve(name: str, stack: tuple[str, ...] = ()) -> LayupDefinition:
        if name in layups:
            return layups[name]
        if name in stack:
            raise ParameterError(f"cyclic layup base chain {' -> '.join((*stack, name))}")
        spec: LayupSpec | None = specs.get(name)
        if spec is None:
            raise ParameterError(f"unknown layup {name!r}")
        base = resolve(spec.base, (*stack, name)) if spec.base else None
        groups = [PlyGroup(g.material, g.thickness, g.angle, g.n_start, g.z_start, g.z_end,
                           g.n_end) for g in spec.groups]
        for g in groups:
            if g.material not in materials:
                raise ParameterError(f"layup {name}: unknown material {g.material!r}")
        layups[name] = build_layup(name, groups, base, spec.base_inside)
        return layups[name]

    for name in specs:
        resolve(name)
    for lay in layups.values():
        lay.validate(p.blade.span)
    return LayupLibrary(materials, layups)
