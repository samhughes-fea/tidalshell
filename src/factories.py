"""Translate parameter records into domain objects (used by the composition root)."""

from __future__ import annotations

from plybook import PlyGroup, PlyStack

from .blade.airfoil import AirfoilFamily, BladeGeometry, CSTAirfoil
from .composite.layups import Layup, LayupLibrary, book_ply, ply_book
from .composite.materials import IsotropicMaterial, Material, OrthotropicMaterial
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


def _ply_groups(name: str, spec: LayupSpec, materials: dict[str, Material]) -> list[PlyGroup]:
    """The layup's own groups as plybook groups, outer face first."""
    out = []
    for g in spec.groups:
        if g.material not in materials:
            raise ParameterError(f"layup {name}: unknown material {g.material!r}")
        if g.n_start == 0:  # a sizing loop may leave a group empty
            continue
        try:
            out.append(PlyGroup(book_ply(g.material, g.angle), g.n_start, g.z_start, g.z_end,
                                g.n_end, g.thickness))
        except ValueError as exc:
            raise ParameterError(f"layup {name}: {exc}") from exc
    return out


def library_from_params(p: ModelParams) -> LayupLibrary:
    materials = {m.name: material_from_spec(m) for m in p.materials}
    specs = {s.name: s for s in p.layups}
    groups: dict[str, list[PlyGroup]] = {}

    def resolve(name: str, stack: tuple[str, ...] = ()) -> list[PlyGroup]:
        if name in groups:
            return groups[name]
        if name in stack:
            raise ParameterError(f"cyclic layup base chain {' -> '.join((*stack, name))}")
        spec: LayupSpec | None = specs.get(name)
        if spec is None:
            raise ParameterError(f"unknown layup {name!r}")
        base = resolve(spec.base, (*stack, name)) if spec.base else []
        own = _ply_groups(name, spec, materials)
        groups[name] = [*own, *base] if spec.base_inside else [*base, *own]
        return groups[name]

    for name in specs:
        resolve(name)
    book = ply_book({book_ply(g.material, g.angle): (materials[g.material], g.angle)
                     for s in p.layups for g in s.groups})
    layups: dict[str, Layup] = {}
    for name, outer_first in groups.items():
        if not outer_first:
            raise ParameterError(f"layup {name!r} has no plies")
        layups[name] = Layup(name, PlyStack(reversed(outer_first), name), book)
        layups[name].validate(p.blade.span)
    return LayupLibrary(materials, layups)
