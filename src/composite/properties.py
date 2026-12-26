"""Shell properties and materials of a mesh: what each element's property id stands for."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..core.types import FloatArray, IntArray
from .materials import (
    Material,
    Ply,
)


@dataclass(frozen=True)
class ShellProperty:
    """A PCOMP (plies listed bottom -> top along the element normal) or a PSHELL."""

    pid: int
    feature: str
    plies: tuple[Ply, ...]
    homogeneous: bool = False
    nsm: float = 0.0
    #: position of the element's reference (node) surface above the laminate mid-plane, in
    #: units of the laminate thickness: 0 nodes on the mid-plane, 0.5 nodes on the top
    #: (outer, +normal) face with the laminate below them (walls referenced to the OML)
    offset: float = 0.0

    @property
    def thickness(self) -> float:
        return sum(p.thickness for p in self.plies)


@dataclass(frozen=True)
class MaterialCard:
    mid: int
    material: Material


@dataclass(frozen=True)
class ElementProperties:
    element_pid: IntArray
    element_theta: FloatArray
    element_thickness: FloatArray
    element_areal_mass: FloatArray
    properties: tuple[ShellProperty, ...]
    materials: tuple[MaterialCard, ...]

    def mid_of(self, name: str) -> int:
        return next(m.mid for m in self.materials if m.material.name == name)


def density_as_nsm(props: ElementProperties) -> ElementProperties:
    """Carry every laminate's mass as PCOMP/PSHELL non-structural mass, densities zero.

    Shell element mass is a per-unit-area quantity, so ``NSM = sum(rho_i t_i)`` with zero ply
    densities gives the same mass matrix. Used for MYSTRAN, whose PCOMP mass loop multiplies
    each ply's thickness by the *previous* ply's density (the density is loaded after the
    mass is accumulated), which over-weights sandwich laminates.
    """
    rho = {m.material.name: m.material.rho for m in props.materials}
    new_props = tuple(
        replace(p, nsm=p.nsm + sum(rho[ply.material] * ply.thickness for ply in p.plies))
        for p in props.properties)
    mats = tuple(replace(m, material=replace(m.material, rho=0.0)) for m in props.materials)
    return replace(props, properties=new_props, materials=mats)
