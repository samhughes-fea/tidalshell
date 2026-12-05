"""Per-element property assignment (implements the ``PropertySource`` protocol).

Wall elements (skin, spar caps) take the ply stack of the wall laminate's ply footprints at
their centroid (:class:`~tidalshell.composite.laminate.WallLaminate`), so staggered cap ply
edges and spanwise ply drops come from one definition; other features take their layup at the
centroid z. Spanwise ply drops land on station-band boundaries. Identical (feature,
ply-stack) pairs share one PID, which keeps result post-processing feature-aware. Properties
can be re-assigned on a cached mesh without re-meshing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core.types import FloatArray, IntArray
from ..mesh.axes import MaterialAxes
from ..mesh.shell import ShellMesh
from ..structure import FeatureTable
from .laminate import WallLaminate
from .materials import (
    CLT,
    IsotropicMaterial,
    LayupLibrary,
    Material,
    NonStructuralMaterial,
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


class PropertyAssigner:
    """Maps (feature, z) -> stacking sequence -> PID."""

    def __init__(self, library: LayupLibrary, table: FeatureTable,
                 laminate: WallLaminate | None = None,
                 member_laminates: dict[int, Any] | None = None,
                 wall_offset: float = 0.0) -> None:
        self.library = library
        self.table = table
        self.laminate = laminate
        self.member_laminates = member_laminates or {}
        self.clt = CLT(library)
        #: ShellProperty.offset of wall elements (0.5 when the wall is referenced to the OML)
        self.wall_offset = wall_offset

    def assign(self, mesh: ShellMesh, axes: MaterialAxes,
               nsm: FloatArray | None = None) -> ElementProperties:
        """One PCOMP per distinct (feature, ply stack). Whole laminates: the wall is not
        closed short of a thin edge, and no trailing-edge wedge is added."""
        cen = mesh.centroids()
        z = cen[:, 2]
        wall_ids = self._wall_ids()
        pid = np.zeros(mesh.n_elements, dtype=np.int32)
        thickness = np.zeros(mesh.n_elements)
        areal = np.zeros(mesh.n_elements)
        props: dict[tuple[int, tuple[Ply, ...], float, float], ShellProperty] = {}
        nsm_e = np.zeros(mesh.n_elements) if nsm is None else nsm
        for fid in np.unique(mesh.feature):
            spec = self.table[int(fid)]
            sel = np.nonzero(mesh.feature == fid)[0]
            # unique (stack, nsm) combinations over the elements of this feature
            stacks: dict[tuple[float, float], tuple[Ply, ...]] = {}
            lam_field = (self.laminate if int(fid) in wall_ids
                         else self.member_laminates.get(int(fid)))
            on_wall = lam_field is not None
            layup = None if on_wall else self.library.layup(spec.layup)
            wall_stacks = ({} if lam_field is None else
                           dict(zip(sel.tolist(), lam_field.stacks(cen[sel]), strict=True)))
            for e in sel:
                key = (float(z[e]), float(nsm_e[e]))
                if on_wall:
                    stack = tuple(reversed(wall_stacks[int(e)]))  # inner (bottom) first
                else:
                    stack = stacks.get(key)  # type: ignore[assignment]
                    if stack is None:
                        assert layup is not None
                        stack = tuple(reversed(layup.plies_at(key[0])))
                        stacks[key] = stack
                if not stack:
                    raise ValueError(f"feature {spec.name} has no plies at z={z[e]:.4f}")
                off = self.wall_offset if int(fid) in wall_ids else 0.0
                stack, ns_mass = self._structural(stack)
                if not stack:
                    raise ValueError(f"feature {spec.name} has only non-structural plies at "
                                     f"z={z[e]:.4f}")
                e_nsm = key[1] + ns_mass
                pkey = (int(fid), stack, e_nsm, off)
                prop = props.get(pkey)
                if prop is None:
                    homo = len(stack) == 1 and isinstance(
                        self.library.material(stack[0].material), IsotropicMaterial)
                    prop = ShellProperty(len(props) + 1, spec.name, stack, homo, e_nsm, off)
                    props[pkey] = prop
                pid[e] = prop.pid
                lam = self.clt.laminate(stack)
                thickness[e] = lam.thickness
                areal[e] = lam.areal_mass + e_nsm
        used = sorted({p.material for prop in props.values() for p in prop.plies})
        mats = tuple(MaterialCard(i + 1, self.library.material(n)) for i, n in enumerate(used))
        return ElementProperties(pid, axes.theta_deg, thickness, areal,
                                 tuple(sorted(props.values(), key=lambda p: p.pid)), mats)

    def _structural(self, stack: tuple[Ply, ...]) -> tuple[tuple[Ply, ...], float]:
        """The stack without non-structural plies, and their areal mass [kg/m^2] (carried
        as NSM). The structural plies then centre on the element's reference surface, at
        most half the removed thickness from their place in the full stack."""
        keep, mass = [], 0.0
        for p in stack:
            m = self.library.material(p.material)
            if isinstance(m, NonStructuralMaterial):
                mass += m.rho * p.thickness
            else:
                keep.append(p)
        return tuple(keep), mass

    def _wall_ids(self) -> set[int]:
        if self.laminate is None:
            return set()
        return {s.id for s in self.table if s.feature_class.is_wall}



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
