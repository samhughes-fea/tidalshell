"""The deck's materials and ply: what a MAT1, MAT8 or PCOMP line holds.

Plies are listed from the **outer** (OML / loaded) face inwards in a layup. The exporter
reverses them for PCOMP, whose first ply sits on the element's negative-normal side (element
normals point outward from the blade). Laminate theory is laminate-constitutive-model's
(:mod:`.laminates`), and the layups are plybook's (:mod:`.layups`).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OrthotropicMaterial:
    """Plane-stress orthotropic ply material (Nastran MAT8)."""

    name: str
    e1: float
    e2: float
    nu12: float
    g12: float
    rho: float
    g1z: float | None = None
    g2z: float | None = None
    xt: float = 0.0
    xc: float = 0.0
    yt: float = 0.0
    yc: float = 0.0
    s: float = 0.0


@dataclass(frozen=True, slots=True)
class IsotropicMaterial:
    """Isotropic material (Nastran MAT1)."""

    name: str
    e: float
    nu: float
    rho: float

    @property
    def g(self) -> float:
        return self.e / (2.0 * (1.0 + self.nu))


@dataclass(frozen=True, slots=True)
class NonStructuralMaterial:
    """A layer that adds mass and thickness but no stiffness (e.g. gelcoat or a surface mat
    in a design basis that treats them as non-load-bearing). FE properties
    carry its mass as non-structural mass, since solvers take no zero-stiffness plies."""

    name: str
    rho: float


Material = OrthotropicMaterial | IsotropicMaterial | NonStructuralMaterial


@dataclass(frozen=True, slots=True)
class Ply:
    """One ply: material name, thickness [m] and fibre angle [deg] from the element x1 axis."""

    material: str
    thickness: float
    angle: float = 0.0
