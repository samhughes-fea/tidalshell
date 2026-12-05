"""Materials, plies, spanwise layups (with ply drops) and classical lamination theory.

Layup convention: plies are listed from the **outer** (OML / loaded) face inwards. The
exporter reverses them for PCOMP, whose first ply sits on the element's negative-normal
side (element normals point outward from the blade).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.errors import ParameterError
from ..core.laws import ZLaw
from ..core.types import AnyArray, FloatArray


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

    def q_matrix(self) -> FloatArray:
        """Reduced stiffness matrix in the material axes."""
        nu21 = self.nu12 * self.e2 / self.e1
        d = 1.0 - self.nu12 * nu21
        return np.array([
            [self.e1 / d, self.nu12 * self.e2 / d, 0.0],
            [self.nu12 * self.e2 / d, self.e2 / d, 0.0],
            [0.0, 0.0, self.g12],
        ])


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

    def q_matrix(self) -> FloatArray:
        d = 1.0 - self.nu**2
        return np.array([
            [self.e / d, self.nu * self.e / d, 0.0],
            [self.nu * self.e / d, self.e / d, 0.0],
            [0.0, 0.0, self.g],
        ])


@dataclass(frozen=True, slots=True)
class NonStructuralMaterial:
    """A layer that adds mass and thickness but no stiffness (e.g. gelcoat or a surface mat
    in a design basis that treats them as non-load-bearing). In lamination theory it takes
    its place in the stack with a zero stiffness matrix; FE properties carry its mass as
    non-structural mass, since solvers take no zero-stiffness plies."""

    name: str
    rho: float

    def q_matrix(self) -> FloatArray:
        return np.zeros((3, 3))


Material = OrthotropicMaterial | IsotropicMaterial | NonStructuralMaterial


@dataclass(frozen=True, slots=True)
class Ply:
    """One ply: material name, thickness [m] and fibre angle [deg] from the element x1 axis."""

    material: str
    thickness: float
    angle: float = 0.0


@dataclass(frozen=True, slots=True)
class PlyRun:
    """A ply present for ``z_start <= z < z_end`` (ply drop at ``z_end``)."""

    ply: Ply
    z_start: float
    z_end: float

    def active(self, z: FloatArray) -> AnyArray:
        return (z >= self.z_start) & (z < self.z_end)


@dataclass(frozen=True)
class LayupDefinition:
    """A spanwise-varying stacking sequence (outer face first)."""

    name: str
    runs: tuple[PlyRun, ...]

    def plies_at(self, z: float) -> tuple[Ply, ...]:
        zz = np.asarray([z])
        return tuple(r.ply for r in self.runs if r.active(zz)[0])

    def thickness(self, z: FloatArray) -> FloatArray:
        zz = np.asarray(z, dtype=np.float64)
        if not self.runs:
            return np.zeros(zz.shape)
        start = np.array([r.z_start for r in self.runs])
        end = np.array([r.z_end for r in self.runs])
        t = np.array([r.ply.thickness for r in self.runs])
        flat = zz.ravel()[:, None]
        active = (flat >= start) & (flat < end)
        return np.asarray(active @ t, dtype=np.float64).reshape(zz.shape)

    def drop_locations(self) -> FloatArray:
        """All z at which the stacking sequence changes."""
        return np.unique([v for r in self.runs for v in (r.z_start, r.z_end)])

    def validate(self, span: float) -> None:
        """Every station in ``[0, span]`` must carry at least one ply.

        The stack is piecewise constant between drop locations, so checking one point in
        every interval (and both span ends) is exhaustive.
        """
        cuts = np.unique(np.clip(np.concatenate([[0.0, span], self.drop_locations()]),
                                 0.0, span))
        probes = np.concatenate([cuts, 0.5 * (cuts[1:] + cuts[:-1])])
        t = self.thickness(probes)
        if np.any(t <= 0.0):
            bad = probes[t <= 0.0]
            raise ParameterError(f"layup {self.name!r} has no plies at z={bad.min():.4f}"
                                 f" (and {bad.size - 1} more probe(s))")


class LayupThicknessLaw(ZLaw):
    """Laminate thickness of a layup as a spanwise law (single source of truth)."""

    def __init__(self, layup: LayupDefinition) -> None:
        self.layup = layup

    def _eval(self, z: FloatArray) -> FloatArray:
        return self.layup.thickness(z)


@dataclass(frozen=True, slots=True)
class PlyGroup:
    """Parametric ply block: ``n_start`` plies at ``z_start`` dropping linearly to ``n_end``.

    Plies are dropped one at a time at evenly staggered stations between ``z_start`` and
    ``z_end``; the remaining ``n_end`` plies end at ``z_end``.
    """

    material: str
    thickness: float
    angle: float
    n_start: int
    z_start: float
    z_end: float
    n_end: int | None = None

    def runs(self) -> list[PlyRun]:
        n_end = self.n_start if self.n_end is None else self.n_end
        if n_end > self.n_start or n_end < 0:
            raise ParameterError("PlyGroup n_end must be within [0, n_start]")
        ply = Ply(self.material, self.thickness, self.angle)
        drops = self.n_start - n_end
        ends = list(np.linspace(self.z_start, self.z_end, drops + 2)[1:-1]) if drops else []
        ends = sorted(ends, reverse=True) + [self.z_end] * n_end
        # outermost plies run longest so drops happen on the inner face
        return [PlyRun(ply, self.z_start, float(e)) for e in sorted(ends, reverse=True)]


@dataclass(frozen=True)
class LayupLibrary:
    """Named materials and layups."""

    materials: Mapping[str, Material]
    layups: Mapping[str, LayupDefinition]

    def material(self, name: str) -> Material:
        try:
            return self.materials[name]
        except KeyError as exc:
            raise ParameterError(f"unknown material {name!r}") from exc

    def layup(self, name: str) -> LayupDefinition:
        try:
            return self.layups[name]
        except KeyError as exc:
            raise ParameterError(f"unknown layup {name!r}") from exc


def build_layup(name: str, groups: Sequence[PlyGroup], base: LayupDefinition | None = None,
                base_inside: bool = False) -> LayupDefinition:
    """Compose a layup from ply groups, optionally wrapping/extending a base layup."""
    runs: list[PlyRun] = [r for g in groups for r in g.runs()]
    if base is not None:
        runs = [*runs, *base.runs] if base_inside else [*base.runs, *runs]
    return LayupDefinition(name, tuple(runs))


# ----------------------------------------------------------------------------- CLT
@dataclass(frozen=True, slots=True)
class LaminateStiffness:
    """ABD summary of a laminate with x1 along the element material axis."""

    thickness: float
    a: FloatArray
    b: FloatArray
    d: FloatArray
    areal_mass: float

    @property
    def e_x(self) -> float:
        """Effective membrane modulus along the material axis."""
        return float(1.0 / (self.thickness * np.linalg.inv(self.a)[0, 0]))

    @property
    def g_xy(self) -> float:
        """Effective membrane shear modulus."""
        return float(1.0 / (self.thickness * np.linalg.inv(self.a)[2, 2]))

    @property
    def density(self) -> float:
        return self.areal_mass / self.thickness


@dataclass
class CLT:
    """Classical lamination theory on a ply stack."""

    library: LayupLibrary
    _cache: dict[tuple[Ply, ...], LaminateStiffness] = field(default_factory=dict)

    @staticmethod
    def _rotated_q(q: FloatArray, angle_deg: float) -> FloatArray:
        t = np.radians(angle_deg)
        c, s = np.cos(t), np.sin(t)
        tm = np.array([[c * c, s * s, 2 * c * s], [s * s, c * c, -2 * c * s],
                       [-c * s, c * s, c * c - s * s]])
        r = np.diag([1.0, 1.0, 2.0])
        tinv = np.linalg.inv(tm)
        return np.asarray(tinv @ q @ r @ tm @ np.linalg.inv(r))

    def laminate(self, plies: Iterable[Ply]) -> LaminateStiffness:
        key = tuple(plies)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if not key:
            raise ParameterError("empty laminate")
        h = sum(p.thickness for p in key)
        z = -0.5 * h
        a = np.zeros((3, 3))
        b = np.zeros((3, 3))
        d = np.zeros((3, 3))
        mass = 0.0
        for p in key:
            mat = self.library.material(p.material)
            qb = self._rotated_q(mat.q_matrix(), p.angle)
            z1 = z + p.thickness
            a += qb * (z1 - z)
            b += 0.5 * qb * (z1**2 - z**2)
            d += qb * (z1**3 - z**3) / 3.0
            mass += mat.rho * p.thickness
            z = z1
        out = LaminateStiffness(h, a, b, d, mass)
        self._cache[key] = out
        return out
