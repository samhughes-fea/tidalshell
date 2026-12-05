"""Parametric airfoil family and blade planform (the explicit OML provider).

Section-local frame: x along the chord from the pitch axis towards the trailing edge, y
towards the suction side. The blade frame rotates each section by the twist (positive
counter-clockwise about +z) and translates it by the pre-bend/sweep offsets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from math import comb

import numpy as np

from ..core.laws import ConstantLaw, ScaledLaw, ZLaw
from ..core.types import FloatArray
from ..kernel.paths import LawPath

#: Default CST weights: a ~24 % thick, aft-loaded tidal/wind section (S814-like character).
S814_LIKE_UPPER = (0.19, 0.24, 0.22, 0.27, 0.24, 0.27)
S814_LIKE_LOWER = (-0.19, -0.26, -0.21, -0.10, 0.02, 0.10)


@dataclass(frozen=True)
class CSTAirfoil:
    """Kulfan class/shape-transformation airfoil with an optional blunt trailing edge."""

    upper: tuple[float, ...] = S814_LIKE_UPPER
    lower: tuple[float, ...] = S814_LIKE_LOWER
    n1: float = 0.5
    n2: float = 1.0

    def _surface(self, psi: FloatArray, weights: tuple[float, ...]) -> FloatArray:
        n = len(weights) - 1
        c = psi**self.n1 * (1.0 - psi) ** self.n2
        s = sum(w * comb(n, i) * psi**i * (1.0 - psi) ** (n - i) for i, w in enumerate(weights))
        return np.asarray(c * s, dtype=np.float64)

    def surfaces(self, psi: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Upper and lower y/c at chord stations ``psi`` (sharp trailing edge)."""
        return self._surface(psi, self.upper), self._surface(psi, self.lower)

    @cached_property
    def thickness_ratio(self) -> float:
        psi = np.linspace(0.0, 1.0, 2001)
        yu, yl = self.surfaces(psi)
        return float(np.max(yu - yl))


@dataclass(frozen=True)
class AirfoilFamily:
    """One CST shape scaled in thickness about its camber line to any t/c."""

    base: CSTAirfoil = field(default_factory=CSTAirfoil)
    n_points: int = 121  # per surface, cosine spaced

    def psi(self) -> FloatArray:
        theta = np.linspace(0.0, np.pi, self.n_points)
        return 0.5 * (1.0 - np.cos(theta))

    @cached_property
    def _base_surfaces(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        psi = self.psi()
        return (psi, *self.base.surfaces(psi))

    def unit_coordinates(self, thickness_ratio: float, te_thickness: float = 0.0) -> FloatArray:
        """Closed unit-chord polygon: upper TE -> LE -> lower TE (counter-clockwise)."""
        psi, yu0, yl0 = self._base_surfaces
        yc = 0.5 * (yu0 + yl0)
        s = thickness_ratio / self.base.thickness_ratio
        yu = yc + s * (yu0 - yc) + 0.5 * te_thickness * psi
        yl = yc - s * (yc - yl0) - 0.5 * te_thickness * psi
        upper = np.column_stack([psi[::-1], yu[::-1]])
        lower = np.column_stack([psi[1:], yl[1:]])
        return np.vstack([upper, lower])

    def unit_parameter(self) -> FloatArray:
        """Chord fraction psi of each polygon vertex (same order as ``unit_coordinates``)."""
        psi = self.psi()
        return np.concatenate([psi[::-1], psi[1:]])


def naca4(code: str, n_points: int = 121, closed_te: bool = False) -> FloatArray:
    """NACA 4-digit unit polygon (upper TE -> LE -> lower TE).

    The standard definition (x^4 coefficient -0.1015) has a finite trailing-edge thickness
    of 0.252 % chord (t = 12 %); it is the geometry of the published data and of XFOIL's
    ``NACA`` command. ``closed_te`` selects the modified -0.1036 coefficient (sharp TE) —
    a different airfoil (about 9 % lower viscous Cl at 5 deg for the 0012).
    """
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    a4 = -0.1036 if closed_te else -0.1015
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_points)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 + a4 * x**4)
    if m > 0:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.vstack([np.column_stack([xu[::-1], yu[::-1]]), np.column_stack([xl[1:], yl[1:]])])


def _smoothstep(x: FloatArray) -> FloatArray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class StationShapes:
    """Unit-chord sections given at span stations (e.g. a NuMAD model's), interpolated
    linearly in z between neighbouring stations, as a lofted shell between station curves.
    Each shape is sampled on the family's chord-fraction grid (upper TE -> LE -> lower TE),
    so neighbouring shapes interpolate point by point."""

    z: tuple[float, ...]
    shapes: tuple[tuple[tuple[float, float], ...], ...]

    def __post_init__(self) -> None:
        if len(self.z) != len(self.shapes) or len(self.z) < 1:
            raise ValueError("one shape per station")
        if any(b <= a for a, b in zip(self.z, self.z[1:], strict=False)):
            raise ValueError("station z must increase")
        if len({len(s) for s in self.shapes}) != 1:
            raise ValueError("every shape needs the same number of points")

    def at(self, z: float) -> FloatArray:
        zs = np.asarray(self.z)
        if z <= zs[0]:
            return np.asarray(self.shapes[0], dtype=np.float64)
        if z >= zs[-1]:
            return np.asarray(self.shapes[-1], dtype=np.float64)
        k = int(np.searchsorted(zs, z) - 1)
        w = (z - zs[k]) / (zs[k + 1] - zs[k])
        a = np.asarray(self.shapes[k], dtype=np.float64)
        b = np.asarray(self.shapes[k + 1], dtype=np.float64)
        return (1.0 - w) * a + w * b


@dataclass(frozen=True)
class BladeGeometry:
    """Parametric planform: implements ``SectionPolygonProvider`` for the OML leaf."""

    span: float
    hub_radius: float
    chord: ZLaw
    twist_deg: ZLaw
    thickness_ratio: ZLaw
    pitch_axis: ZLaw
    te_thickness: ZLaw = field(default_factory=lambda: ConstantLaw(0.0025))
    family: AirfoilFamily = field(default_factory=AirfoilFamily)
    root_cylinder_end: float = 0.5
    transition_end: float = 2.0
    prebend_x: ZLaw = field(default_factory=lambda: ConstantLaw(0.0))
    prebend_y: ZLaw = field(default_factory=lambda: ConstantLaw(0.0))
    #: sections given per station (instead of the family scaled to the thickness law), e.g.
    #: a NuMAD model's; ``thickness_ratio`` should then follow the shapes (polar selection)
    station_shapes: StationShapes | None = None

    # ------------------------------------------------------------------ frames
    def twist_rad(self) -> ZLaw:
        return ScaledLaw(self.twist_deg, np.pi / 180.0)

    def section_keypoints(self) -> tuple[tuple[str, tuple[float, float]], ...]:
        """Named extremal points of the wall loop, as directions in the section frame: the
        trailing edge (loop seam, furthest aft) and the leading edge (furthest forward),
        which also splits the loop into suction (TE -> LE) and pressure sides."""
        return (("TE", (1.0, 0.0)), ("LE", (-1.0, 0.0)))

    def section_corners(self, z: float) -> tuple[tuple[str, FloatArray], ...]:
        """Blunt trailing-edge corners of the outer mould line: suction-side then pressure-
        side (the polygon's first and last vertices when they differ). Empty when the
        section closes sharp (or is still the root circle). The seam key takes the first
        name; the second becomes ``corner:TE_ps`` on the mid-surface."""
        poly = self.section_polygon(z)
        if poly.shape[0] < 3:
            return ()
        gap = float(np.linalg.norm(poly[0] - poly[-1]))
        c = max(float(self.chord.scalar(z)), 1e-12)
        if gap < 1e-9 * c:
            return ()
        return (("TE", np.asarray(poly[0], dtype=np.float64)),
                ("TE_ps", np.asarray(poly[-1], dtype=np.float64)))

    def path(self) -> LawPath:
        """Section frame: origin at the (pre-bent) pitch axis, rotated by twist."""
        return LawPath(self.prebend_x, self.prebend_y, self.twist_rad())

    def radius(self, z: FloatArray) -> FloatArray:
        return self.hub_radius + np.asarray(z)

    def airfoil_weight(self, z: float) -> float:
        """0 on the root cylinder, 1 outboard of the transition (smooth blend)."""
        span = max(self.transition_end - self.root_cylinder_end, 1e-9)
        return float(_smoothstep(np.asarray((z - self.root_cylinder_end) / span)))

    # ------------------------------------------------------------------ polygons
    def unit_section(self, z: float) -> FloatArray:
        """Unit-chord airfoil (no circle blend) at z, LE at (0,0) — for XFOIL."""
        if self.station_shapes is not None:
            return self.station_shapes.at(z)
        tc = self.thickness_ratio.scalar(z)
        return self.family.unit_coordinates(tc, self.te_thickness.scalar(z))

    def local_section(self, z: float) -> FloatArray:
        """Section polygon in the local frame (pitch axis origin, untwisted)."""
        c = self.chord.scalar(z)
        pa = self.pitch_axis.scalar(z)
        w = self.airfoil_weight(z)
        unit = self.unit_section(z)
        foil = np.column_stack([(unit[:, 0] - pa) * c, unit[:, 1] * c])
        if w >= 1.0:
            return foil
        psi = self.family.unit_parameter()
        gamma = np.arccos(np.clip(2.0 * psi - 1.0, -1.0, 1.0))
        n_up = self.family.n_points
        sign = np.concatenate([np.ones(n_up), -np.ones(psi.size - n_up)])
        r = 0.5 * c
        circle = np.column_stack([r * np.cos(gamma), sign * r * np.sin(gamma)])
        return np.asarray(w * foil + (1.0 - w) * circle)

    def section_polygon(self, z: float) -> FloatArray:
        """Section polygon in the blade frame (twisted, pre-bent)."""
        local = self.local_section(z)
        pts = np.column_stack([local, np.full(local.shape[0], z)])
        return self.path().to_global(pts)[:, :2]
