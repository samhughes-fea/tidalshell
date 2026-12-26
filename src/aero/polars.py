"""Polar sources for the blade: station polars built from bem's tables, XFOIL and Viterna.

The polar tables, Viterna extrapolation, spanwise interpolation and the XFOIL driver are
bem's. tidalshell supplies what it knows about the blade: the kernel's section shapes,
the root-cylinder blend weight and the Reynolds number estimate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from bem import (
    Polar,
    PolarExtrapolator,
    StationPolars,
    ViternaExtrapolator,
    XfoilAnalysis,
    thin_aerofoil_polar,
    xfoil_polar,
)

from ..blade.planform import BladePlanform
from ..core.interfaces import PolarProvider
from ..core.types import FloatArray
from ..geometry.outer_shape import unit_coordinates
from ..params import AeroParams

__all__ = ["AnalyticPolarProvider", "AnalyticPolarSource", "Polar", "PolarExtrapolator",
           "PolarSource", "StalledAnalyticPolarSource", "StationPolarSet",
           "ViternaExtrapolator", "XfoilPolarSource"]


class StationPolarSet(PolarProvider):
    """tidalshell's :class:`PolarProvider` over bem's :class:`~bem.StationPolars`.

    The polars and their linear interpolation in radius belong to bem; this
    class only gives them the ``coefficients(alpha, r)`` interface the design
    loop and the reference adapters use.
    """

    def __init__(self, radii: Sequence[float], polars: Sequence[Polar]) -> None:
        self.stations = StationPolars(radii, polars)

    @property
    def radii(self) -> FloatArray:
        return self.stations.radii

    @property
    def polars(self) -> list[Polar]:
        return self.stations.polars

    def coefficients(self, alpha: FloatArray, r: FloatArray) -> tuple[FloatArray, FloatArray]:
        cl, cd, _cm = self.stations.coefficients(alpha, r)
        return cl, cd

    def pitching_moment(self, alpha: FloatArray, r: FloatArray) -> FloatArray:
        """Nose-up ``Cm`` from the stored polars, interpolated in radius."""
        return self.stations.coefficients(alpha, r)[2]


class AnalyticPolarProvider(PolarProvider):
    """Thin-airfoil polar ``cl = cl_alpha (alpha - alpha0)``, ``cd = cd0 + k cl^2``."""

    def __init__(self, cl_alpha: float = 2 * np.pi, alpha0: float = 0.0, cd0: float = 0.0,
                 k: float = 0.0, cm0: float = 0.0) -> None:
        self.cl_alpha, self.alpha0, self.cd0, self.k, self.cm0 = (
            cl_alpha, alpha0, cd0, k, cm0)

    def coefficients(self, alpha: FloatArray, r: FloatArray) -> tuple[FloatArray, FloatArray]:
        cl = self.cl_alpha * (np.asarray(alpha) - self.alpha0)
        return cl, self.cd0 + self.k * cl**2

    def pitching_moment(self, alpha: FloatArray, r: FloatArray) -> FloatArray:
        del r
        return np.full(np.asarray(alpha).shape, self.cm0, dtype=np.float64)


# ----------------------------------------------------------------------------- sources
class PolarSource(ABC):
    """Builds a :class:`PolarProvider` for a blade at given aero stations."""

    @abstractmethod
    def build(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
              reynolds: FloatArray) -> PolarProvider: ...


class XfoilPolarSource(PolarSource):
    """bem's XFOIL alpha sweeps on the kernel's own sections, Viterna-extended.

    tidalshell supplies the section coordinates (the kernel's CST shape at
    unit chord) and the root-cylinder blend weight; the sweep, its parsing
    and the extrapolation are bem's.
    """

    def __init__(self, analysis: XfoilAnalysis | None = None,
                 extrapolator: PolarExtrapolator | None = None) -> None:
        self.analysis = analysis or XfoilAnalysis()
        self.extrapolator = extrapolator or ViternaExtrapolator()

    def build(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
              reynolds: FloatArray) -> PolarProvider:
        polars = []
        for zk, re in zip(z, reynolds, strict=True):
            w = geometry.airfoil_weight(float(zk))
            tc = geometry.thickness_ratio.scalar(float(zk))
            if w <= 0.0 or tc > aero.xfoil_max_tc:
                polars.append(Polar.cylinder())
                continue
            pol = xfoil_polar(self.analysis, unit_coordinates(geometry, float(zk)), float(re),
                              aero.ncrit, aero.alpha_min, aero.alpha_max, aero.alpha_step,
                              self.extrapolator)
            polars.append(pol if w >= 1.0 else pol.blended(Polar.cylinder(), w))
        return StationPolarSet(list(geometry.radius(z)), polars)


class StalledAnalyticPolarSource(PolarSource):
    """bem's :func:`~bem.thin_aerofoil_polar` at every station (no external tools); cylinder blend
    over the root transition like :class:`XfoilPolarSource`."""

    def __init__(self, polar: Polar | None = None) -> None:
        self.polar = polar or thin_aerofoil_polar()

    def build(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
              reynolds: FloatArray) -> PolarProvider:
        polars = []
        for zk in z:
            w = geometry.airfoil_weight(float(zk))
            polars.append(self.polar if w >= 1.0 else
                          Polar.cylinder() if w <= 0.0 else
                          self.polar.blended(Polar.cylinder(), w))
        return StationPolarSet(list(geometry.radius(z)), polars)


class AnalyticPolarSource(PolarSource):
    """Analytic polars (no external tools) — tests and quick studies."""

    def __init__(self, provider: PolarProvider | None = None) -> None:
        self.provider = provider or AnalyticPolarProvider(cd0=0.01, k=0.01)

    def build(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
              reynolds: FloatArray) -> PolarProvider:
        return self.provider
