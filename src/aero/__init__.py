"""Hydrodynamic loads: XFOIL section analysis, polars, steady BEM and pressure mapping."""

from .pipeline import HydroLoadPipeline, HydroLoadResult
from .polars import (
    AnalyticPolarProvider,
    AnalyticPolarSource,
    Polar,
    PolarSource,
    StalledAnalyticPolarSource,
    StationPolarSet,
    XfoilPolarSource,
)
from .pressure_map import XfoilCpSource, integrate_linear
from .rotor import OperatingPoint, RotorGeometry, rotor_from_edges, section_polar, solve_rotor

__all__ = [
    "AnalyticPolarProvider", "AnalyticPolarSource", "HydroLoadPipeline", "HydroLoadResult",
    "OperatingPoint", "Polar", "PolarSource", "RotorGeometry", "StalledAnalyticPolarSource",
    "StationPolarSet", "XfoilCpSource", "XfoilPolarSource", "integrate_linear", "rotor_from_edges",
    "section_polar", "solve_rotor",
]
