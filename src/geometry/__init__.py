"""Adapter to the implicit-geometry-kernel (``implicit_geometry_kernel``).

The only package in tidalshell that imports the kernel (``tests/test_geometry_adapter.py``
checks it). Everything else uses the ``core.interfaces`` types it returns.
"""

from __future__ import annotations

from .blade import (
    chord_points_b,
    kernel_blade_from_params,
    kernel_blade_from_windio,
    oml_areas_b,
    placed_twist_rad,
)
from .comparison import comparison_shell_mesh
from .kernel import KERNEL_SERIES, KernelShellGeometry, geos_ready, kernel_version
from .outer_shape import unit_coordinates
from .production import element_stations, mesh_from_kernel, properties_from_kernel

__all__ = [
    "KERNEL_SERIES", "KernelShellGeometry", "chord_points_b", "comparison_shell_mesh",
    "element_stations", "geos_ready", "kernel_blade_from_params", "kernel_blade_from_windio",
    "kernel_version", "mesh_from_kernel", "oml_areas_b", "placed_twist_rad",
    "properties_from_kernel", "unit_coordinates",
]
