"""Adapter to the implicit-geometry-kernel (``implicit_geometry_kernel``).

The only package in tidalshell that imports the kernel (``tests/test_geometry_adapter.py``
checks it). Everything else uses the ``core.interfaces`` types it returns.
"""

from __future__ import annotations

from .blade import kernel_blade_from_params, kernel_blade_from_windio
from .kernel import KERNEL_SERIES, KernelShellGeometry, geos_ready, kernel_version

__all__ = ["KERNEL_SERIES", "KernelShellGeometry", "geos_ready", "kernel_blade_from_params",
           "kernel_blade_from_windio", "kernel_version"]
