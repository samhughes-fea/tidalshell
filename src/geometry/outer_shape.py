"""The parametric blade's sections as the kernel's aerofoils.

One CST shape is scaled in thickness about its camber line, given a blunt trailing edge, and
blended with a circle over the root transition. Each step is a kernel ``Airfoil`` operation.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from ..blade.planform import BladePlanform
from ..core.types import FloatArray


@lru_cache(maxsize=8)
def _base(upper: tuple[float, ...], lower: tuple[float, ...], n: int) -> Any:
    from implicit_geometry_kernel import Airfoil

    # the kernel's lower weights are positive downwards
    return Airfoil.cst(upper, [-w for w in lower], n=2 * n - 1)


def airfoil_at(g: BladePlanform, z: float) -> Any:
    """The aerofoil at ``z``, without the root circle (what XFOIL takes)."""
    n = g.n_airfoil_points
    base = _base(tuple(g.cst_upper), tuple(g.cst_lower), n)
    return base.with_thickness(g.thickness_ratio.scalar(z), n=n).with_te_thickness(
        g.te_thickness.scalar(z), n=n)


def section_at(g: BladePlanform, z: float) -> Any:
    """The section at ``z``: :func:`airfoil_at`, blended with the root circle."""
    from implicit_geometry_kernel import Airfoil

    foil = airfoil_at(g, z)
    w = g.airfoil_weight(z)
    if w >= 1.0:
        return foil
    n = g.n_airfoil_points
    return Airfoil.blend(Airfoil.ellipse(1.0, n=n), foil, w, n=n)


def unit_coordinates(g: BladePlanform, z: float) -> FloatArray:
    """Unit-chord polygon of :func:`airfoil_at`: upper TE, LE, lower TE."""
    return np.asarray(airfoil_at(g, z).contour_points(g.n_airfoil_points))


def section_polygon(g: BladePlanform, z: float) -> FloatArray:
    """The section at ``z`` as a polygon ``(n, 2)`` in the blade frame [m]."""
    unit = np.asarray(section_at(g, z).contour_points(g.n_airfoil_points))
    local = np.column_stack([unit[:, 0] - g.pivot(z), unit[:, 1]]) * g.chord.scalar(z)
    pts = np.column_stack([local, np.full(len(local), z)])
    return np.asarray(g.path().to_global(pts)[:, :2])
