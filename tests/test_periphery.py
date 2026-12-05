"""Periphery-segment section properties (design-code convention): ply moduli and geometry."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.composite.materials import (
    IsotropicMaterial,
    NonStructuralMaterial,
    OrthotropicMaterial,
)
from tidalshell.reference.periphery import PeripheryIntegrator, ply_moduli

UD = OrthotropicMaterial("ud", 40e9, 10e9, 0.3, 4e9, 1900.0)


def test_off_axis_ply_moduli() -> None:
    e0, g0, rho = ply_moduli(UD, 0.0)
    assert (e0, g0, rho) == pytest.approx((40e9, 4e9, 1900.0))
    e90, g90, _ = ply_moduli(UD, 90.0)
    assert (e90, g90) == pytest.approx((10e9, 4e9))
    # classical off-axis modulus at 45 deg
    c4 = s4 = c2s2 = 0.25  # cos^4, sin^4, cos^2 sin^2 at 45 deg
    inv = c4 / 40e9 + (1 / 4e9 - 2 * 0.3 / 40e9) * c2s2 + s4 / 10e9
    assert ply_moduli(UD, 45.0)[0] == pytest.approx(1.0 / inv)
    assert ply_moduli(UD, 30.0)[0] == pytest.approx(ply_moduli(UD, -30.0)[0])
    iso = IsotropicMaterial("al", 70e9, 0.33, 2700.0)
    assert ply_moduli(iso, 17.0) == pytest.approx((70e9, iso.g, 2700.0))
    assert ply_moduli(NonStructuralMaterial("gel", 1600.0), 0.0) == (0.0, 0.0, 1600.0)


def test_line_hits_through_a_square() -> None:
    sq = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    s = PeripheryIntegrator._line_hits(sq, np.array([0.5, 0.5]), np.array([0.0, 1.0]))
    assert s == pytest.approx((-0.5, 0.5))
    assert PeripheryIntegrator._line_hits(sq, np.array([5.0, 0.5]), np.array([0.0, 1.0])) is None
