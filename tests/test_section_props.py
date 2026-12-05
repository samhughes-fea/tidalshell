"""Thin-walled section properties against closed-form solutions."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.app import BladeModel
from tidalshell.section.props import WallBranch, thin_wall_properties

E, G, T, RHO = 70e9, 26e9, 0.004, 2700.0


def arc(r: float, a0: float, a1: float, n: int) -> np.ndarray:
    t = np.linspace(a0, a1, n)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def test_circular_tube() -> None:
    r = 0.5
    b = [WallBranch(arc(r, 0, np.pi, 2001), E, G, T, RHO),
         WallBranch(arc(r, np.pi, 2 * np.pi, 2001), E, G, T, RHO)]
    sp = thin_wall_properties(b, [[(0, False), (1, False)]])
    assert sp.ea == pytest.approx(E * 2 * np.pi * r * T, rel=1e-5)
    assert sp.ei_flap == pytest.approx(E * np.pi * r**3 * T, rel=1e-5)
    assert sp.ei_edge == pytest.approx(E * np.pi * r**3 * T, rel=1e-5)
    assert sp.gj == pytest.approx(G * 2 * np.pi * r**3 * T, rel=1e-4)
    assert sp.mass_per_length == pytest.approx(RHO * 2 * np.pi * r * T, rel=1e-5)


def test_two_cell_box_torsion() -> None:
    """Two equal square cells (side a) sharing a middle web, uniform G t.

    Closed form (symmetry => q1 = q2 = q, the web carries no shear):
    the outer wall of each cell has length 3a, so q = 2 a^2 G t / (3a) and
    GJ = 2 * (2 A q) with A = a^2  ->  GJ = 8 a^3 G t / 3.
    """
    a = 0.3
    pts = {
        "bottom_l": np.array([[0, 0], [-a, 0]]), "left": np.array([[-a, 0], [-a, a]]),
        "top_l": np.array([[-a, a], [0, a]]), "web": np.array([[0, a], [0, 0]]),
        "bottom_r": np.array([[a, 0], [0, 0]]), "top_r": np.array([[0, a], [a, a]]),
        "right": np.array([[a, a], [a, 0]]),
    }
    names = list(pts)
    br = [WallBranch(np.asarray(pts[k], dtype=float), E, G, T, RHO) for k in names]
    idx = {k: i for i, k in enumerate(names)}
    left = [(idx["bottom_l"], False), (idx["left"], False), (idx["top_l"], False),
            (idx["web"], False)]
    right = [(idx["web"], True), (idx["top_r"], False), (idx["right"], False),
             (idx["bottom_r"], False)]
    sp = thin_wall_properties(br, [left, right])
    assert sp.gj == pytest.approx(8 * a**3 * G * T / 3, rel=1e-9)


def test_open_strip_saint_venant() -> None:
    b = [WallBranch(np.array([[0.0, 0.0], [1.0, 0.0]]), E, G, T, RHO)]
    sp = thin_wall_properties(b, [])
    assert sp.gj == pytest.approx(G * T**3 / 3, rel=1e-12)
    assert sp.shear_center == pytest.approx((0.5, 0.0))  # on the strip, at its centroid
    assert sp.ei_edge == pytest.approx(E * T / 12, rel=1e-12)


def test_blade_distributions_are_physical(model: BladeModel) -> None:
    sp = model.section_properties()
    z = np.array([s.z for s in sp])
    ei = np.array([s.ei_flap for s in sp])
    gj = np.array([s.gj for s in sp])
    m = np.array([s.mass_per_length for s in sp])
    out = z > 2.5  # outboard of the root transition: monotone decrease to the tip
    assert np.all(np.diff(ei[out]) < 0)
    assert np.all(np.diff(gj[out]) < 0)
    assert np.all(np.diff(m[out]) <= 1e-9)
    assert np.all(np.array([s.ea for s in sp]) > 0)


# ----------------------------------------------------------------------------- blade axes
def _line(p0: tuple[float, float], p1: tuple[float, float], n: int = 2001) -> np.ndarray:
    return np.column_stack([np.linspace(p0[0], p1[0], n), np.linspace(p0[1], p1[1], n)])


def test_shear_center_open_semicircle() -> None:
    """Thin open semicircular arc: shear centre 4R/pi from the centre, on the convex side."""
    r = 0.5
    sp = thin_wall_properties([WallBranch(arc(r, -np.pi / 2, np.pi / 2, 4001), E, G, T, RHO)],
                              [])
    assert sp.shear_center[0] == pytest.approx(4 * r / np.pi, rel=1e-6)
    assert sp.shear_center[1] == pytest.approx(0.0, abs=1e-9)


def test_shear_center_channel() -> None:
    """Channel (web height h, flange width b, uniform t): e = 3 b^2 / (h + 6 b) behind the web."""
    h, b = 0.4, 0.2
    br = [WallBranch(_line((b, -h / 2), (0, -h / 2)), E, G, T, RHO),
          WallBranch(_line((0, -h / 2), (0, h / 2)), E, G, T, RHO),
          WallBranch(_line((0, h / 2), (b, h / 2)), E, G, T, RHO)]
    sp = thin_wall_properties(br, [])
    assert sp.shear_center[0] == pytest.approx(-3 * b**2 / (h + 6 * b), rel=1e-6)


def test_shear_center_closed_sections_by_symmetry() -> None:
    tube = [WallBranch(arc(0.5, 0, np.pi, 2001), E, G, T, RHO),
            WallBranch(arc(0.5, np.pi, 2 * np.pi, 2001), E, G, T, RHO)]
    sp = thin_wall_properties(tube, [[(0, False), (1, False)]])
    np.testing.assert_allclose(sp.shear_center, (0.0, 0.0), atol=1e-9)
    # single-cell box with a thick left wall: shear centre moves towards the stiffer wall
    a = 0.3
    walls = [WallBranch(_line((a, -a), (a, a)), E, G, T, RHO),
             WallBranch(_line((a, a), (-a, a)), E, G, T, RHO),
             WallBranch(_line((-a, a), (-a, -a)), E, G, 3 * T, RHO),
             WallBranch(_line((-a, -a), (a, -a)), E, G, T, RHO)]
    sp = thin_wall_properties(walls, [[(0, False), (1, False), (2, False), (3, False)]])
    assert sp.shear_center[0] < 0.0
    # symmetric about y = 0 up to the O(h^2) midpoint quadrature (h = 0.6 m / 2000)
    assert sp.shear_center[1] == pytest.approx(0.0, abs=10 * (0.6 / 2000) ** 2)


def test_mass_and_buoyancy_centres_tube() -> None:
    tube = [WallBranch(arc(0.5, 0, np.pi, 2001), E, G, T, RHO),
            WallBranch(arc(0.5, np.pi, 2 * np.pi, 2001), E, G, T, RHO)]
    sp = thin_wall_properties(tube, [[(0, False), (1, False)]])
    np.testing.assert_allclose(sp.mass_center, (0.0, 0.0), atol=1e-9)
    assert sp.laminate_area == pytest.approx(2 * np.pi * 0.5 * T, rel=1e-6)
    # mass moment of inertia about the shear centre: m R^2
    assert sp.mass_moment_sc == pytest.approx(sp.mass_per_length * 0.25, rel=1e-5)


def test_blade_axes_are_physical(model: BladeModel) -> None:
    for sp in model.section_properties():
        if sp.z < 2.5:
            continue
        c, pa = sp.chord, sp.pitch_axis_fraction
        assert 0.0 < sp.shear_center[0] / c + pa < 1.0
        assert 0.0 < sp.mass_center[0] / c + pa < 1.0
        assert sp.hydrodynamic_center[0] / c + pa == pytest.approx(0.25)
        assert sp.buoyancy_per_length_sealed > sp.buoyancy_per_length_flooded > 0
        assert sp.added_mass_per_length == pytest.approx(1025 * np.pi * c**2 / 4)
