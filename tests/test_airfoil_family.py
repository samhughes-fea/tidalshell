"""Airfoil sections from tabulated coordinates (tidalshell.io.windio).

* The tabulated points are joined by a cubic spline in arc length: a NACA 0012 given by 41
  points per surface is reproduced within 2e-4 chord (normal distance, the leading edge
  included), where a linear y(x) reading misses the nose by an order of magnitude more.
* The family is keyed by the labelled thickness (the blade's rthick refers to it): an
  airfoil whose label differs from its measured thickness comes back exactly at its label.
"""

from __future__ import annotations

import numpy as np

from tidalshell.io.windio import Airfoil, TabulatedAirfoilFamily, normalise_airfoil


def _naca00(t: float, x: np.ndarray) -> np.ndarray:
    return 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3
                      - 0.1036 * x**4)


def _closed(t: float, n: int) -> np.ndarray:
    """TE -> suction -> LE -> pressure -> TE, cosine spaced."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    y = _naca00(t, x)
    return np.vstack([np.column_stack([x[::-1], y[::-1]]), np.column_stack([x[1:], -y[1:]])])


def _normal_distance(pts: np.ndarray, curve: np.ndarray) -> np.ndarray:
    a, b = curve[:-1], curve[1:]
    d = b - a
    ll = np.maximum((d**2).sum(1), 1e-300)
    out = np.empty(len(pts))
    for i, q in enumerate(pts):
        s = np.clip(((q - a) * d).sum(1) / ll, 0.0, 1.0)
        out[i] = np.sqrt(((a + s[:, None] * d - q) ** 2).sum(1)).min()
    return out


def test_spline_reproduces_the_nose() -> None:
    coarse = _closed(0.12, 41)
    psi, ys, yp = normalise_airfoil(coarse[:, 0], coarse[:, 1], 241)
    ours = np.vstack([np.column_stack([psi[::-1], ys[::-1]]), np.column_stack([psi[1:], yp[1:]])])
    exact = _closed(0.12, 4001)
    dev = _normal_distance(ours, exact)
    assert dev.max() < 2e-4
    nose = ours[:, 0] < 0.02
    assert dev[nose].max() < 2e-4


def test_label_keyed_family_returns_the_file_shape() -> None:
    thin, thick = _closed(0.12, 201), _closed(0.21, 201)
    # labelled 0.125 although it measures 0.12 (as some reference airfoils are)
    fam = TabulatedAirfoilFamily.from_airfoils(
        [Airfoil("a", 0.125, thin, ()), Airfoil("b", 0.21, thick, ())], 241)
    unit = fam.unit_coordinates(0.125)
    assert abs(float(np.ptp(unit[:, 1])) - 0.12) < 1e-4  # its own thickness, not rescaled
    dev = _normal_distance(unit, _closed(0.12, 4001))
    assert dev.max() < 2e-4
    # half way between the labels: the blend of the two shapes, its thickness the blend too
    mid = fam.unit_coordinates(0.5 * (0.125 + 0.21))
    assert abs(float(np.ptp(mid[:, 1])) - 0.5 * (0.12 + 0.21)) < 2e-3


def test_circle_listed_without_its_closing_point_is_closed_smoothly() -> None:
    """A root circle tabulated from its trailing edge round to just before it (as some
    published NuMAD shapes are): both surfaces reach the trailing edge and no corner appears there
    (left open, one surface stopped short and the section got a step of 3 % chord)."""
    th = np.linspace(0.0, 2.0 * np.pi, 101)[:-1]  # no closing point
    x, y = 0.5 + 0.5 * np.cos(th), -0.5 * np.sin(th)  # TE -> pressure -> LE -> suction
    psi, ys, yp = normalise_airfoil(x, y, 241)
    exact = 0.5 * np.sqrt(np.clip(1.0 - (2.0 * psi - 1.0) ** 2, 0.0, None))
    assert np.max(np.abs(ys - exact)) < 1e-4 and np.max(np.abs(yp + exact)) < 1e-4


def test_sharp_trailing_edge_keeps_its_corner() -> None:
    """A closed loop with a corner at its closing point (a sharp trailing edge) is not
    rounded by a periodic spline."""
    loop = _closed(0.12, 201)  # starts and ends at (1, 0)
    psi, ys, yp = normalise_airfoil(loop[:, 0], loop[:, 1], 241)
    assert abs(ys[-1]) < 1e-6 and abs(yp[-1]) < 1e-6
    exact = _naca00(0.12, psi)
    assert np.max(np.abs(ys - exact)) < 2e-4


def test_blunt_base_listed_as_points_ends_each_surface_at_its_corner() -> None:
    """A flatback whose list runs along its base (some published shapes start at the base
    midpoint, others step from one corner to the other): each surface ends at its
    own corner. Taken as surface, the base cut the corner off one side, which then ended at
    the midpoint and the section's trailing edge was no longer blunt."""
    t_te = 0.01
    n = 101
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    y = _naca00(0.30, x) + 0.5 * t_te * x
    suction = np.column_stack([x[::-1], y[::-1]])  # TE corner -> LE
    pressure = np.column_stack([x[1:], -y[1:]])  # LE -> TE corner
    midpoint = np.array([[1.0, 0.0]])
    listed = {
        "from the base midpoint": np.vstack([midpoint, pressure[::-1], suction[::-1]]),
        "corner to corner, closed": np.vstack([suction[:1], pressure[-1:], pressure[::-1][1:],
                                               suction[::-1]]),
    }
    for name, pts in listed.items():
        psi, ys, yp = normalise_airfoil(pts[:, 0], pts[:, 1], 241)
        assert abs(ys[-1] - 0.5 * t_te) < 1e-9 and abs(yp[-1] + 0.5 * t_te) < 1e-9, name
        aft = psi > 0.9
        exact = _naca00(0.30, psi) + 0.5 * t_te * psi
        assert np.max(np.abs(ys[aft] - exact[aft])) < 2e-4, name
        assert np.max(np.abs(yp[aft] + exact[aft])) < 2e-4, name
