"""Curvature-driven element sizing (core.geometry.curvature_sizes / resample_sizes).

A semicircle of radius R between two straight tangents, as a densely sampled polyline: the
chordal criterion asks for elements of length sqrt(8 R delta) on the arc (sag delta) and
the upper bound on the straights; nodes placed by equidistribution keep every arc edge's
sag within the tolerance (to the polyline's own resolution)."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.core.geometry import (
    curvature_sizes,
    graded_sizes,
    resample_sizes,
    size_integral,
)

R, DELTA, H_MAX = 0.03, 0.0005, 0.3


def _polyline(spacing: float = 0.001) -> np.ndarray:
    th = np.linspace(0.0, np.pi, int(np.pi * R / spacing) + 1)
    arc = np.column_stack([R * np.cos(th), R * np.sin(th)])
    leg = np.linspace(0.2, 0.0, 201)[:-1]
    right = np.column_stack([np.full(leg.size, R), -leg])
    left = np.column_stack([np.full(leg.size, -R), -leg[::-1]])
    return np.vstack([right, arc, left])


def test_target_length_on_arc_and_straights() -> None:
    p = _polyline()
    grid, h = curvature_sizes(p, H_MAX, DELTA, smooth=0.0)
    s_arc = 0.2 + 0.5 * np.pi * R  # middle of the arc
    assert np.interp(s_arc, grid, h) == pytest.approx(np.sqrt(8 * R * DELTA), rel=0.02)
    assert np.interp(0.05, grid, h) == pytest.approx(H_MAX)


def test_equidistributed_nodes_keep_the_sag() -> None:
    p = _polyline()
    grid, h = curvature_sizes(p, H_MAX, DELTA, smooth=0.0)
    n = int(np.ceil(size_integral(grid, h)))
    q = resample_sizes(p, n, grid, h)
    mid = 0.5 * (q[1:] + q[:-1])
    on_arc = mid[:, 1] > 1e-6
    sag = R - np.linalg.norm(mid[on_arc], axis=1)
    # the polyline's own chord error at 1 mm spacing is R(1 - cos(0.5 mm / R)) ~ 4 um
    assert sag.max() <= DELTA * 1.05
    # the arc alone needs about pi R / sqrt(8 R delta) elements; the straights two more
    assert n == pytest.approx(np.pi * R / np.sqrt(8 * R * DELTA) + 2, abs=2)


def test_off_without_criteria() -> None:
    _, h = curvature_sizes(_polyline(), H_MAX)
    assert np.all(h == H_MAX)


@pytest.mark.parametrize("order", [1, 2])
def test_sizes_checked_against_the_curve_meet_the_tolerance(order: int) -> None:
    """A flat ellipse (curvature varying 25x along an element where the ends are sharp):
    after adapt_sizes every element, straight or quadratic, is within the tolerance of the
    curve."""
    from tidalshell.core.geometry import adapt_sizes, element_errors

    t = np.linspace(0.0, np.pi, 4001)
    p = np.column_stack([0.5 * np.cos(t), 0.1 * np.sin(t)])  # semi-axes 0.5 and 0.1 m
    grid, h = curvature_sizes(p, H_MAX, DELTA, smooth=0.005, order=order)
    grid, h = adapt_sizes(p, grid, h, DELTA, order)
    n = int(np.ceil(size_integral(grid, h)))
    density = 1.0 / h
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
    nodes = np.interp(np.linspace(0.0, cum[-1], n + 1), cum, grid)
    assert element_errors(p, nodes, order).max() <= DELTA


def test_graded_sizes_limit_the_ratio_of_adjacent_elements() -> None:
    """A ply stop's 4 mm cap beside a 40 mm element: the sizes ramp at the gradation rate,
    never above the targets, and equidistributed nodes then differ by at most that ratio."""
    grid = np.linspace(0.0, 0.4, 4001)
    h = np.where(np.abs(grid - 0.2) < 0.004, 0.004, 0.04)
    g = graded_sizes(grid, h, 1.5)
    assert np.all(g <= h)
    assert np.abs(np.diff(g) / np.diff(grid)).max() <= np.log(1.5) + 1e-9
    assert g[np.argmin(np.abs(grid - 0.2))] == pytest.approx(0.004)
    n = int(np.ceil(size_integral(grid, g)))
    density = 1.0 / g
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
    lengths = np.diff(np.interp(np.linspace(0.0, cum[-1], n + 1), cum, grid))
    assert (np.maximum(lengths[1:] / lengths[:-1], lengths[:-1] / lengths[1:])).max() <= 1.5
    with pytest.raises(ValueError):
        graded_sizes(grid, h, 1.0)
