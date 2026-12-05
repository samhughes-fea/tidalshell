"""Arc-layered wall of windIO reference blades (no meshing)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("yaml")

from tidalshell.reference.arc import ArcProjector
from tidalshell.reference.layered import regularised_anchors


def _thin_section(z: float) -> np.ndarray:
    """A 4 % thick symmetric lens: TE (1, 0) -> suction -> LE (0, 0) -> pressure -> TE."""
    x = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, 81)))
    y = 0.2 * np.sqrt(np.maximum(x * (1 - x), 0.0)) * 0.4
    up = np.column_stack([x[::-1], y[::-1]])
    lo = np.column_stack([x[1:], -y[1:]])
    return np.vstack([up, lo])


def test_arc_projection_is_side_aware_near_a_thin_trailing_edge() -> None:
    proj = ArcProjector(_thin_section)
    # points just inside each skin near the TE: closest OML point overall may be the other
    # skin; the projection must stay on the point's own side
    x = np.array([0.95, 0.97, 0.99])
    ys = 0.2 * np.sqrt(x * (1 - x)) * 0.4
    up = np.column_stack([x, 0.4 * ys, np.zeros(3)])
    lo = np.column_stack([x, -0.4 * ys, np.zeros(3)])
    u_up, _ = proj.arc(up)
    u_lo, _ = proj.arc(lo)
    assert np.all(u_up < 0.5) and np.all(u_lo > 0.5)
    u_le, _ = proj.arc(np.array([[0.0, 0.0, 0.0]]))
    assert u_le[0] == pytest.approx(0.5, abs=0.01)


def test_points_inside_the_wall_map_to_the_bodys_leading_edge() -> None:
    """A round section whose leading edge (the file's anchor) is not the point furthest
    from the trailing edge: points inside the wall on the surface normal there map to that
    leading edge's arc (the camber-line side test alone would split them about 27 mm away
    on a published blade's root), and the sides split at it."""
    from tidalshell.core.laws import ConstantLaw

    r = 1.7
    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    circle = np.column_stack([r * np.cos(phi), r * np.sin(phi)])  # TE at +x, suction first
    le_u = 0.495
    proj = ArcProjector(lambda z: circle, le_arc=ConstantLaw(le_u))
    lp = proj.loop(0.0)
    assert lp.cum[lp.le] / lp.length == pytest.approx(le_u, abs=1e-12)
    le = lp.points[lp.le]
    depth = np.array([0.01, 0.03, 0.06])  # inside the wall, along the inward (radial) normal
    pts = np.column_stack([le[None, :] * (1.0 - depth[:, None] / r), np.zeros(3)])
    u, _ = proj.arc(pts)
    # facet resolution: the inserted point lies inside a 15 mm facet, whose normal is not
    # quite the radial line through it (2e-5 of the perimeter = 0.2 mm)
    np.testing.assert_allclose(u, le_u, atol=5e-5)


def test_regularisation_keeps_gaps_and_opens_collapsed_bands_around_a_pin() -> None:
    z = np.linspace(0.0, 1.0, 11)
    # a band collapsed onto the pin (0.5) at z = 0, opening to [0.45, 0.55] at z = 1
    curves = {"TE0": (z, np.zeros(11)), "a": (z, 0.5 - 0.05 * z), "b": (z, 0.5 + 0.05 * z),
              "TE1": (z, np.ones(11))}
    names, laws = regularised_anchors(curves, z, 0.01, [np.full(11, 0.5)])
    vals = np.array([law(z) for law in laws])
    assert names == ["TE0", "a", "b", "TE1"]
    assert np.all(np.diff(vals, axis=0) >= 0.01 - 1e-12)
    # the collapsed band opens on both sides of the pin (consistent sides along the span)
    assert np.all(vals[1] <= 0.5 - 0.01 + 1e-12) and np.all(vals[2] >= 0.5 + 0.01 - 1e-12)
    # anchors move only where they were too close
    assert vals[1][-1] == pytest.approx(0.45) and vals[2][-1] == pytest.approx(0.55)


def test_an_anchor_on_a_key_point_stays_on_it() -> None:
    """A sector edge defined at the leading edge (x/c = 0) is one line with it, not pushed
    a gap away."""
    z = np.linspace(0.0, 1.0, 11)
    curves = {"TE0": (z, np.zeros(11)), "le_edge": (z, np.full(11, 0.5)),
              "b": (z, np.full(11, 0.7)), "TE1": (z, np.ones(11))}
    _, laws = regularised_anchors(curves, z, 0.01, [np.full(11, 0.5)])
    np.testing.assert_allclose(laws[1](z), 0.5)


def test_crowded_run_between_key_points_is_spread_evenly() -> None:
    """Two edges between a web (0.40) and the leading edge (0.50) where the gap is 0.04:
    three gaps do not fit in 0.10, so the edges sit at thirds; where they fit (z <= 0.5,
    gap 0.02) nothing moves. The web exists only for z >= 0.3 (NaN elsewhere)."""
    z = np.linspace(0.0, 1.0, 11)
    gap = np.where(z > 0.5, 0.04, 0.02)
    curves = {"TE0": (z, np.zeros(11)), "cap": (z, np.full(11, 0.45)),
              "band": (z, np.full(11, 0.49)), "TE1": (z, np.ones(11))}
    web = np.where(z >= 0.3, 0.40, np.nan)
    _, laws = regularised_anchors(curves, z, gap, [np.full(11, 0.5), web])
    cap, band = laws[1](z), laws[2](z)
    out = z > 0.5
    np.testing.assert_allclose(cap[out], 0.40 + 0.1 / 3)
    np.testing.assert_allclose(band[out], 0.40 + 0.2 / 3)
    np.testing.assert_allclose(cap[~out], 0.45)
    np.testing.assert_allclose(band[~out], 0.48)  # the gap from the leading edge only


def test_placeholders_keep_clear_of_anchors_and_each_other() -> None:
    import numpy as np

    from tidalshell.reference.layered import separate_placeholders

    gap = np.array([0.05, 0.05])
    fixed = np.array([[0.40, 0.40], [0.60, 0.48]])  # two wall anchors; the interval narrows
    a = np.array([0.30, 0.41])  # station 0 real (fixed), station 1 placeholder near 0.40
    b = np.array([0.50, 0.41])  # placeholder at both stations, coincides with a at 1
    out = separate_placeholders([a, b], [np.array([False, True]), np.array([True, True])],
                                fixed, gap)
    assert out[0][0] == 0.30  # a real attachment never moves
    assert out[1][0] == 0.50  # already clear: unchanged
    # interval 0.40-0.48 too narrow for two placeholders at 0.05: spread evenly, in order
    assert out[0][1] < out[1][1]
    assert np.allclose([out[0][1], out[1][1]], [0.40 + 0.08 / 3, 0.40 + 0.16 / 3])
