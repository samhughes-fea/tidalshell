"""Grouping of points by z-plane (tidalshell.mesh.edges.planes)."""

from __future__ import annotations

import numpy as np

from tidalshell.mesh.edges import planes


def _scan(z: np.ndarray, mask: np.ndarray) -> list[tuple[float, np.ndarray]]:
    return [(float(v), np.nonzero(mask & (z == v))[0]) for v in np.unique(z[mask])]


def test_planes_match_a_scan_per_plane(rng: np.random.Generator) -> None:
    # station planes shared by many points, and unstructured nodes each in their own plane
    z = np.concatenate([rng.choice([0.0, 0.5, 1.25], 300), rng.uniform(0.0, 2.0, 200)])
    z = z[rng.permutation(z.size)]
    mask = rng.random(z.size) < 0.7
    for m in (mask, np.ones(z.size, dtype=bool)):
        got = list(planes(z, None if m.all() else m))
        want = _scan(z, m)
        assert [g[0] for g in got] == [w[0] for w in want]
        for (_, a), (_, b) in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)


def test_planes_of_nothing_is_empty() -> None:
    assert list(planes(np.zeros(4), np.zeros(4, dtype=bool))) == []
    assert list(planes(np.zeros(0))) == []
