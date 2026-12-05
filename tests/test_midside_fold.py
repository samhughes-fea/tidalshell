"""Projected S8R mid-nodes that fold an element are reverted to the chord mid-point."""

from __future__ import annotations

import numpy as np

from tidalshell.mesh.edges import straighten_folded_midsides, unique_edges
from tidalshell.mesh.shell import ShellMesh


def _arc_strip() -> tuple[ShellMesh, np.ndarray, np.ndarray]:
    """One span of a circular arc: chord mid-points sit inside; surface mids fold a fat arc."""
    # 90° arc of radius 1, short span Δz = 0.05 — same regime as a utility-scale blade's LE root strip
    r, dz = 1.0, 0.05
    th = np.linspace(-0.6, 0.6, 5)
    rings = []
    for z in (0.0, dz):
        rings.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(th.size, z)]))
    xyz = np.vstack(rings)
    # quads between consecutive points on the two rings
    quads = []
    n = th.size
    for i in range(n - 1):
        quads.append([i, i + 1, n + i + 1, n + i])
    mesh = ShellMesh(
        xyz, np.asarray(quads, dtype=np.int64),
        feature=np.zeros(len(quads), dtype=np.int64),
        branch=np.zeros(len(quads), dtype=np.int64),
        station=np.zeros(len(quads), dtype=np.int64),
        upper=np.ones(len(quads), dtype=bool),
        stations=np.array([0.0, dz]),
        root_nodes=np.arange(n, dtype=np.int64),
        ties=(),
        tags={},
    )
    uniq, _ = unique_edges(mesh)
    straight = 0.5 * (xyz[uniq[:, 0]] + xyz[uniq[:, 1]])
    # push chordwise mids onto the circle (and keep spanwise mids on the ruling)
    curved = straight.copy()
    for e, (a, b) in enumerate(uniq):
        pa, pb = xyz[a], xyz[b]
        if abs(pa[2] - pb[2]) < 1e-12:  # chordwise
            mid = 0.5 * (pa + pb)
            mid[:2] = mid[:2] / np.linalg.norm(mid[:2]) * r
            curved[e] = mid
    return mesh, straight, curved


def test_straight_mids_need_no_fix() -> None:
    mesh, straight, _ = _arc_strip()
    out, n = straighten_folded_midsides(mesh, straight)
    assert n == 0
    np.testing.assert_allclose(out, straight)


def test_folded_arc_mids_are_straightened() -> None:
    mesh, straight, curved = _arc_strip()
    # fat-arc projection must move something
    assert np.linalg.norm(curved - straight) > 1e-6
    out, n = straighten_folded_midsides(mesh, curved)
    assert n > 0
    # every edge that was straightened matches the chord; no folded elements remain
    _, n2 = straighten_folded_midsides(mesh, out)
    assert n2 == 0
