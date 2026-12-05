"""Unique shell edges and the S8R mid-side fold check.

Quadratic decks place one node per unique edge. A mid-side node that folds the
element map is put back on the chord. This does not project nodes onto a
station-network surface.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..core.types import AnyArray, FloatArray
from .shell import ShellMesh


def planes(z: FloatArray, mask: AnyArray | None = None) -> Iterator[tuple[float, AnyArray]]:
    """The points in each distinct z-plane: (z, their indices) in ascending z."""
    idx = np.arange(z.size) if mask is None else np.nonzero(mask)[0]
    if not idx.size:
        return
    order = idx[np.argsort(z[idx], kind="stable")]
    zs, first = np.unique(z[order], return_index=True)
    for zz, sel in zip(zs, np.split(order, first[1:]), strict=True):
        yield float(zz), sel


def unique_edges(mesh: ShellMesh) -> tuple[AnyArray, AnyArray]:
    """The quads' unique edges (sorted node pairs) and each element's four edge indices."""
    q = mesh.quads
    edges = np.stack([q, np.roll(q, -1, axis=1)], axis=-1).reshape(-1, 2)
    uniq, inv = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 4)


def straighten_folded_midsides(mesh: ShellMesh, midside: FloatArray, passes: int = 4
                               ) -> tuple[FloatArray, int]:
    """Put a mid-side node back on the chord when it folds the S8R map at the centre."""
    uniq, of_elem = unique_edges(mesh)
    straight = 0.5 * (mesh.xyz[uniq[:, 0]] + mesh.xyz[uniq[:, 1]])
    mids = np.array(midside, dtype=np.float64, copy=True)
    if mids.shape != straight.shape:
        raise ValueError(f"midside shape {mids.shape} != unique edges {straight.shape}")
    moved = np.linalg.norm(mids - straight, axis=1) > 1e-12
    candidates = np.nonzero(moved[of_elem].any(axis=1))[0]
    n_fix = 0
    for _ in range(passes):
        bad = _folded_s8r_elements(mesh, mids, of_elem, candidates)
        if not bad.size:
            break
        edges = np.unique(of_elem[bad])
        n_fix += int(edges.size)
        mids[edges] = straight[edges]
    return mids, n_fix


def _folded_s8r_elements(mesh: ShellMesh, mids: FloatArray, of_elem: AnyArray,
                         elems: AnyArray) -> AnyArray:
    """Elements whose S8R Jacobian at the centre is not positive."""
    if elems.size == 0:
        return elems
    q = mesh.quads
    d_xi = np.array([-0.25, 0.25, 0.25, -0.25, 0.0, 0.5, 0.0, -0.5])
    d_eta = np.array([-0.25, -0.25, 0.25, 0.25, -0.5, 0.0, 0.5, 0.0])
    bad: list[int] = []
    for e in elems:
        p = np.vstack([mesh.xyz[q[e]], mids[of_elem[e]]])
        c = p[:4].mean(0)
        a = p[:4] - c
        _, _, vh = np.linalg.svd(a, full_matrices=False)
        e1, e2 = vh[0], vh[1]
        xy = np.column_stack([(p - c) @ e1, (p - c) @ e2])
        det = (float(d_xi @ xy[:, 0]) * float(d_eta @ xy[:, 1])
               - float(d_xi @ xy[:, 1]) * float(d_eta @ xy[:, 0]))
        if det <= 0.0:
            bad.append(int(e))
    return np.asarray(bad, dtype=np.int64)
