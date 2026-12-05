"""Split polygonal shell cells into quads and triangles for the deck writers.

Nastran and Abaqus have no n-gon shell. A rib or tip cell is split around one
centre node (:func:`cell_centre`: its vertex mean, or where that does not see
every edge of the cell from inside, the point that sees them best). An edge
that no other element uses gains its midpoint, and the cell becomes one quad
per vertex ``(previous midpoint, vertex, next midpoint, centre)``. An edge
another element already uses gains nothing (decision D6: no new node on a
shared edge, so a skin quad that shares the rib perimeter stays as it is). A
run of those shared edges is paired into quads ``(v, v_next, v_next2,
centre)``; a cell with an odd number of sides leaves one triangle. Three
collinear boundary nodes are two triangles: a quad would put the middle node
on a straight side and the jacobian would vanish.

Every child lies inside its cell, wound as the cell is, and the children's
areas sum to the cell's. A quad cut at a reflex corner of the cell is concave;
it is split on its one inside diagonal, the one through the reflex corner
(the other diagonal cuts a triangle outside the cell, over the next cell).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from ..core.types import FloatArray, IntArray

#: fourth node index of a triangle in ``ShellMesh.quads``
_TRI = -1

_Face = tuple[int, int, int, int]
_Emit = Callable[[_Face, int], None]


def _area_normal(pts: FloatArray) -> FloatArray:
    """Area vector of a planar polygon (Newell): its normal times its area."""
    return np.asarray(0.5 * np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0))


def _sees_every_edge(pts: FloatArray, centre: FloatArray, unit: FloatArray) -> bool:
    fan = np.cross(pts - centre, np.roll(pts, -1, axis=0) - centre) @ unit
    return bool(np.all(fan > 0.0))


def cell_centre(pts: FloatArray) -> FloatArray:
    """The node a cell (n, 3), in loop order, is split around.

    Its vertex mean when every edge is seen from there from inside (each edge and
    the centre wind as the cell does); otherwise the centre of the largest circle
    inside the region that sees every edge (the cell's visibility kernel: the
    intersection of the inner half-planes of its edges). Raises when no point sees
    every edge: the cell is not star-shaped and cannot be split around one node.
    """
    from scipy.optimize import linprog

    pts = np.asarray(pts, dtype=np.float64)
    area = _area_normal(pts)
    norm = float(np.linalg.norm(area))
    if norm <= 0.0:
        raise ValueError("a cell has no area")
    unit = area / norm
    mean = np.asarray(pts.mean(axis=0), dtype=np.float64)
    if _sees_every_edge(pts, mean, unit):
        return mean
    e1 = pts[1] - pts[0]
    e1 = e1 - (e1 @ unit) * unit
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(unit, e1)
    uv = np.column_stack([(pts - pts[0]) @ e1, (pts - pts[0]) @ e2])
    d = np.roll(uv, -1, axis=0) - uv
    length = np.linalg.norm(d, axis=1)
    keep = length > 0.0
    outward = np.column_stack([d[keep, 1], -d[keep, 0]]) / length[keep, None]
    rhs = np.einsum("ij,ij->i", outward, uv[keep])
    res = linprog([0.0, 0.0, -1.0], A_ub=np.column_stack([outward, np.ones(len(rhs))]),
                  b_ub=rhs, bounds=[(None, None), (None, None), (0.0, None)])
    centre = (None if not res.success or res.x[2] <= 0.0
              else np.asarray(pts[0] + res.x[0] * e1 + res.x[1] * e2))
    if centre is None or not _sees_every_edge(pts, centre, unit):
        raise ValueError("a cell is not star-shaped: no point sees all of its edges, so it "
                         "cannot be split into elements around one centre node")
    return centre


def split_polygons(nodes: FloatArray, elements: Sequence[Sequence[int]]
                   ) -> tuple[FloatArray, IntArray, IntArray]:
    """Quads (and triangles for odd shared-edge cells) from a mixed shell mesh.

    Returns ``(nodes, quads, parent)``. ``quads`` is ``(E, 4)`` with a negative
    fourth index on a triangle. ``parent[e]`` is the input element the child
    came from. Existing quad and triangle connectivity is kept; a new node is
    the cell centre (:func:`cell_centre`), or the midpoint of an edge used by only
    one element.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    use: dict[tuple[int, int], int] = {}
    for elem in elements:
        ring = tuple(int(k) for k in elem)
        for a, b in zip(ring, (*ring[1:], ring[0]), strict=True):
            key = (a, b) if a < b else (b, a)
            use[key] = use.get(key, 0) + 1

    extra: list[FloatArray] = []
    quads: list[tuple[int, int, int, int]] = []
    parent: list[int] = []

    def add_node(p: FloatArray) -> int:
        extra.append(np.asarray(p, dtype=np.float64))
        return int(nodes.shape[0] + len(extra) - 1)

    def emit(face: tuple[int, int, int, int], src: int) -> None:
        quads.append(face)
        parent.append(src)

    def coord(k: int) -> FloatArray:
        if k < nodes.shape[0]:
            return cast(FloatArray, nodes[k])
        return extra[k - int(nodes.shape[0])]

    for src, elem in enumerate(elements):
        e = [int(k) for k in elem]
        if len(e) < 3:
            raise ValueError(f"element {src} has {len(e)} nodes")
        if len(e) == 3:
            emit((e[0], e[1], e[2], _TRI), src)
            continue
        if len(e) == 4:
            _emit_quad(coord, e[0], e[1], e[2], e[3], src, emit)
            continue
        n = len(e)
        area = _area_normal(nodes[e])
        cell_normal = area / np.linalg.norm(area)
        c = add_node(cell_centre(nodes[e]))
        mids: list[int | None] = []
        for i in range(n):
            a, b = e[i], e[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            if use[key] == 1:
                mids.append(add_node(0.5 * (nodes[a] + nodes[b])))
            else:
                mids.append(None)
        _emit_cell(coord, e, mids, c, src, emit, cell_normal)

    out_nodes = nodes if not extra else np.vstack([nodes, np.stack(extra)])
    faces = np.asarray(quads, dtype=np.int32).reshape(-1, 4)
    return out_nodes, faces, np.asarray(parent, dtype=np.int32)


def _straight(coord: Callable[[int], FloatArray], a: int, b: int, d: int) -> bool:
    """True when ``b`` lies on the segment ``a``–``d`` (a shared edge with a node on it)."""
    pa, pb, pd = coord(a), coord(b), coord(d)
    span = max(float(np.linalg.norm(pb - pa)), float(np.linalg.norm(pd - pa)), 1e-30)
    return float(np.linalg.norm(np.cross(pb - pa, pd - pa))) <= 1e-8 * span


def _gauss_min(p: FloatArray, normal: FloatArray) -> float:
    """Smallest bilinear jacobian of a quad at the 2×2 Gauss points, along ``normal``."""
    g = 1.0 / np.sqrt(3.0)
    worst = float("inf")
    for xi in (-g, g):
        for eta in (-g, g):
            d_xi = 0.25 * np.array([-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)])
            d_eta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi])
            jac = float(np.cross(d_xi @ p, d_eta @ p) @ normal)
            worst = min(worst, jac)
    return worst


def _emit_quad(coord: Callable[[int], FloatArray], a: int, b: int, d: int, c: int,
               src: int, emit: _Emit, normal: FloatArray | None = None) -> None:
    """``(a, b, d, c)`` when that quad is convex; otherwise two triangles inside it.

    ``normal`` is the cell's normal when the quad is cut from a cell (the children
    must wind as the cell does); an input quad is measured on its own. A concave
    quad has a negative jacobian at a Gauss point, which the solver rejects, so it
    is split on its one inside diagonal: the one through its reflex corner. A quad
    that crosses itself, or one wound against its cell, is not a piece of the cell
    and raises.
    """
    p = np.vstack([coord(a), coord(b), coord(d), coord(c)])
    own = np.cross(p[2] - p[0], p[3] - p[1])
    if normal is None:
        if float(np.linalg.norm(own)) < 1e-14:
            raise ValueError(f"element {src}: a quad with no area")
        normal = own / np.linalg.norm(own)

    def signed(i: int, j: int, k: int) -> float:
        return float(np.cross(p[j] - p[i], p[k] - p[i]) @ normal)

    ids = (a, b, d, c)
    turns = [signed((i - 1) % 4, i, (i + 1) % 4) for i in range(4)]
    if all(t > 0.0 for t in turns) and _gauss_min(p, normal) > 0.0:
        emit((a, b, d, c), src)
        return
    reflex = [i for i, t in enumerate(turns) if t <= 0.0]
    if len(reflex) == 1:
        r = reflex[0]
        pairs = ((r, (r + 1) % 4, (r + 2) % 4), ((r + 2) % 4, (r + 3) % 4, r))
    elif not reflex:
        # convex but its bilinear map folds (a quad far from planar): either diagonal
        # lies inside; take the shorter one
        short_13 = (np.linalg.norm(p[3] - p[1]) <= np.linalg.norm(p[2] - p[0]))
        pairs = ((0, 1, 3), (1, 2, 3)) if short_13 else ((0, 1, 2), (0, 2, 3))
    else:
        raise ValueError(f"element {src}: the quad {ids} crosses itself or is wound "
                         "against its cell")
    for i, j, k in pairs:
        area = signed(i, j, k)
        if area <= 0.0:
            raise ValueError(f"element {src}: a split triangle {(ids[i], ids[j], ids[k])} "
                             "lies outside its cell")
        emit((ids[i], ids[j], ids[k], _TRI), src)


def _emit_cell(coord: Callable[[int], FloatArray], verts: list[int], mids: list[int | None],
               centroid: int, src: int, emit: _Emit, normal: FloatArray) -> None:
    n = len(verts)

    def tri(i: int, j: int, k: int) -> None:
        pi, pj, pk = coord(i), coord(j), coord(k)
        if float(np.cross(pj - pi, pk - pi) @ normal) <= 0.0:
            raise ValueError(f"element {src}: a split triangle {(i, j, k)} lies outside "
                             "its cell")
        emit((i, j, k, _TRI), src)

    # rotate so a midpoint edge, if any, is first: a shared-edge run then does not wrap
    if any(m is not None for m in mids):
        k = next(i for i, m in enumerate(mids) if m is not None)
        verts = verts[k:] + verts[:k]
        mids = mids[k:] + mids[:k]
    i = 0
    while i < n:
        mid = mids[i]
        if mid is not None:
            prev = mids[(i - 1) % n]
            if prev is not None:
                # one quad per vertex: previous midpoint, vertex, next midpoint, centroid
                _emit_quad(coord, prev, verts[i], mid, centroid, src, emit, normal)
            else:
                # the midpoint is the only node between two vertices, so it cannot
                # be a quad corner on that straight side
                nxt = verts[(i + 1) % n]
                tri(verts[i], mid, centroid)
                tri(mid, nxt, centroid)
            i += 1
            continue
        j = i
        while j < n and mids[j] is None:
            j += 1
        run = j - i
        p = 0
        while p + 1 < run:
            a = verts[(i + p) % n]
            b = verts[(i + p + 1) % n]
            d = verts[(i + p + 2) % n]
            # three boundary nodes on a straight shared edge are not a quad:
            # the middle node sits on the opposite side and the jacobian vanishes
            if _straight(coord, a, b, d):
                tri(a, b, centroid)
                tri(b, d, centroid)
            else:
                _emit_quad(coord, a, b, d, centroid, src, emit, normal)
            p += 2
        if p < run:
            a = verts[(i + p) % n]
            b = verts[(i + p + 1) % n]
            tri(a, b, centroid)
        i = j
