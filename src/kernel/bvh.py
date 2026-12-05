"""Segment AABB bounding-volume hierarchy for exact polygon signed distance.

The tree is built with vectorised median splits in NumPy and queried by a numba-compiled,
GIL-free traversal. The sign uses angle-weighted pseudo-normals (segment normals for interior
closest points, vertex normals at shared vertices), which is exact for simple closed polygons
and needs no separate winding-number pass.
"""

from __future__ import annotations

import numba as nb
import numpy as np

from ..core.types import FloatArray

_LEAF_SIZE = 4
#: smaller query batches run on one thread: starting the parallel region costs ~0.1 s (OpenMP
#: on Windows), the work of ~8000 points; station extraction makes thousands of small queries
PARALLEL_MIN_POINTS = 8192


class SegmentBVH:
    """Spatial index over the edges of one closed polygon.

    ``build=False`` defers the tree: queries then scan every segment in compiled code, which
    is cheaper than building a tree for a handful of points (e.g. Newton projections whose
    points all lie at different z). :meth:`ensure_tree` builds it on demand.
    """

    def __init__(self, polygon: FloatArray, build: bool = True) -> None:
        verts = _clean_polygon(np.asarray(polygon, dtype=np.float64))
        if verts.shape[0] < 3:
            raise ValueError("polygon needs at least three distinct vertices")
        self.vertices = verts
        self.a = verts
        self.b = np.roll(verts, -1, axis=0)
        d = self.b - self.a
        length = np.linalg.norm(d, axis=1)
        self.seg_normal = np.column_stack([d[:, 1], -d[:, 0]]) / length[:, None]
        vn = self.seg_normal + np.roll(self.seg_normal, 1, axis=0)  # normal at vertex i
        self.vert_normal = vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]
        self.has_tree = False
        if build:
            self._build()

    def ensure_tree(self) -> None:
        if not self.has_tree:
            self._build()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        n = self.a.shape[0]
        lo = np.minimum(self.a, self.b)
        hi = np.maximum(self.a, self.b)
        centre = 0.5 * (lo + hi)
        order = np.arange(n)
        max_nodes = 2 * n
        node_lo = np.zeros((max_nodes, 2))
        node_hi = np.zeros((max_nodes, 2))
        left = -np.ones(max_nodes, dtype=np.int64)
        right = -np.ones(max_nodes, dtype=np.int64)
        start = np.zeros(max_nodes, dtype=np.int64)
        count = np.zeros(max_nodes, dtype=np.int64)
        stack = [(0, 0, n)]
        n_nodes = 1
        while stack:
            node, s, e = stack.pop()
            idx = order[s:e]
            node_lo[node] = lo[idx].min(axis=0)
            node_hi[node] = hi[idx].max(axis=0)
            if e - s <= _LEAF_SIZE:
                start[node], count[node] = s, e - s
                continue
            axis = int(np.argmax(node_hi[node] - node_lo[node]))
            mid = (e - s) // 2
            part = np.argpartition(centre[idx, axis], mid)
            order[s:e] = idx[part]
            left[node], right[node] = n_nodes, n_nodes + 1
            stack.append((n_nodes, s, s + mid))
            stack.append((n_nodes + 1, s + mid, e))
            n_nodes += 2
        self.node_lo = node_lo[:n_nodes]
        self.node_hi = node_hi[:n_nodes]
        self.left = left[:n_nodes]
        self.right = right[:n_nodes]
        self.start = start[:n_nodes]
        self.count = count[:n_nodes]
        self.order = order
        self.has_tree = True

    # ------------------------------------------------------------------ query
    def signed_distance(self, points: FloatArray) -> FloatArray:
        """Exact signed distance to the polygon boundary (negative inside)."""
        pts = np.ascontiguousarray(points[:, :2], dtype=np.float64)
        if not self.has_tree:
            return _scan(pts, self.a, self.b, self.seg_normal, self.vert_normal)
        threads = nb.get_num_threads()
        if pts.shape[0] < PARALLEL_MIN_POINTS:
            nb.set_num_threads(1)
        try:
            return _query(
                pts, self.a, self.b, self.seg_normal, self.vert_normal, self.node_lo,
                self.node_hi, self.left, self.right, self.start, self.count, self.order,
            )
        finally:
            nb.set_num_threads(threads)

    def brute_force_signed_distance(self, points: FloatArray) -> FloatArray:
        """Reference O(N*M) implementation (used by tests)."""
        p = points[:, None, :2]
        d = self.b - self.a
        t = np.clip(np.einsum("nmk,mk->nm", p - self.a, d) / np.einsum("mk,mk->m", d, d), 0, 1)
        q = self.a + t[..., None] * d
        dist2 = np.einsum("nmk,nmk->nm", p - q, p - q)
        k = np.argmin(dist2, axis=1)
        rows = np.arange(points.shape[0])
        tk = t[rows, k]
        normal = np.where(
            (tk <= 1e-12)[:, None], self.vert_normal[k],
            np.where((tk >= 1 - 1e-12)[:, None], self.vert_normal[(k + 1) % len(self.a)],
                     self.seg_normal[k]),
        )
        sgn = np.sign(np.einsum("nk,nk->n", points[:, :2] - q[rows, k], normal))
        sgn[sgn == 0] = 1.0
        return sgn * np.sqrt(dist2[rows, k])


def polygon_vertices(polygon: FloatArray) -> FloatArray:
    """The distinct vertices of a closed polygon as the index uses them (closing duplicate
    and zero-length edges dropped, counter-clockwise): fewer than three is degenerate."""
    return _clean_polygon(np.asarray(polygon, dtype=np.float64))


def _clean_polygon(verts: FloatArray) -> FloatArray:
    """Drop the closing duplicate and zero-length edges; orient counter-clockwise."""
    if np.allclose(verts[0], verts[-1]):
        verts = verts[:-1]
    seg = np.linalg.norm(np.roll(verts, -1, axis=0) - verts, axis=1)
    verts = verts[seg > 1e-12 * max(1.0, float(np.abs(verts).max()))]
    area = 0.5 * (np.dot(verts[:, 0], np.roll(verts[:, 1], -1))
                  - np.dot(verts[:, 1], np.roll(verts[:, 0], -1)))
    return verts[::-1].copy() if area < 0 else verts.copy()


@nb.njit(cache=True, nogil=True)
def _scan(pts, a, b, seg_normal, vert_normal):  # type: ignore[no-untyped-def]
    """All-segment query (same closest point and sign rule as :func:`_query`)."""
    n = pts.shape[0]
    m = a.shape[0]
    out = np.empty(n)
    for i in range(n):
        px = pts[i, 0]
        py = pts[i, 1]
        best = 1e300
        best_k = 0
        best_t = 0.0
        for k in range(m):
            ex = b[k, 0] - a[k, 0]
            ey = b[k, 1] - a[k, 1]
            t = ((px - a[k, 0]) * ex + (py - a[k, 1]) * ey) / (ex * ex + ey * ey)
            t = min(max(t, 0.0), 1.0)
            qx = a[k, 0] + t * ex - px
            qy = a[k, 1] + t * ey - py
            d2 = qx * qx + qy * qy
            if d2 < best:
                best = d2
                best_k = k
                best_t = t
        out[i] = _signed(px, py, a, b, seg_normal, vert_normal, best, best_k, best_t, m)
    return out


@nb.njit(cache=True, nogil=True)
def _signed(px, py, a, b, seg_normal, vert_normal, best, k, t, m):  # type: ignore[no-untyped-def]
    if t <= 1e-12:
        nx = vert_normal[k, 0]
        ny = vert_normal[k, 1]
    elif t >= 1.0 - 1e-12:
        kk = (k + 1) % m
        nx = vert_normal[kk, 0]
        ny = vert_normal[kk, 1]
    else:
        nx = seg_normal[k, 0]
        ny = seg_normal[k, 1]
    qx = a[k, 0] + t * (b[k, 0] - a[k, 0])
    qy = a[k, 1] + t * (b[k, 1] - a[k, 1])
    s = (px - qx) * nx + (py - qy) * ny
    dist = np.sqrt(best)
    return -dist if s < 0.0 else dist


@nb.njit(cache=True, nogil=True, parallel=True)
def _query(pts, a, b, seg_normal, vert_normal, node_lo, node_hi,  # type: ignore[no-untyped-def]
           left, right, start, count, order):
    n = pts.shape[0]
    m = a.shape[0]
    out = np.empty(n)
    for i in nb.prange(n):
        px = pts[i, 0]
        py = pts[i, 1]
        best = 1e300
        best_k = 0
        best_t = 0.0
        stack = np.empty(64, dtype=np.int64)
        sp = 0
        stack[sp] = 0
        sp += 1
        while sp > 0:
            sp -= 1
            node = stack[sp]
            dx = max(node_lo[node, 0] - px, 0.0, px - node_hi[node, 0])
            dy = max(node_lo[node, 1] - py, 0.0, py - node_hi[node, 1])
            if dx * dx + dy * dy >= best:
                continue
            if left[node] < 0:
                for j in range(start[node], start[node] + count[node]):
                    k = order[j]
                    ex = b[k, 0] - a[k, 0]
                    ey = b[k, 1] - a[k, 1]
                    t = ((px - a[k, 0]) * ex + (py - a[k, 1]) * ey) / (ex * ex + ey * ey)
                    t = min(max(t, 0.0), 1.0)
                    qx = a[k, 0] + t * ex - px
                    qy = a[k, 1] + t * ey - py
                    d2 = qx * qx + qy * qy
                    if d2 < best:
                        best = d2
                        best_k = k
                        best_t = t
            else:
                stack[sp] = left[node]
                stack[sp + 1] = right[node]
                sp += 2
        out[i] = _signed(px, py, a, b, seg_normal, vert_normal, best, best_k, best_t, m)
    return out
