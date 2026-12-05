"""Arc coordinates on the outer mould line and fields defined by them.

windIO places every layer edge and web attachment at a non-dimensional arc position ``u`` of
the section's outer mould line: 0 at the trailing edge, along the suction side to the leading
edge (0.5 nominally) and back along the pressure side to 1. This module maps blade-frame
points to ``u`` (closest point on that station's OML loop) and back, and defines:

* :class:`ArcBandSDF` — a band ``u0(z) <= u <= u1(z)`` as an in-surface distance field
  (metres along the surface, negative inside): footprints and ply-ramp depths of layers;
* :class:`TwoPointLineSDF` — the signed distance to the line through the OML points at two
  arc positions in each section plane: a web's mid-surface between its shell attachments.

The loop is the section polygon in this package's order (trailing edge, suction side,
leading edge, pressure side); its closing segment (a blunt trailing edge) is not part of
the arc, matching windIO's surface arc from trailing-edge corner to trailing-edge corner.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numba as nb
import numpy as np

from ..core.laws import ZLaw
from ..core.types import NO_FEATURE, FloatArray
from ..kernel.base import LeafNode


@dataclass(frozen=True)
class Loop:
    """A section's OML as an open polyline TE (suction) -> LE -> TE (pressure), with the
    split at the leading edge and the camber line that decides a point's side."""

    points: FloatArray  # (n, 2)
    cum: FloatArray  # (n,) arc length at each vertex
    length: float
    le: int  # vertex index of the leading edge
    origin: FloatArray  # trailing-edge midpoint
    axis: FloatArray  # unit chord direction (TE -> LE)
    camber_c: FloatArray  # chord coordinates of the camber samples
    camber_n: FloatArray  # normal coordinate of the camber line there
    upper_sign: float  # sign of (n - camber) on the suction side

    @classmethod
    def of(cls, polygon: FloatArray, le_u: float | None = None) -> Loop:
        """``le_u``: the leading edge's arc fraction when the body defines it (a file's LE
        anchor); the sides split there, so points off the OML (a mid-surface wall) map to
        the same leading edge as the body's key point. Else the point furthest from the
        trailing-edge midpoint."""
        p = np.asarray(polygon, dtype=np.float64)
        if np.allclose(p[0], p[-1]):
            p = p[:-1]
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        origin = 0.5 * (p[0] + p[-1])
        if le_u is None:
            le = int(np.argmax(np.linalg.norm(p - origin, axis=1)))
        else:  # insert the exact leading-edge point (unless a vertex is already there)
            s_le = float(np.clip(le_u, 0.0, 1.0)) * float(cum[-1])
            k = int(np.searchsorted(cum, s_le))
            if k < len(cum) and abs(cum[k] - s_le) <= 1e-9 * cum[-1]:
                le = k
            elif k > 0 and abs(cum[k - 1] - s_le) <= 1e-9 * cum[-1]:
                le = k - 1
            else:
                xy = np.array([np.interp(s_le, cum, p[:, 0]), np.interp(s_le, cum, p[:, 1])])
                p = np.insert(p, k, xy, axis=0)
                cum = np.insert(cum, k, s_le)
                le = k
        axis = (p[le] - origin) / max(float(np.linalg.norm(p[le] - origin)), 1e-300)
        normal = np.array([-axis[1], axis[0]])
        c = (p - origin) @ axis
        n = (p - origin) @ normal
        grid = np.linspace(0.0, float(c[le]), 129)

        def side(cs: FloatArray, ns: FloatArray) -> FloatArray:
            order = np.argsort(cs, kind="stable")
            return np.interp(grid, cs[order], ns[order])

        nu, nl = side(c[: le + 1], n[: le + 1]), side(c[le:], n[le:])
        camber = 0.5 * (nu + nl)
        sign = 1.0 if float(np.mean(nu - nl)) >= 0.0 else -1.0
        return cls(p, cum, float(cum[-1]), le, origin, axis, grid, camber, sign)

    def upper(self, xy: FloatArray) -> FloatArray:
        """True where the points lie on the suction side of the camber line."""
        normal = np.array([-self.axis[1], self.axis[0]])
        c = (xy - self.origin) @ self.axis
        n = (xy - self.origin) @ normal
        return np.asarray(self.upper_sign * (n - np.interp(c, self.camber_c, self.camber_n))
                          >= 0.0)

    def point(self, u: FloatArray) -> FloatArray:
        s = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) * self.length
        x = np.interp(s, self.cum, self.points[:, 0])
        y = np.interp(s, self.cum, self.points[:, 1])
        return np.column_stack([x, y])


@nb.njit(cache=True, nogil=True)
def _closest(pts: FloatArray, a: FloatArray, b: FloatArray, cum: FloatArray
             ) -> tuple[FloatArray, FloatArray]:
    n, m = pts.shape[0], a.shape[0]
    s_out = np.empty(n)
    d_out = np.empty(n)
    for i in range(n):
        best = 1e300
        sbest = 0.0
        px, py = pts[i, 0], pts[i, 1]
        for k in range(m):
            dx, dy = b[k, 0] - a[k, 0], b[k, 1] - a[k, 1]
            ll = dx * dx + dy * dy
            t = 0.0
            if ll > 0.0:
                t = ((px - a[k, 0]) * dx + (py - a[k, 1]) * dy) / ll
                t = min(max(t, 0.0), 1.0)
            qx, qy = a[k, 0] + t * dx, a[k, 1] + t * dy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 < best:
                best = d2
                sbest = cum[k] + t * np.sqrt(ll)
        s_out[i] = sbest
        d_out[i] = np.sqrt(best)
    return s_out, d_out


class ArcProjector:
    """Arc coordinates of points on (or near) the OML, per station (cached)."""

    #: perimeter fraction around the leading edge where the closest point decides the side
    LE_ZONE = 0.05

    def __init__(self, section_polygon: Callable[[float], FloatArray],
                 cache_size: int = 4096, le_arc: ZLaw | None = None) -> None:
        """``le_arc``: the body's leading-edge arc fraction along z (a file's LE anchor),
        where each section splits into its suction and pressure sides."""
        self.section_polygon = section_polygon
        self.le_arc = le_arc
        self._cache: OrderedDict[float, Loop] = OrderedDict()
        self._size = cache_size
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_cache"] = OrderedDict()
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def loop(self, z: float) -> Loop:
        key = round(float(z), 9)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        le_u = None if self.le_arc is None else float(self.le_arc.scalar(key))
        lp = Loop.of(self.section_polygon(key), le_u)
        with self._lock:
            self._cache[key] = lp
            while len(self._cache) > self._size:
                self._cache.popitem(last=False)
        return lp

    def arc(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """(u, perimeter) of each point: non-dimensional arc of its closest OML point on its
        own side of the camber line. Closest-point projection over the whole loop is
        ambiguous inside thin sections (near the trailing edge a wall point can be closer to
        the opposite skin), so each point is projected onto its own side only. Near the
        leading edge (within ``LE_ZONE`` of the perimeter of it), where a section is never
        thin, the whole loop's closest point decides instead: the camber line's extension
        is not the surface normal at the leading edge, and would put a point inside the
        wall (a mid-surface wall) on the other side of it than its own normal does."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        u = np.empty(pts.shape[0])
        per = np.empty(pts.shape[0])
        z = np.round(pts[:, 2], 9)
        order = np.argsort(z, kind="stable")
        cuts = np.nonzero(np.diff(z[order]))[0] + 1
        for group in np.split(order, cuts):
            if not group.size:
                continue
            lp = self.loop(float(z[group[0]]))
            xy = np.ascontiguousarray(pts[group, :2])
            up = lp.upper(xy)
            s = np.empty(group.size)
            for mask, lo, hi in ((up, 0, lp.le), (~up, lp.le, lp.points.shape[0] - 1)):
                if not mask.any():
                    continue
                a = np.ascontiguousarray(lp.points[lo:hi])
                b = np.ascontiguousarray(lp.points[lo + 1:hi + 1])
                s[mask], _ = _closest(np.ascontiguousarray(xy[mask]), a, b,
                                      np.ascontiguousarray(lp.cum[lo:hi]))
            near = np.linalg.norm(xy - lp.points[lp.le], axis=1) < self.LE_ZONE * lp.length
            if near.any():
                a = np.ascontiguousarray(lp.points[:-1])
                b = np.ascontiguousarray(lp.points[1:])
                s[near], _ = _closest(np.ascontiguousarray(xy[near]), a, b,
                                      np.ascontiguousarray(lp.cum[:-1]))
            u[group] = s / lp.length
            per[group] = lp.length
        return u, per

    def point(self, z: float, u: float | FloatArray) -> FloatArray:
        return self.loop(z).point(np.atleast_1d(u))


class ArcBandSDF(LeafNode):
    """In-surface distance to the band ``start(z) <= u <= end(z)`` (metres along the arc,
    negative inside). Bands touching the trailing edge (start 0 or end 1) have no edge
    there: the arc's ends are the same physical edge, closed by the loop. With ``wrap`` the
    band runs from ``start`` through the trailing edge (u = 1 = 0) to ``end``."""

    def __init__(self, projector: ArcProjector, start: ZLaw, end: ZLaw,
                 meta: int = NO_FEATURE, wrap: bool = False) -> None:
        super().__init__(meta)
        self.projector = projector
        self.start = start
        self.end = end
        self.wrap = wrap

    def _phi(self, points: FloatArray) -> FloatArray:
        if points.shape[0] == 0:
            return np.zeros(0)
        u, per = self.projector.arc(points)
        u0 = self.start(points[:, 2])
        u1 = self.end(points[:, 2])
        if self.wrap:
            rel = np.mod(u - u0, 1.0)
            width = np.mod(u1 - u0, 1.0)
            inside = np.where(rel <= width, np.minimum(rel, width - rel),
                              -np.minimum(rel - width, 1.0 - rel))
            return np.asarray(-inside * per)
        d0 = np.where(u0 <= 1e-9, np.inf, u - u0)
        d1 = np.where(u1 >= 1.0 - 1e-9, np.inf, u1 - u)
        inside = np.minimum(d0, d1)
        inside = np.where(np.isfinite(inside), inside, 0.5)
        return np.asarray(-inside * per)


class TwoPointLineSDF(LeafNode):
    """Signed distance (in the section plane) to the line through the OML points at arc
    positions ``a(z)`` and ``b(z)``; positive on the trailing-edge side of the line."""

    def __init__(self, projector: ArcProjector, a: ZLaw, b: ZLaw, meta: int = NO_FEATURE
                 ) -> None:
        super().__init__(meta)
        self.projector = projector
        self.a = a
        self.b = b

    def _line(self, z: float) -> tuple[FloatArray, FloatArray]:
        lp = self.projector.loop(z)
        p = lp.point(np.array([float(self.a.scalar(z)), float(self.b.scalar(z))]))
        d = p[1] - p[0]
        n = np.array([d[1], -d[0]]) / max(float(np.hypot(*d)), 1e-300)
        te = 0.5 * (lp.points[0] + lp.points[-1])
        if float(np.dot(te - p[0], n)) < 0.0:
            n = -n
        return p[0], n

    def _phi(self, points: FloatArray) -> FloatArray:
        out = np.empty(points.shape[0])
        z = np.round(points[:, 2], 9)
        order = np.argsort(z, kind="stable")
        cuts = np.nonzero(np.diff(z[order]))[0] + 1
        for group in np.split(order, cuts):
            if not group.size:
                continue
            p0, n = self._line(float(z[group[0]]))
            out[group] = (points[group, :2] - p0) @ n
        return out


class MidSurfaceLineSDF(TwoPointLineSDF):
    """Like :class:`TwoPointLineSDF`, but the line passes through the wall's reference
    surface at the two arc positions: each OML point moved inwards along the surface normal
    by ``depth`` times the local wall thickness (the reference surface is the OML offset by
    that fraction of the laminate thickness: 0.5 the mid-surface, 0 the OML). A member
    attached this way meets the wall exactly at those arcs."""

    def __init__(self, projector: ArcProjector, a: ZLaw, b: ZLaw,
                 thickness: Callable[[FloatArray], FloatArray], meta: int = NO_FEATURE,
                 depth: float = 0.5) -> None:
        super().__init__(projector, a, b, meta)
        self.thickness = thickness
        self.depth = depth

    def _line(self, z: float) -> tuple[FloatArray, FloatArray]:
        lp = self.projector.loop(z)
        u = np.array([float(self.a.scalar(z)), float(self.b.scalar(z))])
        p = lp.point(u)
        du = 1e-4
        tangent = lp.point(np.clip(u + du, 0.0, 1.0)) - lp.point(np.clip(u - du, 0.0, 1.0))
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        # inwards: towards the other attachment point
        for k, other in ((0, 1), (1, 0)):
            if float(np.dot(normal[k], p[other] - p[k])) < 0.0:
                normal[k] = -normal[k]
        t = np.asarray(self.thickness(np.column_stack([p, np.full(2, z)])), dtype=np.float64)
        q = p + self.depth * t[:, None] * normal
        d = q[1] - q[0]
        n = np.array([d[1], -d[0]]) / max(float(np.hypot(*d)), 1e-300)
        te = 0.5 * (lp.points[0] + lp.points[-1])
        if float(np.dot(te - q[0], n)) < 0.0:
            n = -n
        return q[0], n
