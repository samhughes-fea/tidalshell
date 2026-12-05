"""Implicit leaves.

All 2-D profiles live in the section plane (x, y); their dimensions may vary with z through
:class:`~tidalshell.core.laws.ZLaw` objects. The explicit OML enters through
:class:`PolygonSDF` / :class:`LoftedPolygonSDF`, which are BVH accelerated.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Protocol

import numpy as np

from ..core.laws import ZLaw, as_law
from ..core.types import NO_FEATURE, FieldSample, FloatArray
from .base import EvalCache, LeafNode, SDFNode
from .bvh import SegmentBVH
from .paths import SweepPath


def _box(px: FloatArray, py: FloatArray, hx: FloatArray, hy: FloatArray) -> FloatArray:
    """Exact SDF of an origin-centred rectangle with half extents (hx, hy)."""
    qx = np.abs(px) - hx
    qy = np.abs(py) - hy
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside


class PolygonSDF(LeafNode):
    """Exact signed distance to a fixed closed polygon (z ignored)."""

    def __init__(self, polygon: FloatArray, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.bvh = SegmentBVH(polygon)

    @property
    def polygon(self) -> FloatArray:
        return self.bvh.vertices

    def _phi(self, points: FloatArray) -> FloatArray:
        return self.bvh.signed_distance(points)


class SectionPolygonProvider(Protocol):
    """Source of the outer-mould-line polygon at a station."""

    def section_polygon(self, z: float) -> FloatArray: ...


class LoftedPolygonSDF(LeafNode):
    """OML as a function of z: the exact polygon SDF of the section at each point's z.

    Points are grouped by distinct z and each group is evaluated against that station's own
    polygon. No interpolation between sections is done: interpolated distances are not
    distances, and between twisted sections they misplace the thin trailing edge by far more
    than the wall thickness.

    Sections are cached per z; a section's BVH is only built once a batch of at least
    ``tree_min`` points falls on it. Scattered points (every node of an unstructured band at
    its own z) are answered by a compiled all-segment scan instead, which avoids a tree build
    per point. A batch never evicts the sections it uses itself: with more distinct z than
    the cache holds, the surplus is built and dropped, so a repeated batch (a ray march
    stepping the same planes) finds the rest cached; least-recently-used eviction would
    evict each section just before the next sweep needs it and keep none.
    """

    def __init__(self, provider: SectionPolygonProvider, meta: int = NO_FEATURE,
                 cache_size: int = 16384, tree_min: int = 64) -> None:
        super().__init__(meta)
        self.provider = provider
        self._cache: OrderedDict[float, SegmentBVH] = OrderedDict()
        self._cache_size = cache_size
        self._tree_min = tree_min
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_cache"] = OrderedDict()
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def bvh_at(self, z: float, tree: bool = True, store: bool = True) -> SegmentBVH:
        key = round(float(z), 9)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
        if hit is not None:
            if tree:
                hit.ensure_tree()
            return hit
        bvh = SegmentBVH(self.provider.section_polygon(key), build=tree)
        if store:
            with self._lock:
                self._cache[key] = bvh
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return bvh

    def _phi(self, points: FloatArray) -> FloatArray:
        if points.shape[0] == 0:
            return np.zeros(0)
        z = np.round(points[:, 2], 9)
        order = np.argsort(z, kind="stable")
        zs = z[order]
        cuts = np.nonzero(np.diff(zs))[0] + 1
        groups = np.split(order, cuts)
        keys = [float(z[g[0]]) for g in groups]
        with self._lock:
            present = [k for k in keys if k in self._cache]
            for k in present:
                self._cache.move_to_end(k)
        room = self._cache_size - len(present)
        out = np.empty(points.shape[0])
        for group, key in zip(groups, keys, strict=True):
            new = key not in self._cache
            bvh = self.bvh_at(key, tree=group.size >= self._tree_min, store=room > 0)
            room -= new
            out[group] = bvh.signed_distance(points[group])
        return out


class OffsetSDF(SDFNode):
    """Offset of a base field by a spanwise distance law: ``phi = base - d(z)``.

    Positive ``d`` grows the region; negative shrinks it (an inner mould line).
    """

    def __init__(self, base: SDFNode, distance: float | ZLaw) -> None:
        self.base = base
        self.distance = as_law(distance)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.base,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.base.evaluate(points, cache)
        return FieldSample(s.phi - self.distance(points[:, 2]), s.meta)


class BoxSDF(LeafNode):
    """Exact SDF of a rotated rectangle in the section plane."""

    def __init__(self, center: tuple[float, float], half: tuple[float, float],
                 angle: float = 0.0, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.center = np.asarray(center, dtype=np.float64)
        self.half = np.asarray(half, dtype=np.float64)
        self.angle = float(angle)

    def _phi(self, points: FloatArray) -> FloatArray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        dx = points[:, 0] - self.center[0]
        dy = points[:, 1] - self.center[1]
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        n = points.shape[0]
        return _box(lx, ly, np.full(n, self.half[0]), np.full(n, self.half[1]))


class HalfSpaceSDF(LeafNode):
    """``n . p - offset(z)`` with unit normal at ``normal_angle`` (radians from +x)."""

    def __init__(self, offset: float | ZLaw, normal_angle: float = 0.0,
                 meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.offset = as_law(offset)
        self.normal = np.array([np.cos(normal_angle), np.sin(normal_angle)])

    def _phi(self, points: FloatArray) -> FloatArray:
        return points[:, :2] @ self.normal - self.offset(points[:, 2])


class SlabSDF(LeafNode):
    """Infinite slab ``|n . p - offset(z)| - half_thickness(z)``."""

    def __init__(self, offset: float | ZLaw, half_thickness: float | ZLaw,
                 normal_angle: float = 0.0, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.offset = as_law(offset)
        self.half_thickness = as_law(half_thickness)
        self.normal = np.array([np.cos(normal_angle), np.sin(normal_angle)])
        self.normal_angle = float(normal_angle)

    def mid_plane(self, meta: int | None = None) -> HalfSpaceSDF:
        """The slab's mid-surface as a signed plane field."""
        return HalfSpaceSDF(self.offset, self.normal_angle, self.meta_id if meta is None else meta)

    def _phi(self, points: FloatArray) -> FloatArray:
        z = points[:, 2]
        return np.abs(points[:, :2] @ self.normal - self.offset(z)) - self.half_thickness(z)


class SpanwiseSlabSDF(LeafNode):
    """Slab normal to the span: ``|z - z0| - half_thickness`` (ribs, bulkheads)."""

    def __init__(self, z0: float, half_thickness: float, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.z0 = float(z0)
        self.half_thickness = float(half_thickness)

    def _phi(self, points: FloatArray) -> FloatArray:
        return np.abs(points[:, 2] - self.z0) - self.half_thickness


class CapsuleSDF(LeafNode):
    """Segment ``a``–``b`` inflated by ``radius`` (all may vary with z)."""

    def __init__(self, ax: float | ZLaw, ay: float | ZLaw, bx: float | ZLaw, by: float | ZLaw,
                 radius: float | ZLaw, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.ax, self.ay = as_law(ax), as_law(ay)
        self.bx, self.by = as_law(bx), as_law(by)
        self.radius = as_law(radius)

    def _phi(self, points: FloatArray) -> FloatArray:
        z = points[:, 2]
        ax, ay, bx, by = self.ax(z), self.ay(z), self.bx(z), self.by(z)
        ex, ey = bx - ax, by - ay
        px, py = points[:, 0] - ax, points[:, 1] - ay
        t = np.clip((px * ex + py * ey) / np.maximum(ex * ex + ey * ey, 1e-300), 0.0, 1.0)
        return np.hypot(px - t * ex, py - t * ey) - self.radius(z)


class SweptProfileSDF(LeafNode):
    """A rectangular profile swept along a path.

    In the path's local frame the rectangle is centred at ``(center_x(z), center_y(z))`` with
    full extents ``width(z)`` x ``height(z)``. Used for spar caps and local reinforcements.
    """

    def __init__(self, path: SweepPath, center_x: float | ZLaw, center_y: float | ZLaw,
                 width: float | ZLaw, height: float | ZLaw, meta: int = NO_FEATURE) -> None:
        super().__init__(meta)
        self.path = path
        self.center_x = as_law(center_x)
        self.center_y = as_law(center_y)
        self.width = as_law(width)
        self.height = as_law(height)

    def _phi(self, points: FloatArray) -> FloatArray:
        local = self.path.to_local(points)
        z = points[:, 2]
        return _box(local[:, 0] - self.center_x(z), local[:, 1] - self.center_y(z),
                    0.5 * self.width(z), 0.5 * self.height(z))
