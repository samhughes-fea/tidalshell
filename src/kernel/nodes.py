"""Combinators. Each selects ``meta`` with the same comparison that selects ``phi``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.types import AnyArray, FieldSample, FloatArray
from .base import EvalCache, SDFNode
from .paths import SweepPath


class _NaryNode(SDFNode):
    def __init__(self, *nodes: SDFNode) -> None:
        if not nodes:
            raise ValueError(f"{type(self).__name__} needs at least one child")
        self.nodes: tuple[SDFNode, ...] = tuple(nodes)

    def children(self) -> tuple[SDFNode, ...]:
        return self.nodes

    def _stack(self, points: FloatArray, cache: EvalCache) -> tuple[FloatArray, AnyArray]:
        samples = [n.evaluate(points, cache) for n in self.nodes]
        return np.stack([s.phi for s in samples]), np.stack([s.meta for s in samples])


class MinNode(_NaryNode):
    """Union: ``min`` of children; meta of the minimising child."""

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        phi, meta = self._stack(points, cache)
        k = np.argmin(phi, axis=0)
        cols = np.arange(phi.shape[1])
        return FieldSample(phi[k, cols], meta[k, cols].astype(np.int32))


class MaxNode(_NaryNode):
    """Intersection: ``max`` of children.

    Meta comes from the maximising child, or always from child ``meta_from`` when given
    (so clipping volumes do not overwrite the structural metadata).
    """

    def __init__(self, *nodes: SDFNode, meta_from: int | None = None) -> None:
        super().__init__(*nodes)
        self.meta_from = meta_from

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        phi, meta = self._stack(points, cache)
        cols = np.arange(phi.shape[1])
        out = phi.max(axis=0)
        if self.meta_from is not None:
            return FieldSample(out, meta[self.meta_from].astype(np.int32))
        k = np.argmax(phi, axis=0)
        return FieldSample(out, meta[k, cols].astype(np.int32))


class ComplementNode(SDFNode):
    """``-phi`` (inside and outside swapped); meta unchanged."""

    def __init__(self, node: SDFNode) -> None:
        self.node = node

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.node.evaluate(points, cache)
        return FieldSample(-s.phi, s.meta)


class AbsNode(SDFNode):
    """Unsigned distance ``|phi|`` (turns a surface field into a thin shell); meta unchanged."""

    def __init__(self, node: SDFNode) -> None:
        self.node = node

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.node.evaluate(points, cache)
        return FieldSample(np.abs(s.phi), s.meta)


class TagNode(SDFNode):
    """Stamp a constant feature id onto a child's samples (phi unchanged)."""

    def __init__(self, node: SDFNode, meta: int) -> None:
        self.node = node
        self.meta_id = int(meta)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.node.evaluate(points, cache)
        return FieldSample(s.phi, np.full(s.phi.shape, self.meta_id, dtype=np.int32))


class SubNode(SDFNode):
    """Difference ``a \\ b = max(a, -b)``; meta from ``a``."""

    def __init__(self, a: SDFNode, b: SDFNode) -> None:
        self.a = a
        self.b = b

    def children(self) -> tuple[SDFNode, ...]:
        return (self.a, self.b)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        sa = self.a.evaluate(points, cache)
        sb = self.b.evaluate(points, cache)
        return FieldSample(np.maximum(sa.phi, -sb.phi), sa.meta)


def smin(a: FloatArray, b: FloatArray, k: float) -> FloatArray:
    """Polynomial smooth minimum with blend radius ``k`` (exact min when k == 0)."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


class SMinNode(SDFNode):
    """Smooth union (fillets, ply-drop tapers); meta of the smaller child."""

    def __init__(self, a: SDFNode, b: SDFNode, k: float) -> None:
        self.a, self.b, self.k = a, b, float(k)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.a, self.b)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        sa = self.a.evaluate(points, cache)
        sb = self.b.evaluate(points, cache)
        meta = np.where(sa.phi <= sb.phi, sa.meta, sb.meta).astype(np.int32)
        return FieldSample(smin(sa.phi, sb.phi, self.k), meta)


class SMaxNode(SDFNode):
    """Smooth intersection; meta of the larger child."""

    def __init__(self, a: SDFNode, b: SDFNode, k: float) -> None:
        self.a, self.b, self.k = a, b, float(k)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.a, self.b)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        sa = self.a.evaluate(points, cache)
        sb = self.b.evaluate(points, cache)
        meta = np.where(sa.phi >= sb.phi, sa.meta, sb.meta).astype(np.int32)
        return FieldSample(-smin(-sa.phi, -sb.phi, self.k), meta)


class OffsetNode(SDFNode):
    """Constant offset ``phi - d`` (d > 0 grows the region)."""

    def __init__(self, node: SDFNode, distance: float) -> None:
        self.node = node
        self.distance = float(distance)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.node.evaluate(points, cache)
        return FieldSample(s.phi - self.distance, s.meta)


class SweepNode(SDFNode):
    """Evaluate a child defined in a local section frame that moves along ``path``.

    The transform is rigid, so distances are preserved. The child is evaluated on transformed
    points with its own cache (shared nodes inside a sweep are still memoised).
    """

    def __init__(self, node: SDFNode, path: SweepPath) -> None:
        self.node = node
        self.path = path

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        return self.node.evaluate(self.path.to_local(points))


class PriorityUnionNode(SDFNode):
    """Union whose metadata is the highest-priority child containing the point.

    ``phi`` is the plain union (min). Where no child contains the point, meta is that of the
    nearest child, so metadata is defined everywhere.
    """

    def __init__(self, nodes: Sequence[SDFNode], priorities: Sequence[int]) -> None:
        if len(nodes) != len(priorities) or not nodes:
            raise ValueError("nodes and priorities must be non-empty and of equal length")
        self.nodes = tuple(nodes)
        self.priorities = np.asarray(priorities, dtype=np.int64)

    def children(self) -> tuple[SDFNode, ...]:
        return self.nodes

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        samples = [n.evaluate(points, cache) for n in self.nodes]
        phi = np.stack([s.phi for s in samples])
        meta = np.stack([s.meta for s in samples])
        cols = np.arange(phi.shape[1])
        inside = phi < 0.0
        score = np.where(inside, self.priorities[:, None], np.iinfo(np.int64).min)
        best = np.argmax(score, axis=0)
        nearest = np.argmin(phi, axis=0)
        k = np.where(inside.any(axis=0), best, nearest)
        return FieldSample(phi.min(axis=0), meta[k, cols].astype(np.int32))


class TrimNode(SDFNode):
    """Hard clip ``max(child, clip)`` keeping the child's metadata (e.g. clip to the OML)."""

    def __init__(self, node: SDFNode, clip: SDFNode) -> None:
        self.node = node
        self.clip = clip

    def children(self) -> tuple[SDFNode, ...]:
        return (self.node, self.clip)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.node.evaluate(points, cache)
        c = self.clip.evaluate(points, cache)
        return FieldSample(np.maximum(s.phi, c.phi), s.meta)


class FieldOffsetNode(SDFNode):
    """Offset of a field by a scalar field: ``phi = base + scale * f(p)``; meta from ``base``.

    With ``base`` a distance field and ``f`` a smooth, small-gradient thickness field this
    stays distance-like (``|grad phi| ~ 1``), so it is safe for Newton projection. The wall
    reference surface is ``FieldOffsetNode(oml, thickness, 0.5)`` and the cavity
    ``FieldOffsetNode(oml, thickness, 1.0)``.
    """

    def __init__(self, base: SDFNode, field: object, scale: float = 1.0) -> None:
        self.base = base
        self.field = field  # callable (N, 3) -> (N,)
        self.scale = float(scale)

    def children(self) -> tuple[SDFNode, ...]:
        return (self.base,)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        s = self.base.evaluate(points, cache)
        f = np.asarray(self.field(points), dtype=np.float64)  # type: ignore[operator]
        return FieldSample(s.phi + self.scale * f, s.meta)

    def thickness(self, points: FloatArray) -> FloatArray:
        """The offset field ``f`` itself (the local laminate thickness for a wall)."""
        return np.asarray(self.field(np.asarray(points, dtype=np.float64)))  # type: ignore[operator]


class MidSurfaceNode(SDFNode):
    """Medial field between two nested boundaries: ``(outer + cavity) / 2``.

    For a wall bounded outside by ``outer`` (negative inside the OML) and inside by
    ``cavity`` (negative inside the hollow), the zero level set lies halfway through the
    wall, and ``cavity - outer`` there equals the local wall thickness.
    """

    def __init__(self, outer: SDFNode, cavity: SDFNode) -> None:
        self.outer = outer
        self.cavity = cavity

    def children(self) -> tuple[SDFNode, ...]:
        return (self.outer, self.cavity)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        o = self.outer.evaluate(points, cache)
        c = self.cavity.evaluate(points, cache)
        return FieldSample(0.5 * (o.phi + c.phi), o.meta)

    def thickness(self, points: FloatArray) -> FloatArray:
        """Local wall thickness ``cavity - outer`` at the given points."""
        cache = EvalCache(np.asarray(points, dtype=np.float64))
        return (self.cavity.evaluate(cache.points, cache).phi
                - self.outer.evaluate(cache.points, cache).phi)
