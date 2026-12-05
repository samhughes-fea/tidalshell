"""SDF node abstraction and the single-pass evaluation cache.

Contract (Liskov) for every :class:`SDFNode` subclass:

* ``evaluate(points)`` accepts an ``(N, 3)`` float array of (x, y, z) points and returns a
  :class:`FieldSample` whose ``phi`` and ``meta`` both have shape ``(N,)``;
* ``phi`` is negative inside, positive outside and 1-Lipschitz **in (x, y) at fixed z**
  (the section-plane narrow band relies on this). Fields lofted along the span are not
  3-D distances: ``d phi / d z`` follows the planform, so 3-D consumers (dual contouring)
  must size their narrow-band safety factor for the spanwise rate of change;
* ``meta`` has dtype int32 and holds a feature id or ``NO_FEATURE``;
* evaluation is pure: the same points always give the same result.

Shared sub-expressions in a DAG are evaluated once per batch through :class:`EvalCache`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from ..core.types import NO_FEATURE, FieldSample, FloatArray, IntArray


class EvalCache:
    """Memoises node results for one batch of points (one evaluation pass)."""

    __slots__ = ("_store", "points")

    def __init__(self, points: FloatArray) -> None:
        self.points = points
        self._store: dict[int, FieldSample] = {}

    def lookup(self, node: SDFNode) -> FieldSample | None:
        return self._store.get(id(node))

    def store(self, node: SDFNode, sample: FieldSample) -> None:
        self._store[id(node)] = sample


class SDFNode(ABC):
    """Base class of every implicit leaf and combinator."""

    def evaluate(self, points: FloatArray, cache: EvalCache | None = None) -> FieldSample:
        """Evaluate on ``(N, 3)`` points, reusing ``cache`` for shared sub-expressions."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
        if cache is None or cache.points is not pts:
            cache = EvalCache(pts)
        hit = cache.lookup(self)
        if hit is not None:
            return hit
        sample = self._evaluate(pts, cache)
        cache.store(self, sample)
        return sample

    def evaluate_plane(self, xy: FloatArray, z: float) -> FieldSample:
        """Evaluate on a constant-z section plane."""
        pts = np.column_stack([xy[:, 0], xy[:, 1], np.full(xy.shape[0], float(z))])
        return self.evaluate(pts)

    def phi_plane(self, z: float) -> PlaneField:
        """A 2-D scalar-field view of this node at a fixed z (for extractors)."""
        return PlaneField(self, z)

    @abstractmethod
    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        """Subclass hook: compute the sample for ``points``."""

    def children(self) -> Sequence[SDFNode]:
        """Direct children in the DAG (leaves return an empty sequence)."""
        return ()


class PlaneField:
    """Callable adapter ``xy -> phi`` of an :class:`SDFNode` at fixed z."""

    __slots__ = ("node", "z")

    def __init__(self, node: SDFNode, z: float) -> None:
        self.node = node
        self.z = float(z)

    def __call__(self, xy: FloatArray) -> FloatArray:
        return self.node.evaluate_plane(xy, self.z).phi


class LeafNode(SDFNode):
    """A leaf carrying a constant metadata id."""

    def __init__(self, meta: int = NO_FEATURE) -> None:
        self.meta_id = int(meta)

    def _meta(self, n: int) -> IntArray:
        return np.full(n, self.meta_id, dtype=np.int32)

    def _evaluate(self, points: FloatArray, cache: EvalCache) -> FieldSample:
        return FieldSample(self._phi(points), self._meta(points.shape[0]))

    @abstractmethod
    def _phi(self, points: FloatArray) -> FloatArray:
        """Signed distance of the leaf."""
