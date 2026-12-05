"""Sweep paths: a rigid in-plane frame (origin, rotation) attached to each spanwise station."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..core.laws import ConstantLaw, ZLaw
from ..core.types import FloatArray


def section_x_axis(path: SweepPath, z: FloatArray) -> FloatArray:
    """Global in-plane unit vectors (N, 3) of the section frame's x-axis at each ``z``."""
    zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
    o = np.column_stack([np.zeros_like(zz), np.zeros_like(zz), zz])
    lo = path.to_local(o)[:, :2]
    lx = path.to_local(o + np.array([1.0, 0.0, 0.0]))[:, :2] - lo
    ly = path.to_local(o + np.array([0.0, 1.0, 0.0]))[:, :2] - lo
    # columns of d(local)/d(global); solve for the global vector mapping to local (1, 0)
    det = lx[:, 0] * ly[:, 1] - ly[:, 0] * lx[:, 1]
    gx = ly[:, 1] / det
    gy = -lx[:, 1] / det
    norm = np.hypot(gx, gy)
    return np.column_stack([gx / norm, gy / norm, np.zeros_like(zz)])


class SweepPath(ABC):
    """Maps z to a local section frame."""

    @abstractmethod
    def frame(self, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(origin_x, origin_y, angle_rad)`` arrays for each z."""

    def to_local(self, points: FloatArray) -> FloatArray:
        """Express ``(N, 3)`` blade-frame points in the local frame (z unchanged)."""
        ox, oy, ang = self.frame(points[:, 2])
        dx = points[:, 0] - ox
        dy = points[:, 1] - oy
        c, s = np.cos(ang), np.sin(ang)
        return np.column_stack([c * dx + s * dy, -s * dx + c * dy, points[:, 2]])

    def to_global(self, local: FloatArray) -> FloatArray:
        """Inverse of :meth:`to_local`."""
        ox, oy, ang = self.frame(local[:, 2])
        c, s = np.cos(ang), np.sin(ang)
        x = c * local[:, 0] - s * local[:, 1] + ox
        y = s * local[:, 0] + c * local[:, 1] + oy
        return np.column_stack([x, y, local[:, 2]])


class LawPath(SweepPath):
    """Frame given by three spanwise laws (origin offsets and rotation)."""

    def __init__(self, origin_x: ZLaw, origin_y: ZLaw, angle: ZLaw) -> None:
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.angle = angle

    def frame(self, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        return self.origin_x(z), self.origin_y(z), self.angle(z)


class IdentityPath(LawPath):
    """The blade frame itself."""

    def __init__(self) -> None:
        super().__init__(ConstantLaw(0.0), ConstantLaw(0.0), ConstantLaw(0.0))
