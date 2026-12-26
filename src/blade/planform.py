"""The parametric blade's inputs along the span: chord, twist, thickness, pitch axis, CST weights.

These are the numbers a user gives. The section shapes and the loft they make are the geometry
kernel's (:mod:`tidalshell.geometry.outer_shape`).

Section frame: x along the chord from the pitch axis towards the trailing edge, y towards the
suction side, turned by the twist (positive counter-clockwise about +z) and moved by the
pre-bend and sweep offsets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.laws import ConstantLaw, ScaledLaw, ZLaw
from ..core.paths import LawPath
from ..core.types import FloatArray


@dataclass(frozen=True)
class BladePlanform:
    """Span laws of the parametric blade, and the one CST shape its sections scale."""

    span: float
    hub_radius: float
    chord: ZLaw
    twist_deg: ZLaw
    thickness_ratio: ZLaw
    pitch_axis: ZLaw
    #: CST weights of the upper and the lower surface, y towards the suction side
    cst_upper: tuple[float, ...]
    cst_lower: tuple[float, ...]
    te_thickness: ZLaw = field(default_factory=lambda: ConstantLaw(0.0025))
    n_airfoil_points: int = 121  # per surface, cosine spaced
    root_cylinder_end: float = 0.5
    transition_end: float = 2.0
    prebend_x: ZLaw = field(default_factory=lambda: ConstantLaw(0.0))
    prebend_y: ZLaw = field(default_factory=lambda: ConstantLaw(0.0))

    def twist_rad(self) -> ZLaw:
        return ScaledLaw(self.twist_deg, np.pi / 180.0)

    def path(self) -> LawPath:
        """Section frame: origin at the (pre-bent) pitch axis, rotated by twist."""
        return LawPath(self.prebend_x, self.prebend_y, self.twist_rad())

    def radius(self, z: FloatArray) -> FloatArray:
        return self.hub_radius + np.asarray(z)

    def airfoil_weight(self, z: float) -> float:
        """0 on the root cylinder, 1 outboard of the transition (smooth blend)."""
        length = max(self.transition_end - self.root_cylinder_end, 1e-9)
        t = float(np.clip((z - self.root_cylinder_end) / length, 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    def pivot(self, z: float) -> float:
        """Chord fraction of the pitch axis: the centre of the root circle, blending to
        ``pitch_axis`` with the section's shape."""
        w = self.airfoil_weight(z)
        return w * self.pitch_axis.scalar(z) + (1.0 - w) * 0.5
