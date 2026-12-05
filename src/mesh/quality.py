"""Shell element quality metrics: aspect ratio, warping, scaled Jacobian, skew."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import AnyArray, FloatArray
from .shell import ShellMesh

#: aspect ratio (longest / shortest edge) above which an element is reported as a warning
#: (not a failure: no stations are added to meet it)
ASPECT_GATE = 10.0


@dataclass(frozen=True)
class QualityMetrics:
    """Metrics for quadrilaterals (triangles are counted separately)."""

    aspect_ratio: FloatArray
    warping_deg: FloatArray
    scaled_jacobian: FloatArray
    skew_deg: FloatArray
    n_triangles: int = 0

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name in ("aspect_ratio", "warping_deg", "scaled_jacobian", "skew_deg"):
            v = getattr(self, name)
            out[name] = {"min": float(v.min()), "max": float(v.max()),
                         "mean": float(v.mean()), "p99": float(np.percentile(v, 99))}
        return out

    def subset(self, keep: AnyArray) -> QualityMetrics:
        """The metrics of the quads selected by the boolean mask ``keep``."""
        return QualityMetrics(self.aspect_ratio[keep], self.warping_deg[keep],
                              self.scaled_jacobian[keep], self.skew_deg[keep])

    def failures(self, max_aspect: float = ASPECT_GATE, max_warp: float = 10.0,
                 min_jacobian: float = 0.5) -> dict[str, int]:
        return {"aspect_ratio": int((self.aspect_ratio > max_aspect).sum()),
                "warping_deg": int((self.warping_deg > max_warp).sum()),
                "scaled_jacobian": int((self.scaled_jacobian < min_jacobian).sum())}


def aspect_warnings(mesh: ShellMesh, metrics: QualityMetrics,
                    gate: float = ASPECT_GATE) -> AnyArray:
    """Indices of the quads above the aspect ``gate``."""
    quad = np.nonzero(~mesh.is_tri)[0]
    return quad[metrics.aspect_ratio > gate]


def quality(mesh: ShellMesh) -> QualityMetrics:
    quad = ~mesh.is_tri
    c = mesh.corners()[quad]
    edges = np.roll(c, -1, axis=1) - c  # e_i = c_{i+1} - c_i
    length = np.linalg.norm(edges, axis=2)
    aspect = length.max(axis=1) / np.maximum(length.min(axis=1), 1e-300)

    # warping: angle between the normals of the two triangles split along each diagonal
    def tri_n(a: int, b: int, d: int) -> FloatArray:
        n = np.cross(c[:, b] - c[:, a], c[:, d] - c[:, a])
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]

    w1 = np.einsum("ij,ij->i", tri_n(0, 1, 2), tri_n(0, 2, 3))
    w2 = np.einsum("ij,ij->i", tri_n(1, 2, 3), tri_n(1, 3, 0))
    warp = np.degrees(np.arccos(np.clip(np.minimum(w1, w2), -1.0, 1.0)))

    # scaled Jacobian at each corner relative to the mean normal
    n = mesh.normals()[quad]
    jac = np.empty((c.shape[0], 4))
    for i in range(4):
        a = edges[:, i]
        b = -edges[:, (i - 1) % 4]
        cr = np.einsum("ij,ij->i", np.cross(a, b), n)
        jac[:, i] = cr / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1),
                                    1e-300)
    sj = jac.min(axis=1)

    # skew: deviation from 90 deg between the lines joining opposite edge midpoints
    mid = 0.5 * (c + np.roll(c, -1, axis=1))
    d1 = mid[:, 2] - mid[:, 0]
    d2 = mid[:, 3] - mid[:, 1]
    cosang = np.abs(np.einsum("ij,ij->i", d1, d2)) / np.maximum(
        np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-300)
    skew = np.degrees(np.arcsin(np.clip(cosang, 0.0, 1.0)))
    return QualityMetrics(aspect, warp, sj, skew, int((~quad).sum()))
