"""Arc coordinates on the outer mould line, for the sector-layup reader.

A position ``u`` is 0 at the trailing edge, runs along the suction side to the leading edge
(0.5 nominally) and back along the pressure side to 1. The loop is the section polygon in
this package's order (trailing edge, suction side, leading edge, pressure side); its closing
segment (a blunt trailing edge) is not part of the arc, matching windIO's surface arc.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import FloatArray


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
