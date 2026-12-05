"""Geometry solves on implicit fields: the kernel as a geometry oracle.

Every consumer that needs a point *on* the geometry (meshers, extractors, conformity checks)
asks here instead of keeping its own approximation of the surfaces:

* :meth:`GeometrySolver.gradient` — central finite-difference gradient of a field;
* :meth:`GeometrySolver.project` — Newton projection onto ``phi = 0``;
* :meth:`GeometrySolver.intersect` — Newton solve onto ``phi_a = phi_b = 0`` (feature curves
  such as web/wall junctions).

``plane=True`` keeps each point in its own constant-z plane (the sweep coordinate is a chart
coordinate, so it is preserved and only the in-section position is corrected). Steps are
capped and only accepted where they reduce the residual, so a point near a kink or a medial
closure (where the field is not distance-like) is never thrown away from the geometry; such
points are reported as not converged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import AnyArray, FloatArray
from .base import SDFNode


@dataclass(frozen=True)
class SolveResult:
    points: FloatArray
    residual: FloatArray  # max |phi| over the constraints at the returned points
    converged: AnyArray  # bool per point


@dataclass(frozen=True)
class GeometrySolver:
    """Newton solves with a finite-difference gradient (``eps`` in metres)."""

    tolerance: float = 1e-6
    max_step: float = 0.02
    iterations: int = 12
    eps: float = 1e-6

    def _phi(self, field: SDFNode, pts: FloatArray) -> FloatArray:
        return field.evaluate(pts).phi

    def gradient(self, field: SDFNode, pts: FloatArray, plane: bool = True) -> FloatArray:
        """(N, 3) gradient; the z component is zero when ``plane``."""
        n = pts.shape[0]
        dims = 2 if plane else 3
        offsets = np.eye(3)[:dims] * self.eps
        batch = np.vstack([pts + o for o in offsets] + [pts - o for o in offsets])
        v = self._phi(field, batch)
        g = np.zeros((n, 3))
        for d in range(dims):
            g[:, d] = (v[d * n:(d + 1) * n] - v[(dims + d) * n:(dims + d + 1) * n]) / (2 * self.eps)
        return g

    def project(self, field: SDFNode, pts: FloatArray, plane: bool = True) -> SolveResult:
        p = np.array(pts, dtype=np.float64, copy=True)
        f = self._phi(field, p)
        for _ in range(self.iterations):
            todo = np.abs(f) > self.tolerance
            if not todo.any():
                break
            q = p[todo]
            g = self.gradient(field, q, plane)
            g2 = np.maximum(np.einsum("ij,ij->i", g, g), 1e-24)
            step = -(f[todo] / g2)[:, None] * g
            step = _cap(step, self.max_step)
            trial = q + step
            ft = self._phi(field, trial)
            better = np.abs(ft) < np.abs(f[todo])
            idx = np.nonzero(todo)[0][better]
            p[idx] = trial[better]
            f[idx] = ft[better]
            if not better.any():
                break
        return SolveResult(p, np.abs(f), np.abs(f) <= self.tolerance)

    def intersect(self, a: SDFNode, b: SDFNode, pts: FloatArray) -> SolveResult:
        """In-plane solve of ``phi_a = phi_b = 0`` (a point on the curve where two surfaces
        meet, in the point's own z-plane)."""
        p = np.array(pts, dtype=np.float64, copy=True)
        fa, fb = self._phi(a, p), self._phi(b, p)
        res = np.maximum(np.abs(fa), np.abs(fb))
        for _ in range(self.iterations):
            todo = res > self.tolerance
            if not todo.any():
                break
            q = p[todo]
            ga = self.gradient(a, q)[:, :2]
            gb = self.gradient(b, q)[:, :2]
            det = ga[:, 0] * gb[:, 1] - ga[:, 1] * gb[:, 0]
            ok = np.abs(det) > 1e-12
            dx = np.zeros((q.shape[0], 3))
            # J d = -f with J = [ga; gb]
            dx[ok, 0] = (-fa[todo][ok] * gb[ok, 1] + fb[todo][ok] * ga[ok, 1]) / det[ok]
            dx[ok, 1] = (-fb[todo][ok] * ga[ok, 0] + fa[todo][ok] * gb[ok, 0]) / det[ok]
            dx = _cap(dx, self.max_step)
            trial = q + dx
            ta, tb = self._phi(a, trial), self._phi(b, trial)
            tres = np.maximum(np.abs(ta), np.abs(tb))
            better = ok & (tres < res[todo])
            idx = np.nonzero(todo)[0][better]
            p[idx] = trial[better]
            fa[idx], fb[idx], res[idx] = ta[better], tb[better], tres[better]
            if not better.any():
                break
        return SolveResult(p, res, res <= self.tolerance)

    def zero_along(self, field: SDFNode, pts: FloatArray, dirs: FloatArray,
                   slope: FloatArray) -> SolveResult:
        """Zero of ``field`` on each ray ``pts + t dirs`` by Newton steps with the known
        rate of change ``slope`` (d phi / d t) of a distance-like field along the ray, from
        t = 0: e.g. an offset of a surface from a foot point on it along its normal, where
        the first step is already the offset distance, so the zero reached is the one on
        the start's own side even where another sheet of the field lies close beyond it."""
        p = np.asarray(pts, dtype=np.float64)
        d = np.asarray(dirs, dtype=np.float64)
        t = np.zeros(p.shape[0])
        for _ in range(self.iterations):
            phi = self._phi(field, p + t[:, None] * d)
            res = np.abs(phi)
            if res.max(initial=0.0) <= self.tolerance:
                break
            t -= phi / slope
        out = p + t[:, None] * d
        res = np.abs(self._phi(field, out))
        return SolveResult(out, res, (res <= self.tolerance) & (t >= 0.0))

    def first_zero_along(self, field: SDFNode, pts: FloatArray, dirs: FloatArray,
                         step: float, reach: float, bisections: int = 50,
                         within: SDFNode | None = None) -> SolveResult:
        """First point of ``phi <= 0`` on each ray ``pts + t dirs`` (t >= 0; marched in
        ``step`` up to ``reach``, then bisected): e.g. an OML point's offset to the wall
        reference surface along its inward normal, which a nearest-point projection cannot
        give where two sheets of the surface lie closer than the start's error (a thin
        trailing edge). A ray stops where it leaves the region of ``within`` (phi > 0).
        Not converged: no zero found (point returned unchanged)."""
        p = np.asarray(pts, dtype=np.float64)
        d = np.asarray(dirs, dtype=np.float64)
        n = p.shape[0]
        lo = np.zeros(n)
        hi = np.where(self._phi(field, p) <= 0.0, 0.0, np.nan)
        active = np.nonzero(np.isnan(hi))[0]
        t = 0.0
        while active.size and t < reach:
            t += step
            q = p[active] + t * d[active]
            hit = self._phi(field, q) <= 0.0
            hi[active[hit]] = t
            lo[active[~hit]] = t
            go = ~hit
            if within is not None:
                go &= self._phi(within, q) <= 0.0
            active = active[go]
        found = np.nonzero(np.isfinite(hi))[0]
        a, b = lo[found], hi[found]
        for _ in range(bisections):
            mid = 0.5 * (a + b)
            inside = self._phi(field, p[found] + mid[:, None] * d[found]) <= 0.0
            b = np.where(inside, mid, b)
            a = np.where(inside, a, mid)
        out = p.copy()
        out[found] = p[found] + (0.5 * (a + b))[:, None] * d[found]
        res = np.abs(self._phi(field, out))
        ok = np.zeros(n, dtype=bool)
        ok[found] = True
        return SolveResult(out, res, ok)

    def extreme_point(self, field: SDFNode, pts: FloatArray, direction: FloatArray,
                      width: float = 0.02, samples: int = 41, tol: float = 1e-7
                      ) -> FloatArray:
        """Furthest point of the region ``phi <= 0`` along ``direction`` (in-plane unit
        vectors, one per point), starting from points in or near the region.

        This is how a sharp closure (e.g. where a wall reference surface closes short of a
        thin trailing edge) is located exactly: find the root of
        ``g(s) = min_t phi(p + s d + t n)``, the minimum across the region (``n`` normal to
        ``d`` in the plane), by bracketed regula falsi (Illinois). ``phi`` is distance-like,
        so the cross-region minimum is found accurately by a sampled search with two local
        zooms even where the region is far thinner than any sampling grid; contouring a grid
        instead truncates such corners at a grid-dependent place. All points are solved
        together (one batched field evaluation per step).
        """
        p0 = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        d = np.asarray(direction, dtype=np.float64).reshape(-1, 3).copy()
        d[:, 2] = 0.0
        d /= np.linalg.norm(d, axis=1)[:, None]
        nrm = np.column_stack([-d[:, 1], d[:, 0], np.zeros(len(d))])
        grid = np.linspace(-width, width, samples)

        def g(s: FloatArray, idx: AnyArray | None = None) -> tuple[FloatArray, FloatArray]:
            """Cross-region minimum of phi at parameters ``s`` for points ``idx``."""
            sel = np.arange(len(p0)) if idx is None else idx
            base = p0[sel] + s[:, None] * d[sel]
            nrm_s = nrm[sel]
            t = np.zeros(len(s))
            span = grid
            best = np.full(len(s), np.inf)
            for _ in range(3):  # coarse grid, then two zooms around the minimum
                tt = t[:, None] + span[None, :]
                pts3 = base[:, None, :] + tt[:, :, None] * nrm_s[:, None, :]
                v = self._phi(field, pts3.reshape(-1, 3)).reshape(tt.shape)
                j = np.argmin(v, axis=1)
                rows = np.arange(len(s))
                t, best = tt[rows, j], v[rows, j]
                step = span[1] - span[0]
                span = np.linspace(-step, step, 9)
            return best, t

        step = np.full(len(p0), 0.25 * width)
        s_in = np.zeros(len(p0))
        f_in, _ = g(s_in)
        for _ in range(80):  # move back into the region where needed
            out = f_in > 0.0
            if not out.any():
                break
            s_in[out] -= step[out]
            f_in[out] = g(s_in[out], np.nonzero(out)[0])[0]
        else:
            raise ValueError("extreme_point: start points are not near the region")
        s_out = s_in + step
        f_out, _ = g(s_out)
        for _ in range(60):  # expand until the bracket leaves the region
            inside = f_out <= 0.0
            if not inside.any():
                break
            s_in[inside], f_in[inside] = s_out[inside], f_out[inside]
            step[inside] *= 2.0
            s_out[inside] = s_in[inside] + step[inside]
            f_out[inside] = g(s_out[inside], np.nonzero(inside)[0])[0]
        side = np.zeros(len(p0), dtype=np.int8)
        for _ in range(100):  # Illinois regula falsi on [s_in (g <= 0), s_out (g > 0)]
            todo = (s_out - s_in) > tol
            if not todo.any():
                break
            s_new = s_out - f_out * (s_out - s_in) / (f_out - f_in)
            s_new = np.where(todo, np.clip(s_new, s_in, s_out), s_in)
            f_new, _ = g(s_new)
            inner = todo & (f_new <= 0.0)
            outer = todo & ~inner
            s_in[inner], f_in[inner] = s_new[inner], f_new[inner]
            s_out[outer], f_out[outer] = s_new[outer], f_new[outer]
            f_out[inner & (side == -1)] *= 0.5  # Illinois: halve the stale end
            f_in[outer & (side == 1)] *= 0.5
            side = np.where(inner, -1, np.where(outer, 1, side)).astype(np.int8)
        _, t_best = g(s_in)
        return np.asarray(p0 + s_in[:, None] * d + t_best[:, None] * nrm)


def _cap(step: FloatArray, limit: float) -> FloatArray:
    norm = np.linalg.norm(step, axis=1)
    scale = np.minimum(1.0, limit / np.maximum(norm, 1e-300))
    return step * scale[:, None]
