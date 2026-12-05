"""Small geometric value objects and pure helper functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import AnyArray, FloatArray


@dataclass(frozen=True, slots=True)
class Bounds2D:
    """Axis-aligned rectangle."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def padded(self, pad: float) -> Bounds2D:
        return Bounds2D(self.xmin - pad, self.ymin - pad, self.xmax + pad, self.ymax + pad)

    @staticmethod
    def of(points: FloatArray) -> Bounds2D:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        return Bounds2D(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


@dataclass(frozen=True, slots=True)
class Polyline:
    """An ordered 2-D point sequence; ``closed`` means the last point connects to the first."""

    points: FloatArray
    closed: bool

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def length(self) -> float:
        return float(cumulative_length(self.points, self.closed)[-1])


def cumulative_length(points: FloatArray, closed: bool = False) -> FloatArray:
    """Cumulative arc length at each vertex (and back to the start when ``closed``)."""
    pts = np.vstack([points, points[:1]]) if closed else points
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample_open(points: FloatArray, n_segments: int, bias: float = 1.0) -> FloatArray:
    """Resample an open polyline to ``n_segments + 1`` points by arc length.

    ``bias`` > 1 clusters points towards both ends (symmetric geometric-like stretching).
    End points are preserved exactly.
    """
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")
    s = cumulative_length(points)
    total = s[-1]
    u = np.linspace(0.0, 1.0, n_segments + 1)
    if bias != 1.0:
        # symmetric tanh stretching, exact at 0, 0.5 and 1
        beta = np.log(bias)
        u = 0.5 * (1.0 + np.tanh(beta * (2.0 * u - 1.0)) / np.tanh(beta))
    target = u * total
    out = np.column_stack([np.interp(target, s, points[:, k]) for k in range(points.shape[1])])
    out[0] = points[0]
    out[-1] = points[-1]
    return out


def resample_curvature(points: FloatArray, n_segments: int, angle: float,
                       max_grading: float, smooth: float = 0.02) -> FloatArray:
    """Resample an open polyline to ``n_segments + 1`` points, graded by curvature.

    The target element length is ``h(s) = angle / kappa(s)`` (each element turns through at
    most ``angle`` radians) but never below ``L / (n_segments * max_grading)``, the uniform
    length divided by ``max_grading``; node density ``1/h`` is then normalised to the fixed
    count. ``kappa`` is the turning angle per unit length, averaged over ``smooth`` metres of
    arc so polyline noise does not grade the mesh. End points are preserved exactly.
    """
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")
    s = cumulative_length(points)
    total = s[-1]
    if points.shape[0] < 3 or angle <= 0.0:
        return resample_open(points, n_segments)
    d = np.diff(points, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs(np.diff(heading))  # at interior vertices
    # curvature on a fine uniform grid: turning angle per unit arc, box-averaged
    grid = np.linspace(0.0, total, max(64, 8 * n_segments))
    cum_turn = np.concatenate([[0.0], np.cumsum(turn)])
    vertex_s = np.concatenate([[0.0], s[1:-1]])
    acc = np.interp(grid, vertex_s, cum_turn)
    half = 0.5 * smooth
    kappa = (np.interp(grid + half, grid, acc) - np.interp(grid - half, grid, acc)) / smooth
    h_floor = total / (n_segments * max_grading)
    h = np.maximum(angle / np.maximum(kappa, 1e-12), h_floor)
    density = 1.0 / h
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
    target = np.interp(np.linspace(0.0, cum[-1], n_segments + 1), cum, grid)
    out = np.column_stack([np.interp(target, s, points[:, k]) for k in range(points.shape[1])])
    out[0] = points[0]
    out[-1] = points[-1]
    return out


def curvature_sizes(points: FloatArray, h_max: float, chordal_tolerance: float = 0.0,
                    angle: float = 0.0, h_min: float = 0.0, smooth: float = 0.02,
                    order: int = 1) -> tuple[FloatArray, FloatArray]:
    """Target element length along an open polyline, driven by its curvature: ``(s, h)`` on
    a fine arc grid, with

        h(s) = min(h_max, sqrt(8 * chordal_tolerance / kappa), angle / kappa) >= h_min,

    so a straight element edge between two nodes on the curve departs from it by at most
    ``chordal_tolerance`` (sag of a chord of length h on radius 1/kappa: h^2 kappa / 8); for
    ``order`` 2 (a quadratic edge through its mid-node on the curve, as an S8R with curved
    mid-side nodes) the departure is h^4 kappa^3 / 512, so h = (512 tol / kappa^3)^(1/4); and
    turns through at most ``angle``; a criterion is off when its value is 0. ``kappa`` is the
    turning angle per unit arc, measured on the polyline resampled at a uniform arc spacing
    of ``smooth`` metres (0: its median vertex spacing; at most an eighth of its length):
    each estimate spans the same arc
    whatever the original vertex spacing (uneven vertices, as a contoured curve has, would
    otherwise concentrate the turning at some vertices, and spiky curvature under-counts
    elements). The polyline must resolve the curve (a wall curve refined against the exact
    surface does)."""
    s = cumulative_length(points)
    total = float(s[-1])
    if points.shape[0] < 3 or (chordal_tolerance <= 0.0 and angle <= 0.0) or total <= 0.0:
        return np.array([0.0, total]), np.full(2, h_max)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    own = float(np.median(seg[seg > 0.0])) if np.any(seg > 0.0) else total
    ds = min(smooth if smooth > 0.0 else own, total / 8.0)  # 0: the polyline's own spacing
    n_u = max(3, int(np.ceil(total / ds)) + 1)
    su = np.linspace(0.0, total, n_u)
    u = np.column_stack([np.interp(su, s, points[:, k]) for k in range(2)])
    d = np.diff(u, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    kappa_v = np.abs(np.diff(heading)) / (su[1] - su[0])
    grid = np.linspace(0.0, total, int(min(max(64, 4 * n_u), 40000)))
    kappa = np.maximum(np.interp(grid, su[1:-1], kappa_v), 1e-12)
    h = np.full(grid.shape, float(h_max))
    if chordal_tolerance > 0.0:
        h = np.minimum(h, np.sqrt(8.0 * chordal_tolerance / kappa) if order == 1
                       else (512.0 * chordal_tolerance / kappa**3) ** 0.25)
    if angle > 0.0:
        h = np.minimum(h, angle / kappa)
    return grid, np.maximum(h, h_min)


def graded_sizes(grid: FloatArray, h: FloatArray, gradation: float) -> FloatArray:
    """Target sizes ``h`` (at arc positions ``grid``) reduced where they grow faster than
    ``gradation`` per element: ``h(s) <= h(s') + ln(gradation) |s - s'|`` (nodes
    equidistributing ds / h along a ramp of slope r are spaced in the ratio e^r), so
    adjacent elements differ in length by at most that factor. A step in size makes the
    parameter of a spline through the nodes depart from arc length (a uniform Catmull-Rom
    segment's parametric mid-point moves by a sixteenth of its neighbours' difference),
    which places subdivision nodes outside their element."""
    if gradation <= 1.0:
        raise ValueError("gradation must exceed 1")
    rate = float(np.log(gradation))
    s, hh = np.asarray(grid, dtype=np.float64), np.asarray(h, dtype=np.float64)
    fwd = rate * s + np.minimum.accumulate(hh - rate * s)
    bwd = -rate * s + np.minimum.accumulate((hh + rate * s)[::-1])[::-1]
    return np.minimum(hh, np.minimum(fwd, bwd))


def element_errors(points: FloatArray, nodes_s: FloatArray, order: int = 1,
                   samples: int = 33) -> FloatArray:
    """Per element between consecutive arc positions ``nodes_s`` on the polyline: the largest
    distance of the polyline (the exact curve) from the element's edge, a straight chord
    (``order`` 1) or the parabola through its end points and the curve's mid-point (2),
    sampled at ``samples`` points per element (all elements at once)."""
    s = cumulative_length(points)
    s0, s1 = np.asarray(nodes_s[:-1], dtype=np.float64), np.asarray(nodes_s[1:], dtype=np.float64)
    t = np.linspace(0.0, 1.0, samples)
    q = s0[:, None] + t[None, :] * (s1 - s0)[:, None]  # (E, samples)
    c = np.stack([np.interp(q, s, points[:, k]) for k in range(2)], axis=-1)  # (E, S, 2)
    a, b = c[:, :1, :], c[:, -1:, :]
    tt = t[None, :, None]
    if order == 1:
        e = a + tt * (b - a)
    else:
        m = np.stack([np.interp(0.5 * (s0 + s1), s, points[:, k]) for k in range(2)],
                     axis=-1)[:, None, :]
        e = (1 - tt) * (1 - 2 * tt) * a + 4 * tt * (1 - tt) * m + tt * (2 * tt - 1) * b
    return np.asarray(np.max(np.linalg.norm(c - e, axis=-1), axis=1))


def adapt_sizes(points: FloatArray, grid: FloatArray, h: FloatArray, tolerance: float,
                order: int = 1, h_min: float = 0.0, max_iterations: int = 8
                ) -> tuple[FloatArray, FloatArray]:
    """Target sizes corrected against the curve itself: nodes are placed by equidistribution
    (``resample_sizes`` at the integral count), each element's actual departure from the
    polyline measured (``element_errors``) and, where it exceeds ``tolerance``, the target
    there scaled by (tolerance / error)^(1/p) (p = 2 straight, 4 quadratic edges, the order
    of the error in h), until no element does. The curvature laws assume constant curvature
    along an element; where it changes within one (a wall closing at a trailing edge) they
    under-ask, this does not."""
    p = 2.0 if order == 1 else 4.0
    h = np.array(h, dtype=np.float64)
    for _ in range(max_iterations):
        n = max(1, int(np.ceil(size_integral(grid, h))))
        density = 1.0 / h
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1])
                                               * np.diff(grid))])
        nodes = np.interp(np.linspace(0.0, cum[-1], n + 1), cum, grid)
        err = element_errors(points, nodes, order)
        bad = err > tolerance
        if not bad.any():
            break
        for i in np.nonzero(bad)[0]:
            sel = (grid >= nodes[i]) & (grid <= nodes[i + 1])
            h[sel] *= (tolerance / err[i]) ** (1.0 / p) * 0.95
        h = np.maximum(h, h_min)
    return grid, h


def trapz(y: FloatArray, x: FloatArray) -> float:
    """Trapezoidal integral; ``numpy.trapezoid`` (2.x) or ``numpy.trapz`` (1.x)."""
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    return float(integrate(y, x))


def size_integral(grid: FloatArray, h: FloatArray) -> float:
    """Number of elements the target sizes ask for: the integral of ds / h."""
    return trapz(1.0 / h, grid)


def resample_sizes(points: FloatArray, n_segments: int, grid: FloatArray, h: FloatArray
                   ) -> FloatArray:
    """``n_segments`` elements along an open polyline, each covering an equal share of the
    integral of ds / h: with ``n_segments >= size_integral`` every element is no longer than
    its local target length. End points are preserved exactly."""
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")
    s = cumulative_length(points)
    density = 1.0 / h
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1])
                                           * np.diff(grid))])
    target = np.interp(np.linspace(0.0, cum[-1], n_segments + 1), cum, grid)
    out = np.column_stack([np.interp(target, s, points[:, k]) for k in range(points.shape[1])])
    out[0] = points[0]
    out[-1] = points[-1]
    return out


def polygon_area(points: FloatArray) -> float:
    """Signed shoelace area (positive for counter-clockwise)."""
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ccw_polygon(poly: FloatArray) -> FloatArray:
    """The closed polygon counter-clockwise, without repeated vertices (a closing vertex
    equal to the first included)."""
    pts = np.asarray(poly, dtype=np.float64)
    scale = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
    keep = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1) > 1e-12 * scale
    pts = pts[keep]
    return pts[::-1] if polygon_area(pts) < 0 else pts


def inward_bisectors(poly: FloatArray) -> tuple[FloatArray, FloatArray, AnyArray]:
    """Per vertex of a counter-clockwise polygon: the unit inward bisector of its two edges'
    normals, the factor by which a point on it is nearer the vertex's edges than the
    vertex (cos of half the turn at a convex vertex; 1 at a reflex one, whose nearest
    point is the vertex itself), and whether it has a bisector (False: the polygon turns
    back on itself there)."""
    e_in = poly - np.roll(poly, 1, axis=0)
    e_out = np.roll(poly, -1, axis=0) - poly
    n_in = np.column_stack([-e_in[:, 1], e_in[:, 0]]) / np.linalg.norm(e_in, axis=1)[:, None]
    n_out = np.column_stack([-e_out[:, 1], e_out[:, 0]]) / np.linalg.norm(
        e_out, axis=1)[:, None]
    d = n_in + n_out
    dn = np.linalg.norm(d, axis=1)
    ok = dn > 1e-12
    d[ok] /= dn[ok, None]
    convex = (e_in[:, 0] * e_out[:, 1] - e_in[:, 1] * e_out[:, 0]) > 0.0
    return d, np.where(convex, (n_in * d).sum(axis=1), 1.0), ok


def rotate(points: FloatArray, angle: float) -> FloatArray:
    """Rotate 2-D points counter-clockwise by ``angle`` radians about the origin."""
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def project_to_polyline(points: FloatArray, poly: FloatArray, closed: bool) -> FloatArray:
    """Arc-length parameter of the closest point on ``poly`` for each query point."""
    pts = np.vstack([poly, poly[:1]]) if closed else poly
    a = pts[:-1]
    d = pts[1:] - a
    s0 = cumulative_length(poly, closed)[:-1] if closed else cumulative_length(poly)[:-1]
    seg_len = np.linalg.norm(d, axis=1)
    out = np.empty(points.shape[0])
    for i, p in enumerate(points):
        t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(seg_len**2, 1e-300), 0.0, 1.0)
        q = a + t[:, None] * d
        k = int(np.argmin(np.einsum("ij,ij->i", q - p, q - p)))
        out[i] = s0[k] + t[k] * seg_len[k]
    return out


def sub_polyline(poly: FloatArray, closed: bool, s_start: float, s_end: float) -> FloatArray:
    """Portion of a polyline between two arc-length parameters (wrapping if ``closed``)."""
    pts = np.vstack([poly, poly[:1]]) if closed else poly
    s = cumulative_length(poly, closed)
    total = s[-1]
    if closed and s_end <= s_start:
        s_end += total
        pts = np.vstack([pts, pts[1:]])
        s = np.concatenate([s, s[1:] + total])
    inner = (s > s_start) & (s < s_end)
    p0 = np.array([np.interp(s_start, s, pts[:, k]) for k in range(2)])
    p1 = np.array([np.interp(s_end, s, pts[:, k]) for k in range(2)])
    return np.vstack([p0, pts[inner], p1])
