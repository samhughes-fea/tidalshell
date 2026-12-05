"""Arc-layered wall: overlapping layers between arc anchors (windIO structure).

Standing standard (owner 2026-11-05): skin and spar/box layers share **one** wall
mid-surface and one combined stack (same rule as
:class:`~tidalshell.composite.laminate.WallLaminate`; the reasons are in that
module's docstring).

Each layer lies between two anchors (arc curves along the span), with its own material,
thickness and fibre angle along the span. Layers overlap; their order (file order, outer face
first) is the through-thickness stacking. This is the wall laminate model for blades defined
that way (windIO), alongside :class:`~tidalshell.composite.laminate.WallLaminate` (base + staggered
partitions):

* **thickness** — sum of the covering layers' thicknesses; each layer ramps over a width
  centred on its edge (``ramp_ratio`` x its thickness, at most half its band), so the wall's
  reference surface is continuous; layers sharing an anchor ramp in opposite senses;
* **stacks** — the layers whose band contains the point (by arc), in stacking order, with
  thickness quantised to ``quantum`` (keeps the number of distinct properties finite);
* **regions** — the arc intervals between consecutive distinct anchors: constant layer
  coverage, one wall feature each (every layer edge becomes a mesh feature line). The
  intervals around the trailing edge form one region wrapping across it, which absorbs
  every anchor that comes within ``te_arc`` (arc fraction) of the trailing edge anywhere
  along the span: outboard, the wall's trailing-edge closure (where the laminate is thicker
  than the thinning section) moves forward past such edges, so they would appear and vanish
  along the span. Merging
  keeps the section topology constant; stacks are still evaluated per point from the layer
  bands, so only those edges stop being mesh feature lines (an element straddling one takes
  the stack at its centroid).

Anchors closer than ``min_gap`` (arc fraction) are pushed apart where layers vanish (e.g. a
reinforcement of zero width and zero thickness at the root), so regions never collapse.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..composite.materials import Ply
from ..core.laws import TableLaw, ZLaw
from ..core.types import FloatArray
from .arc import ArcProjector


@dataclass(frozen=True)
class ArcLayer:
    """A layer: material, thickness and fibre angle along the span, between its own arc
    edges ``start_arc``/``end_arc`` (the file's values: they decide coverage and thickness)
    and the indices of the (regularised) anchors standing for those edges (they decide the
    wall regions, i.e. the mesh's feature lines)."""

    name: str
    material: str
    thickness: ZLaw
    angle_deg: ZLaw
    start: int  # anchor index
    end: int  # anchor index
    z0: float
    z1: float
    start_arc: ZLaw | None = None
    end_arc: ZLaw | None = None

    def active(self, z: FloatArray) -> FloatArray:
        zz = np.asarray(z, dtype=np.float64)
        t = np.asarray(self.thickness(zz))
        return np.where((zz >= self.z0 - 1e-9) & (zz <= self.z1 + 1e-9), np.maximum(t, 0.0),
                        0.0)


@dataclass(frozen=True)
class Region:
    index: int
    start: int  # anchor index
    end: int
    layers: tuple[int, ...]  # covering layer indices, stacking order
    name: str
    is_cap: bool
    wrap: bool = False  # runs from ``start`` through the trailing edge to ``end``


class _BaseView:
    """``plies_at(z)`` of the region at the trailing edge (residual-mass model)."""

    def __init__(self, wall: ArcLayeredWall) -> None:
        self.wall = wall

    def plies_at(self, z: float) -> tuple[Ply, ...]:
        u0 = float(self.wall.anchors[0].scalar(z))
        u1 = float(self.wall.anchors[1].scalar(z))
        lp = self.wall.projector.loop(z)
        p = lp.point(np.array([0.5 * (u0 + u1)]))[0]
        return self.wall.stack(np.array([p[0], p[1], z]))


class ArcLayeredWall:
    def __init__(self, projector: ArcProjector, anchors: Sequence[ZLaw],
                 layers: Sequence[ArcLayer], ramp_ratio: float = 20.0,
                 min_ramp: float = 0.002, quantum: float = 5e-5, te_arc: float = 0.03) -> None:
        self.projector = projector
        self.anchors = tuple(anchors)
        self.layers = tuple(layers)
        self.ramp_ratio = float(ramp_ratio)
        self.min_ramp = float(min_ramp)
        self.quantum = float(quantum)
        self.te_arc = float(te_arc)
        self.regions = self._regions()
        self.base = _BaseView(self)

    # ------------------------------------------------------------------ regions
    def _regions(self) -> tuple[Region, ...]:
        """Arc intervals between consecutive anchors. The intervals either side of the
        trailing edge (anchors 0 and 1 are the same physical edge) form one region that
        wraps across it: the trailing edge is the section's seam, not a layer edge."""
        n = len(self.anchors)
        zm = 0.5 * max(L.z1 for L in self.layers)

        def describe(cover: tuple[int, ...]) -> tuple[str, bool]:
            thick = {k: float(self.layers[k].active(np.array([zm]))[0]) for k in cover}
            main = max(cover, key=lambda k: thick[k]) if cover else -1
            return (self.layers[main].name if main >= 0 else "bare",
                    any("cap" in self.layers[k].name.lower() for k in cover))

        def covering(i: int) -> tuple[int, ...]:
            return tuple(k for k, L in enumerate(self.layers) if L.start <= i and L.end >= i + 1)

        out = []
        zz = np.linspace(min(L.z0 for L in self.layers), max(L.z1 for L in self.layers), 101)
        near = [float(np.min(np.minimum(a(zz), 1.0 - np.asarray(a(zz))))) < self.te_arc
                for a in self.anchors]
        hi = 1
        while hi < n - 1 and near[hi]:
            hi += 1
        lo = n - 2
        while lo > hi and near[lo]:
            lo -= 1
        if lo > hi:  # wrap from anchor lo through the TE to anchor hi
            cover = tuple(sorted({k for i in (*range(0, hi), *range(lo, n - 1))
                                  for k in covering(i)}))
            label, cap = describe(cover)
            out.append(Region(0, lo, hi, cover, "wall_00_trailing_edge", cap, wrap=True))
            inner = range(hi, lo)
        else:
            inner = range(n - 1)
        for i in inner:
            cover = covering(i)
            label, cap = describe(cover)
            out.append(Region(len(out), i, i + 1, cover, f"wall_{len(out):02d}_{label}", cap))
        return tuple(out)

    # ------------------------------------------------------------------ fields
    def _edges(self, k: int, z: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Layer k's own arc edges at z (the file's values; the regularised anchors when
        none are given)."""
        L = self.layers[k]
        u0 = (L.start_arc if L.start_arc is not None else self.anchors[L.start])(z)
        u1 = (L.end_arc if L.end_arc is not None else self.anchors[L.end])(z)
        return np.asarray(u0), np.asarray(u1)

    def _depth(self, k: int, u: FloatArray, per: FloatArray, z: FloatArray) -> FloatArray:
        """In-surface distance inside layer k's band (metres, negative outside); an edge at
        the trailing edge (arc 0 or 1) is no edge: the loop closes there."""
        u0, u1 = self._edges(k, z)
        d0 = np.where(u0 <= 1e-9, np.inf, u - u0)
        d1 = np.where(u1 >= 1.0 - 1e-9, np.inf, u1 - u)
        d = np.minimum(d0, d1)
        return np.where(np.isfinite(d), d * per, np.inf)

    def _band_width(self, k: int, per: FloatArray, z: FloatArray) -> FloatArray:
        u0, u1 = self._edges(k, z)
        return np.asarray((u1 - u0) * per)

    def thickness(self, points: FloatArray) -> FloatArray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        z = pts[:, 2]
        u, per = self.projector.arc(pts)
        total = np.zeros(pts.shape[0])
        for k, L in enumerate(self.layers):
            t = L.active(z)
            if not np.any(t > 0):
                continue
            d = self._depth(k, u, per, z)
            w = np.clip(self.ramp_ratio * t, self.min_ramp,
                        np.maximum(0.5 * self._band_width(k, per, z), self.min_ramp))
            cover = np.where(np.isinf(d), 1.0, np.clip(0.5 + d / w, 0.0, 1.0))
            total += t * cover
        return total

    def stacks(self, points: FloatArray) -> list[tuple[Ply, ...]]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        z = pts[:, 2]
        u, per = self.projector.arc(pts)
        cols = []
        for k, L in enumerate(self.layers):
            t = L.active(z)
            d = self._depth(k, u, per, z)
            covered = (d >= 0.0) & (t > 0.0)
            q = np.where(covered, np.maximum(np.round(t / self.quantum), 1.0) * self.quantum, 0.0)
            ang = np.asarray(L.angle_deg(z))
            cols.append((q, ang))
        cache: dict[tuple[tuple[float, float], ...], tuple[Ply, ...]] = {}
        out: list[tuple[Ply, ...]] = []
        for i in range(pts.shape[0]):
            key = tuple((float(cols[k][0][i]), round(float(cols[k][1][i]), 3))
                        for k in range(len(self.layers)))
            hit = cache.get(key)
            if hit is None:
                hit = tuple(Ply(self.layers[k].material, t, a)
                            for k, (t, a) in enumerate(key) if t > 0.0)
                cache[key] = hit
            out.append(hit)
        return out

    def stack(self, point: FloatArray) -> tuple[Ply, ...]:
        return self.stacks(np.asarray(point, dtype=np.float64).reshape(1, 3))[0]


@dataclass(frozen=True)
class FixedLaminate:
    """One ply stack everywhere (e.g. a closing plate)."""

    plies: tuple[Ply, ...]

    def stacks(self, points: FloatArray) -> list[tuple[Ply, ...]]:
        return [self.plies] * np.asarray(points, dtype=np.float64).reshape(-1, 3).shape[0]

    @property
    def thickness(self) -> float:
        return float(sum(p.thickness for p in self.plies))


@dataclass(frozen=True)
class MemberLaminate:
    """A member's (web's) layers along the span: stacks by z, thickness law."""

    layers: tuple[tuple[str, ZLaw, ZLaw], ...]  # (material, thickness, angle), outer first
    quantum: float = 5e-5

    def thickness_law(self, z_grid: FloatArray) -> TableLaw:
        z = np.asarray(z_grid, dtype=np.float64)
        t = sum(np.maximum(np.asarray(th(z)), 0.0) for _, th, _ in self.layers)
        return TableLaw(tuple(z.tolist()), tuple(np.asarray(t, dtype=float).tolist()), "linear")

    def stacks(self, points: FloatArray) -> list[tuple[Ply, ...]]:
        z = np.asarray(points, dtype=np.float64).reshape(-1, 3)[:, 2]
        out = []
        for zk in z:
            plies = []
            for mat, th, ang in self.layers:
                t = float(th.scalar(float(zk)))
                if t > 0.0:
                    q = max(round(t / self.quantum), 1) * self.quantum
                    plies.append(Ply(mat, q, float(ang.scalar(float(zk)))))
            out.append(tuple(plies))
        return out


def regularised_anchors(curves: Mapping[str, tuple[FloatArray, FloatArray]],
                        z_grid: FloatArray, min_gap: float | FloatArray = 0.002,
                        fixed: Sequence[FloatArray] = ()
                        ) -> tuple[list[str], list[TableLaw]]:
    """Distinct anchors sorted along the arc and kept at least ``min_gap`` (an arc fraction,
    scalar or one per station of ``z_grid``) apart at every station, and from the ``fixed``
    arcs (key points such as the leading edge or a web's attachment, never moved; NaN where
    a key point does not exist, e.g. beyond a web's extent; an anchor on a key point at
    every station where it exists stays on it); the trailing-edge ends (0 and 1) are fixed
    too. Returns the anchors' names (merged duplicates joined by '|') and laws.

    Anchors only move where they are closer than the gap: where a layer's band collapses
    (zero width, and in practice zero thickness), so feature lines stay resolvable."""
    gaps = np.broadcast_to(np.asarray(min_gap, dtype=np.float64), np.shape(z_grid))
    names: list[str] = []
    values: list[FloatArray] = []
    for name, (zg, vals) in curves.items():
        v = np.interp(z_grid, zg, vals)
        for i, vv in enumerate(values):
            if np.allclose(v, vv, atol=1e-7):
                names[i] += "|" + name
                break
        else:
            names.append(name)
            values.append(v)
    mid = len(z_grid) // 2
    order = np.argsort([v[mid] for v in values], kind="stable")
    names = [names[i] for i in order]
    arr = np.array([values[i] for i in order])
    n = arr.shape[0]
    # each anchor's side of each fixed key point: where it is clearly separated from the
    # key point along the span (its median offset), held at every station, so a collapsed
    # band around a key point opens on both sides of it instead of to one side
    fixed_arr = [np.asarray(f, dtype=np.float64) for f in fixed]

    def side_of(row: FloatArray, f: FloatArray) -> float:
        ok = np.isfinite(f)
        if not ok.any() or np.all(np.abs(row[ok] - f[ok]) < 1e-9):
            return 0.0  # no key point here, or the anchor is on it: never pushed off it
        return 1.0 if np.median(row[ok] - f[ok]) >= 0.0 else -1.0

    side = [[side_of(arr[i], f) for f in fixed_arr] for i in range(n)]
    for j in range(arr.shape[1]):
        g = float(gaps[j])
        pins = [float(f[j]) for f in fixed_arr]
        col = arr[:, j]
        held = _spread_crowded(col, pins, side, g)
        for _ in range(200):  # relaxation over consecutive pairs; pins and ends never move
            moved = False
            for i in range(1, n - 1):
                if held[i]:
                    continue
                for k, pin in enumerate(pins):  # keep clear of fixed key points, own side
                    if side[i][k] == 0.0 or not np.isfinite(pin):
                        continue
                    want = pin + side[i][k] * g
                    if (col[i] - want) * side[i][k] < 0.0:
                        col[i] = want
                        moved = True
            for i in range(n - 1):
                short = col[i] + g - col[i + 1]
                if short <= 1e-15:
                    continue
                lo_fixed, hi_fixed = i == 0 or held[i], i + 1 == n - 1 or held[i + 1]
                if lo_fixed and hi_fixed:
                    continue
                if lo_fixed:
                    col[i + 1] += short
                elif hi_fixed:
                    col[i] -= short
                else:
                    col[i] -= 0.5 * short
                    col[i + 1] += 0.5 * short
                moved = True
            if not moved:
                break
        arr[:, j] = col
    laws = [TableLaw(tuple(z_grid.tolist()), tuple(row.tolist()), "linear") for row in arr]
    return names, laws


def _spread_crowded(col: FloatArray, pins: Sequence[float], side: Sequence[Sequence[float]],
                    g: float) -> npt.NDArray[np.bool_]:
    """At one station: the anchors between the same two fixed neighbours (key points on
    their sides, or the trailing-edge ends) that cannot keep the gap g from each other and
    from those neighbours (k anchors in less than (k + 1) gaps; e.g. a cap edge and a band
    edge between a web and the leading edge at a narrow tip) are spread evenly between
    them, as :func:`separate_placeholders` does, and held there (``col`` is updated).
    Returns the mask of held anchors; the others keep the gap by relaxation."""
    n = col.shape[0]
    held = np.zeros(n, dtype=bool)
    runs: dict[tuple[float, float], list[int]] = {}
    for i in range(1, n - 1):
        if any(s == 0.0 and np.isfinite(p) for s, p in zip(side[i], pins, strict=True)):
            continue  # on a key point
        lo = max([float(col[0])] + [p for s, p in zip(side[i], pins, strict=True)
                                     if s > 0.0 and np.isfinite(p)])
        hi = min([float(col[-1])] + [p for s, p in zip(side[i], pins, strict=True)
                                      if s < 0.0 and np.isfinite(p)])
        runs.setdefault((lo, hi), []).append(i)
    for (lo, hi), members in runs.items():
        k = len(members)
        if (k + 1) * g > hi - lo:
            for m, i in enumerate(members):
                col[i] = lo + (hi - lo) * (m + 1) / (k + 1)
                held[i] = True
    return held


def separate_placeholders(values: Sequence[FloatArray], movable: Sequence[FloatArray],
                          fixed: FloatArray, gap: FloatArray) -> list[FloatArray]:
    """Move the movable entries of arc curves (``values[k][j]`` where ``movable[k][j]``) so
    that, at every station j, each keeps at least ``gap[j]`` (arc fraction) from the fixed
    arcs (``fixed`` rows, plus every non-movable entry) and from the other movable ones,
    keeping their order; a run of k movable points between two fixed neighbours closer than
    (k + 1) gaps is spread evenly between them. Fixed entries never move."""
    out = [np.array(v, dtype=np.float64) for v in values]
    n_z = np.shape(gap)[0]
    for j in range(n_z):
        mov = [k for k in range(len(out)) if bool(movable[k][j])]
        if not mov:
            continue
        g = float(gap[j])
        pins = sorted({0.0, 1.0, *[float(f) for f in np.asarray(fixed)[:, j]],
                       *[float(out[k][j]) for k in range(len(out)) if not movable[k][j]]})
        mov.sort(key=lambda k: out[k][j])
        runs: dict[int, list[int]] = {}
        for k in mov:  # group by the fixed interval each lies in
            i = int(np.clip(np.searchsorted(pins, out[k][j]) - 1, 0, len(pins) - 2))
            runs.setdefault(i, []).append(k)
        for i, ks in runs.items():
            lo, hi = pins[i], pins[i + 1]
            n = len(ks)
            if hi - lo < (n + 1) * g:
                for r, k in enumerate(ks):
                    out[k][j] = lo + (r + 1) * (hi - lo) / (n + 1)
                continue
            pos = [float(out[k][j]) for k in ks]
            for r in range(n):  # forward: clear of the lower neighbour
                pos[r] = max(pos[r], (pos[r - 1] if r else lo) + g)
            for r in range(n - 1, -1, -1):  # backward: clear of the upper neighbour
                pos[r] = min(pos[r], (pos[r + 1] if r < n - 1 else hi) - g)
            for r, k in enumerate(ks):
                out[k][j] = pos[r]
    return out
