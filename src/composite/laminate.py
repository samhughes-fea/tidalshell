"""The wall laminate as ply footprints: one source for thickness, geometry and ply stacks.

Standing standard (owner 2026-11-05): skin and spar/box share **one** wall mid-surface and
one combined CLT stack — not separate shells tied at the interface. The reasons: the
skin and caps are co-cured, so they share kinematics; published reference models use one
stack; and one stack keeps every solver adapter the same.

A wall is a *base* laminate covering the whole wall (the skin) plus *partitions* (spar caps,
reinforcements) that add their own plies over it inside a footprint. Every ply has an extent:

* along the sweep — its ``PlyRun`` (spanwise ply drops);
* across the wall — for a partition's own plies, a staggered footprint: ply ``k`` (counted
  from the base side) covers the points at in-surface depth ``d >= k * s`` inside the
  partition, where ``d`` is the distance inside the partition edge measured along the wall.

The authored partition width is the widest ply. The stagger is ``s = ramp_ratio * t_ply``
(a 1:20 ply-drop ramp by default); where the partition's plies do not fit its half-width at
that stagger, the stagger tightens to ``half_width / (n + 1)`` (the innermost ply keeps a
non-zero width) and the steeper drop is reported by :meth:`WallLaminate.stagger_report`.
``n`` is the own-ply count made continuous along the sweep, so a spanwise ply drop removes
exactly that ply and never widens the plies that remain.

Everything else is derived from these extents:

* :meth:`thickness` — the laminate thickness field, continuous (each ply ramps linearly over
  its stagger), which places the wall reference surface and the cavity;
* :meth:`stack` — the discrete ply stack at a point (element properties, section properties).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.laws import ZLaw
from ..core.types import AnyArray, FloatArray
from ..kernel.base import SDFNode
from .materials import LayupDefinition, Ply, PlyRun


@dataclass(frozen=True)
class WallPartition:
    """A laminate partition of the wall.

    ``layup`` is the full stack inside the partition (base plies included). ``footprint`` is
    its membership region (negative inside; e.g. a cap's band on its own side of the chord),
    ``depth`` the in-surface distance field measured from the footprint edges (negative
    inside, like an SDF) and ``half_width`` its half-width along the wall. A ply covers a
    point only inside the footprint, at sufficient depth.
    """

    feature_id: int
    layup: LayupDefinition
    footprint: SDFNode
    depth: SDFNode
    half_width: ZLaw


@dataclass(frozen=True)
class StaggerRow:
    z: float
    feature_id: int
    own_plies: int
    nominal_ratio: float
    effective_ratio: float

    @property
    def steeper(self) -> bool:
        return self.effective_ratio < self.nominal_ratio * (1 - 1e-9)


class _Own:
    """A partition's own plies (those not in the base), ordered from the base side."""

    def __init__(self, partition: LayupDefinition, base: LayupDefinition) -> None:
        base_runs = list(base.runs)
        runs = list(partition.runs)
        n = len(base_runs)
        if runs[:n] == base_runs:  # base outside (first): own plies follow, base side first
            self.runs: tuple[PlyRun, ...] = tuple(runs[n:])
            self.base_first = True
        elif n and runs[-n:] == base_runs:  # base inside (last): nearest the base is last
            self.runs = tuple(reversed(runs[:-n]))
            self.base_first = False
        else:
            raise ValueError(f"layup {partition.name!r} does not contain base layup "
                             f"{base.name!r} as its outer or inner plies")
        self.t = np.array([r.ply.thickness for r in self.runs])
        self.start = np.array([r.z_start for r in self.runs])
        self.end = np.array([r.z_end for r in self.runs])
        # ply count as a continuous function of z (linear between the midpoints of the
        # intervals between ply drops): fitting the stagger to the step count would widen
        # every remaining ply wherever an inner ply drops
        knots = np.unique(np.concatenate([self.start, self.end]))
        mids = 0.5 * (knots[1:] + knots[:-1]) if knots.size > 1 else knots
        self._n_z = mids
        self._n_val = self.active(mids).sum(axis=1).astype(np.float64)

    def active(self, z: FloatArray) -> AnyArray:
        zz = np.asarray(z, dtype=np.float64)[:, None]
        return (zz >= self.start) & (zz < self.end)

    def count(self, z: FloatArray) -> FloatArray:
        """Continuous own-ply count used to fit the stagger."""
        return np.interp(np.asarray(z, dtype=np.float64), self._n_z, self._n_val)


class WallLaminate:
    """Base laminate plus staggered partitions."""

    def __init__(self, base: LayupDefinition, partitions: Sequence[WallPartition],
                 ramp_ratio: float = 20.0) -> None:
        if ramp_ratio <= 0:
            raise ValueError("ramp_ratio must be positive")
        self.base = base
        self.partitions = tuple(partitions)
        self.ramp_ratio = float(ramp_ratio)
        self._own = [_Own(p.layup, base) for p in self.partitions]

    # ------------------------------------------------------------------ per partition
    def _coverage(self, k: int, points: FloatArray
                  ) -> tuple[AnyArray, AnyArray, FloatArray, FloatArray]:
        """(active (N, R), rank (N, R), depth d (N,), stagger s (N,)) of partition k."""
        p, own = self.partitions[k], self._own[k]
        z = points[:, 2]
        active = own.active(z)
        rank = np.cumsum(active, axis=1) - 1
        n = active.sum(axis=1)
        t_mean = np.where(n > 0, (active * own.t).sum(axis=1) / np.maximum(n, 1), 0.0)
        s_nom = self.ramp_ratio * t_mean
        s = np.minimum(s_nom, p.half_width(z) / (own.count(z) + 1))
        member = p.footprint.evaluate(points).phi <= 0.0
        d = np.where(member, -p.depth.evaluate(points).phi, -1.0)
        return active, rank, d, np.maximum(s, 1e-12)

    # ------------------------------------------------------------------ fields
    def thickness(self, points: FloatArray) -> FloatArray:
        """Continuous laminate thickness at ``(N, 3)`` points on (or near) the wall."""
        pts = np.asarray(points, dtype=np.float64)
        t = self.base.thickness(pts[:, 2])
        extra = np.zeros(pts.shape[0])
        for k, own in enumerate(self._own):
            active, rank, d, s = self._coverage(k, pts)
            frac = np.clip(d[:, None] / s[:, None] - rank, 0.0, 1.0) * active
            extra = np.maximum(extra, frac @ own.t)
        return np.asarray(t + extra)

    def stacks(self, points: FloatArray) -> list[tuple[Ply, ...]]:
        """:meth:`stack` for many points in one vectorised pass (distinct stacks are built
        once and shared)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = pts.shape[0]
        best_added = np.zeros(n)
        best_k = np.full(n, -1)
        covered_by: list[AnyArray] = []
        for k, own in enumerate(self._own):
            active, rank, d, s = self._coverage(k, pts)
            covered = active & (d[:, None] >= 0.0) & (d[:, None] >= rank * s[:, None])
            covered_by.append(covered)
            added = covered @ own.t
            take = (added > 0) & (added > best_added)
            best_added[take] = added[take]
            best_k[take] = k
        cache: dict[tuple[float, int, bytes], tuple[Ply, ...]] = {}
        out: list[tuple[Ply, ...]] = []
        for i in range(n):
            k = int(best_k[i])
            cov = covered_by[k][i] if k >= 0 else np.zeros(0, dtype=bool)
            key = (round(float(pts[i, 2]), 9), k, cov.tobytes())
            hit = cache.get(key)
            if hit is None:
                base = self.base.plies_at(float(pts[i, 2]))
                if k < 0:
                    hit = base
                else:
                    own = self._own[k]
                    plies = tuple(r.ply for r, c in zip(own.runs, cov, strict=True) if c)
                    hit = (*base, *plies) if own.base_first else (*reversed(plies), *base)
                cache[key] = hit
            out.append(hit)
        return out

    def stack(self, point: FloatArray) -> tuple[Ply, ...]:
        """Ply stack (outer face first) at one point: base plies plus the covered own plies
        of the partition adding the most thickness there."""
        pt = np.asarray(point, dtype=np.float64).reshape(1, 3)
        z = float(pt[0, 2])
        base = self.base.plies_at(z)
        best: tuple[float, int, AnyArray] | None = None
        for k, own in enumerate(self._own):
            active, rank, d, s = self._coverage(k, pt)
            covered = active[0] & (d[0] >= 0.0) & (d[0] >= rank[0] * s[0])
            added = float(own.t[covered].sum())
            if added > 0 and (best is None or added > best[0]):
                best = (added, k, covered)
        if best is None:
            return base
        _, k, covered = best
        own = self._own[k]
        plies = tuple(r.ply for r, c in zip(own.runs, covered, strict=True) if c)
        return (*base, *plies) if own.base_first else (*reversed(plies), *base)

    # ------------------------------------------------------------------ report
    def stagger_report(self, zs: Sequence[float]) -> list[StaggerRow]:
        rows = []
        for p, own in zip(self.partitions, self._own, strict=True):
            z = np.asarray(zs, dtype=np.float64)
            active = own.active(z)
            n = active.sum(axis=1)
            t_mean = np.where(n > 0, (active * own.t).sum(axis=1) / np.maximum(n, 1), 0.0)
            s = np.minimum(self.ramp_ratio * t_mean, p.half_width(z) / (own.count(z) + 1))
            for zi, ni, ti, si in zip(z, n, t_mean, s, strict=True):
                if ni:
                    rows.append(StaggerRow(float(zi), p.feature_id, int(ni), self.ramp_ratio,
                                           float(si / ti)))
        return rows
