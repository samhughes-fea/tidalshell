"""Root load envelope of a design load case set and its critical load states.

Each (environment, azimuth) state gives a root load vector (flap, edge, torsion moments; see
:class:`tidalshell.loads.tidal.RootLoads`). Sweeping a rotating case over azimuth traces a
closed loop in the flap-edge plane (gravity rotates through the edgewise direction; shear,
waves and hydrostatic pressure vary with depth); parked cases give one point per parked
azimuth. The envelope is the convex hull of all states, and the **critical states** are the
extremes of the support function along a set of directions:

* in 2D, ``n`` directions evenly spaced in the (flap, edge) plane;
* in 3D, the 26 directions of the cube's faces, edges and vertices in (flap, edge, torsion).

Directions are taken in coordinates normalised by each axis's largest absolute value, so the
selection does not depend on the units or on flap moments dwarfing torsion. A state may be
critical for several directions; the selection is de-duplicated.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.types import FloatArray

AXES = ("flap", "edge", "torsion")


@dataclass(frozen=True)
class LoadPoint:
    label: str  # e.g. "rated@90"
    case: str
    azimuth_deg: float
    moments: FloatArray  # (3,) flap, edge, torsion [N m]
    force: FloatArray  # (3,) root force [N]


@dataclass(frozen=True)
class CriticalState:
    point: LoadPoint
    directions: tuple[tuple[float, ...], ...]  # normalised directions it is extreme for


def directions_2d(n: int = 12) -> FloatArray:
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])


def directions_3d() -> FloatArray:
    d = np.array([v for v in itertools.product((-1.0, 0.0, 1.0), repeat=3) if any(v)])
    return d / np.linalg.norm(d, axis=1)[:, None]


def scales(points: Sequence[LoadPoint]) -> FloatArray:
    m = np.abs(np.vstack([p.moments for p in points])).max(axis=0)
    return np.where(m > 0.0, m, 1.0)


def critical_states(points: Sequence[LoadPoint], directions: FloatArray
                    ) -> list[CriticalState]:
    """The state maximising the projection on each (normalised-space) direction."""
    if not points:
        return []
    s = scales(points)
    x = np.vstack([p.moments for p in points]) / s
    hits: dict[int, list[tuple[float, ...]]] = {}
    for d in directions:
        k = int(np.argmax(x @ d))
        hits.setdefault(k, []).append(tuple(float(v) for v in d.round(4)))
    return [CriticalState(points[k], tuple(ds)) for k, ds in sorted(hits.items())]


def hull_2d(points: Sequence[LoadPoint]) -> FloatArray:
    """Convex hull (closed polygon) of the (flap, edge) points, counter-clockwise."""
    xy = np.vstack([p.moments[:2] for p in points])
    # Andrew's monotone chain (no SciPy dependency for a 2D hull)
    pts = sorted(map(tuple, xy))
    if len(pts) <= 2:
        return np.asarray(pts + pts[:1])

    def cross(o: tuple[float, ...], a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, ...]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, ...]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    ring = lower[:-1] + upper[:-1]
    return np.asarray(ring + ring[:1])
