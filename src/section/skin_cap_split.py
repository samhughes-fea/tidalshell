"""Combined wall laminate vs two mid-surfaces with a rigid offset (skin + spar/box).

The production shell places the skin and its spar caps on one mid-surface and one CLT
stack. These helpers compare that stack with two tied resultants under thin-wall theory.
The station-network section that used to host the comparison is gone.

Under thin-wall membrane theory, two rigidly tied resultants on a wall segment are the same
as one branch at their **modulus-weighted** mid with ``E t = E_s t_s + E_c t_c`` (and
likewise ``G t``, areal mass). Skin mid sits half the reinforcement thickness outward of
the combined geometric mid; reinforcement mid sits half the skin thickness inward. The
shift of the effective mid relative to the combined geometric mid is the dual-shell effect.

A difference of more than :data:`EI_GJ_THRESHOLD` in flapwise EI or GJ (median over the
study stations) is the gate for attempting a 3D Abaqus ``*TIE`` dual-shell case.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..composite.laminate import WallLaminate
from ..composite.materials import Ply
from ..core.types import FloatArray
from ..reference.layered import ArcLayeredWall
from .props import SectionProperties

#: median |split/combined - 1| above which a 3D Abaqus *TIE case is warranted
EI_GJ_THRESHOLD = 0.03


def is_reinforcement_layer(name: str) -> bool:
    """Spar-cap / box reinforcement layers (not the continuous skin or TE panel core)."""
    n = name.lower()
    return any(tag in n for tag in ("cap", "spar", "box_"))


@dataclass(frozen=True)
class SplitStacks:
    """Skin and reinforcement plies at one point (outer face first, as ArcLayeredWall)."""

    skin: tuple[Ply, ...]
    cap: tuple[Ply, ...]

    @property
    def t_skin(self) -> float:
        return float(sum(p.thickness for p in self.skin))

    @property
    def t_cap(self) -> float:
        return float(sum(p.thickness for p in self.cap))


def split_arc_stacks(wall: ArcLayeredWall, points: FloatArray) -> list[SplitStacks]:
    """Split each point's covering layers into skin vs reinforcement by layer name."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    z = pts[:, 2]
    u, per = wall.projector.arc(pts)
    skin_cols: list[tuple[FloatArray, FloatArray, str]] = []
    cap_cols: list[tuple[FloatArray, FloatArray, str]] = []
    for k, layer in enumerate(wall.layers):
        t = layer.active(z)
        d = wall._depth(k, u, per, z)  # same coverage rule as stacks()
        covered = (d >= 0.0) & (t > 0.0)
        q = np.where(covered, np.maximum(np.round(t / wall.quantum), 1.0) * wall.quantum, 0.0)
        ang = np.asarray(layer.angle_deg(z))
        bucket = cap_cols if is_reinforcement_layer(layer.name) else skin_cols
        bucket.append((q, ang, layer.material))
    out: list[SplitStacks] = []
    for i in range(pts.shape[0]):
        skin = tuple(Ply(mat, float(q[i]), float(a[i]))
                     for q, a, mat in skin_cols if q[i] > 0.0)
        cap = tuple(Ply(mat, float(q[i]), float(a[i]))
                    for q, a, mat in cap_cols if q[i] > 0.0)
        out.append(SplitStacks(skin, cap))
    return out


def split_wall_laminate_stacks(wall: WallLaminate, points: FloatArray) -> list[SplitStacks]:
    """Base laminate = skin; partition own plies = reinforcement."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out: list[SplitStacks] = []
    for i in range(pts.shape[0]):
        z = float(pts[i, 2])
        base = wall.base.plies_at(z)
        full = wall.stack(pts[i])
        # own plies = those in full that are not the base prefix/suffix
        if full[:len(base)] == base:
            own = full[len(base):]
        elif len(base) and full[-len(base):] == base:
            own = full[:-len(base)]
        else:
            own = tuple(p for p in full if p not in base)  # pragma: no cover
        out.append(SplitStacks(base, own))
    return out


def split_stacks(wall: Any, points: FloatArray) -> list[SplitStacks]:
    if isinstance(wall, ArcLayeredWall):
        return split_arc_stacks(wall, points)
    if isinstance(wall, WallLaminate):
        return split_wall_laminate_stacks(wall, points)
    raise TypeError(f"unsupported wall laminate type {type(wall)!r}")


def mid_offsets(t_skin: FloatArray, t_cap: FloatArray
                ) -> tuple[FloatArray, FloatArray]:
    """Outward skin shift and inward cap shift from the combined mid-surface [m]."""
    ts = np.asarray(t_skin, dtype=np.float64)
    tc = np.asarray(t_cap, dtype=np.float64)
    return 0.5 * tc, 0.5 * ts


def strip_resultants(width: float, e_skin: float, t_skin: float, e_cap: float, t_cap: float,
                     rho_skin: float = 1.0, rho_cap: float = 1.0
                     ) -> dict[str, float]:
    """Analytic flat strip: combined mid vs two rigidly offset mids (membrane only).

    The strip lies on y = 0 (combined mid). Skin mid at ``+0.5 t_cap``, cap mid at
    ``-0.5 t_skin``. Returns EA, mass/length and second moment about the elastic centre
    (the thin-wall flapwise EI of a horizontal strip).
    """
    ea_s = e_skin * t_skin * width
    ea_c = e_cap * t_cap * width
    ea = ea_s + ea_c
    y_s, y_c = 0.5 * t_cap, -0.5 * t_skin
    yc = (ea_s * y_s + ea_c * y_c) / ea
    ei = ea_s * (y_s - yc) ** 2 + ea_c * (y_c - yc) ** 2
    # combined single mid at 0: no parallel-axis term
    ea_comb = (e_skin * t_skin + e_cap * t_cap) * width
    mass = (rho_skin * t_skin + rho_cap * t_cap) * width
    return {"EA_split": ea, "EA_combined": ea_comb, "EI_split": ei, "EI_combined": 0.0,
            "mass": mass, "y_skin": y_s, "y_cap": y_c, "y_elastic": yc}


def ratios(split: SectionProperties, combined: SectionProperties) -> dict[str, float]:
    """split / combined for the compared quantities."""
    out = {}
    for name, a, b in (
            ("mass", split.mass_per_length, combined.mass_per_length),
            ("EA", split.ea, combined.ea),
            ("EI_flap", split.ei_flap, combined.ei_flap),
            ("EI_edge", split.ei_edge, combined.ei_edge),
            ("GJ", split.gj, combined.gj)):
        out[name] = float(a / b) if b else float("nan")
    return out


def threshold_exceeded(station_ratios: Sequence[dict[str, float]],
                       keys: Sequence[str] = ("EI_flap", "GJ")) -> dict[str, float]:
    """Median |r - 1| per key; also whether any key exceeds :data:`EI_GJ_THRESHOLD`."""
    med: dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in station_ratios if np.isfinite(r.get(k, np.nan))])
        med[k] = float(np.median(np.abs(vals - 1.0))) if len(vals) else float("nan")
    med["exceeded"] = float(any(med[k] > EI_GJ_THRESHOLD for k in keys))
    return med
