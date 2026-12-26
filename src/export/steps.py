"""Load steps of the Abaqus-language decks (CalculiX, Abaqus), from the Nastran load sources.

:func:`ccx_load_cases` translates GRAV, RFORCE, PLOAD4, FORCE and LOAD, so every solver sees one
definition of the loads.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from ..core.interfaces import LoadCaseSource
from ..core.types import AnyArray, FloatArray
from ..loads.cards import (
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
)

Vec3 = tuple[float, float, float]
_T = TypeVar("_T")


@dataclass(frozen=True)
class CcxLoadCase:
    """One static step. ``pressure`` uses the Nastran PLOAD4 sign (along the normal)."""

    name: str
    element_pressure: tuple[AnyArray, FloatArray] | None = None  # (0-based elements, value)
    gravity: tuple[float, Vec3] | None = None  # (g, direction)
    centrifugal: tuple[float, Vec3, Vec3] | None = None
    # (omega [rad/s], point on axis, axis direction)
    nodal_forces: tuple[AnyArray, FloatArray] | None = None  # (0-based corner nodes, (n, 3))


def ccx_load_cases(sources: Sequence[LoadCaseSource], hub_xyz: Vec3) -> list[CcxLoadCase]:
    """One step per Nastran subcase of ``sources``, with the same loads.

    ``hub_xyz`` is the position of the RFORCE grid. A LOAD combination becomes one step
    applying every referenced set (unit factors, as :class:`CombinedLoad` writes them).
    """
    by_set: dict[int, CcxLoadCase] = {}
    combined: list[CombinedLoad] = []
    for src in sources:
        if isinstance(src, GravityLoad):
            case = CcxLoadCase(src.subcases()[0].label, gravity=(src.g, src.direction))
        elif isinstance(src, CentrifugalLoad):
            case = CcxLoadCase(src.subcases()[0].label,
                               centrifugal=(src.omega_effective, hub_xyz, src.axis))
        elif isinstance(src, PressureLoad):
            # PLOAD4 value = -gauge pressure; CalculiX shell P has the PLOAD4 sign
            case = CcxLoadCase(src.subcases()[0].label, element_pressure=(
                np.asarray(src.element_ids) - 1, -np.asarray(src.gauge_pressure)))
        elif isinstance(src, NodalForceLoad):
            case = CcxLoadCase(src.subcases()[0].label,
                               nodal_forces=(np.asarray(src.nodes), np.asarray(src.forces)))
        elif isinstance(src, CombinedLoad):
            combined.append(src)
            continue
        else:
            raise TypeError(f"no CalculiX translation for {type(src).__name__}")
        by_set[src.subcases()[0].load_set] = case
    cases = list(by_set.values())
    for c in combined:
        parts = [by_set[s] for s in c.sets]
        cases.append(CcxLoadCase(
            c.subcases()[0].label,
            element_pressure=_only(p.element_pressure for p in parts),
            gravity=_only(p.gravity for p in parts),
            centrifugal=_only(p.centrifugal for p in parts),
            nodal_forces=_only(p.nodal_forces for p in parts)))
    return cases


def _only(values: Iterable[_T | None]) -> _T | None:
    present = [v for v in values if v is not None]
    if len(present) > 1:
        raise ValueError("a LOAD combination references two sets of the same kind")
    return present[0] if present else None
