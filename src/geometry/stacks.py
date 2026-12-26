"""A parametric blade's laminate stacks on the kernel shell (plan step T6, decision D4).

The kernel blade takes one thickness law per wall kind. That law places the
nodes: every skin node, caps included, stays on one skin mid-surface. It is
not the laminate gauge. Each partition's PCOMP is the parametric layup that covers
it, as a step, with no ramp and no trailing-edge truncation. A cap's
eccentricity is half its own plies; the deck writer writes that as PCOMP ``Z0`` with
``offset = eccentricity / thickness``. Bond and core are not walls.

A windIO blade's plies come from its layers instead (:mod:`.layers`).
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from ..composite.layups import LayupLibrary
from ..composite.materials import Ply
from ..params import StructureParams

_SAMPLES = (0.05, 0.25, 0.50, 0.75, 0.95)


def layup_name(surface: str, partition: str, structure: StructureParams) -> str:
    """The layup book entry for one kernel partition."""
    if surface in ("tip_closure", "skin") and "spar_cap" not in partition:
        return structure.skin_layup
    if "spar_cap" in partition:
        side = "suction" if "suction" in partition else "pressure"
        caps = [c for c in structure.caps if c.side == side]
        return caps[0].layup if caps else "spar_cap"
    if surface == "web":
        match = re.search(r"shear_web_(\d+)$", partition)
        webs = structure.webs
        if match and webs:
            return webs[min(int(match.group(1)), len(webs) - 1)].layup
        return webs[0].layup if webs else "web"
    if surface == "rib":
        for rib in structure.ribs:
            if rib.name == partition:
                return rib.layup
        return structure.ribs[0].layup if structure.ribs else "rib"
    return structure.skin_layup


class ParametricStacks:
    """One layup per wall kind, the ply stack at ``z`` (outer face first)."""

    def __init__(self, library: LayupLibrary, structure: StructureParams) -> None:
        self.library = library
        self.structure = structure

    def plies(self, surface: str, partition: str, z: float) -> tuple[Ply, ...]:
        return self.library.layup(layup_name(surface, partition, self.structure)).plies_at(
            float(z))

    def thickness_of(self, blade: Any, cut: Any, wall: Any) -> float:
        z = float(cut.z)
        kind = str(wall.kind)
        if kind == "cap":
            total = _sum(self.plies("skin", str(wall.label), z))
            skin = _sum(self.plies("skin", "skin", z))
            return total - skin
        if kind == "web":
            return _sum(self.plies("web", str(wall.label), z))
        return _sum(self.plies("skin", str(wall.label), z))


def install_stacks(blade: Any, book: ParametricStacks) -> Any:
    """Report each wall's real stack on ``blade.section_at`` (points unchanged)."""
    original = blade.section_at

    def section_at(z: float, _orig: Any = original) -> Any:
        cut = _orig(z)
        walls = tuple(replace(wall, thickness=float(book.thickness_of(blade, cut, wall)))
                      for wall in cut.walls)
        return replace(cut, walls=walls)

    blade.section_at = section_at
    blade.partition_stacks = book
    return blade


# ------------------------------------------------------------------------------- internals
def _sum(plies: tuple[Ply, ...]) -> float:
    return float(sum(p.thickness for p in plies))
