"""The check of the trailing edge before a blade is solved (issue 118).

The kernel closes a section's trailing edge in one of several ways (``"pinch"``, ``"medial"``), and
a shell and a beam's sections closed in different ways are models of two blades. So every result
stores its treatment, and a shell and a beam with two treatments are refused.

``trailing_edge_table`` lists, by cut, what the blade's outline asks for at its trailing edge (a
closing wall, or a bond where the two sides meet ahead of the point) beside the members the models
have there. A ``"pinch"`` blade has neither member, so the table shows that difference; it is not a
fault. A beam's sections are built on the kernel's skin and web mid-surfaces, which leave both
members out whatever the treatment, so a ``"medial"`` shell can have one that they lack.

This module is not part of a stored result's digest (``run.source_digest``): it changes no model.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: Span fractions of the table's cuts. The ends are left out: the wall is on one side only.
CUTS = (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)
#: The key a result stores the check under, and what a result from before the check is called.
KEY = "trailing_edge_check"
UNRECORDED = "not recorded"
#: The kernel's names for the members that close a trailing edge.
MEMBERS = ("trailing_edge_closure", "trailing_edge_bond")


def treatment(geometry: Any) -> str:
    """How the kernel blade ``geometry`` closes its trailing edge."""
    return str(geometry.trailing_edge)


def require_same(shell: str, beam: str) -> None:
    """Refuse a shell and a beam whose trailing edges are closed in two ways.

    A result from before the check has no record and cannot be judged; it is let through.
    """
    if UNRECORDED not in (shell, beam) and shell != beam:
        raise ValueError(
            f"the shell closes its trailing edge as {shell!r} and the beam's sections as {beam!r}: "
            "build both from one trailing_edge")


def _stack_depths(cut: Any, layers: Any) -> dict[str, float]:
    """Depth of the layers on the last skin wall ahead of the trailing edge, by side."""
    middle = cut.mid_surface()
    points = np.asarray(middle.points, dtype=float)[:, :2]
    twist = np.radians(float(cut.twist))
    chord = np.array([np.cos(twist), np.sin(twist)])
    last: dict[str, tuple[float, float]] = {}
    for segment, plies in zip(middle.segments, layers.layer_thicknesses, strict=True):
        if segment.kind != "skin":
            continue
        run = points[segment.end] - points[segment.start]
        if abs(run @ chord) < np.linalg.norm(run) * np.sqrt(0.5):
            continue  # the face of a blunt edge
        side = "suction" if "suction" in segment.name else "pressure"
        at = float((points[segment.start] + points[segment.end]) @ chord) / 2
        if side not in last or at > last[side][0]:
            last[side] = (at, float(sum(plies)))
    return {side: depth for side, (_, depth) in last.items()}


def trailing_edge_table(blade: Any, shell: Any = None,
                        cuts: Sequence[float] = CUTS) -> list[dict[str, Any]]:
    """One row per span fraction in ``cuts``: the outline's trailing edge and the models' members.

    ``blade`` is a :class:`~benchmarks.beam_vs_shell.whole_blade.blade.Blade`, ``shell`` its
    kernel shell mesh, or ``None`` when none was built (its members are then ``None``). The regime
    is judged with the depth of the file's layers, not with the outline's gauge.
    """
    from implicit_geometry_kernel.blade import trailing_edge_measures

    layers_for, rows = blade.layers_for(), []
    for s in cuts:
        z = s * blade.length
        cut = blade.geometry.section_at(z)
        depth = _stack_depths(cut, layers_for(cut))
        edge = trailing_edge_measures(blade.geometry, z, t_suction=depth["suction"],
                                      t_pressure=depth["pressure"])
        names = {str(s.name) for s in cut.mid_surface().segments}
        rows.append({
            "span": float(s), "type": edge.structure_shape,
            "asks_for": "closing wall" if edge.closure else "bond",
            "section": [m for m in MEMBERS if m in names],
            "shell": None if shell is None else _shell_members(shell, z)})
    return rows


def _shell_members(shell: Any, z: float) -> list[str]:
    height = np.asarray(shell.nodes, dtype=float)[:, 2]
    here = {str(name) for name, nodes in zip(shell.partition, shell.elements, strict=True)
            if height[list(nodes)].min() <= z <= height[list(nodes)].max()}
    return [m for m in MEMBERS if m in here]


def record(blade: Any, shell: Any = None) -> dict[str, np.ndarray]:
    """What a result stores: the treatment and the table, as JSON under :data:`KEY`."""
    return {KEY: np.array(json.dumps({"treatment": treatment(blade.geometry),
                                      "table": trailing_edge_table(blade, shell)}))}


def recorded(result: Mapping[str, Any]) -> str:
    """The treatment stored in a result, :data:`UNRECORDED` in one from before the check."""
    return str(json.loads(str(result[KEY]))["treatment"]) if KEY in result else UNRECORDED


def text(check: Mapping[str, np.ndarray]) -> str:
    """A stored check as text."""
    data = json.loads(str(check[KEY]))

    def members(found: list[str] | None) -> str:
        return "not built" if found is None else ", ".join(
            m.removeprefix("trailing_edge_") for m in found) or "none"

    lines = [f"  trailing edge: {data['treatment']!r} in the shell and the beam's sections",
             "    span  type         outline asks for  members: section / shell"]
    lines += [f"    {row['span']:4.2f}  {row['type']:11s}  {row['asks_for']:16s}  "
              f"{members(row['section'])} / {members(row['shell'])}" for row in data["table"]]
    return "\n".join(lines)
