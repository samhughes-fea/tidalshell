"""The parametric model's materials and layups, with plybook's stacks and drop schedule.

A layup is a plybook ``PlyStack``: plybook decides where each ply starts and drops. This
module only names the plies and lists them outer face first, the order tidalshell's layup
parameters and deck writers use (plybook lists them inside first).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from plybook import PlyBook, PlyDefinition, PlyStack

from ..core.errors import ParameterError
from ..core.types import FloatArray
from .laminates import material_card
from .materials import Material, Ply


def book_ply(material: str, angle: float) -> str:
    """The book name of a ply of ``material`` at ``angle`` degrees."""
    return f"{material}@{angle:g}"


def ply_book(plies: Mapping[str, tuple[Material, float]]) -> PlyBook:
    """A book with one ply per ``book name -> (material, angle)``."""
    return PlyBook(PlyDefinition(name, material_card(m), angle)
                   for name, (m, angle) in plies.items())


class Layup:
    """One plybook stack read outer face first."""

    def __init__(self, name: str, stack: PlyStack, book: PlyBook) -> None:
        self.name = name
        self.stack = stack
        rows = tuple(reversed(stack.rows(book)))
        self._plies = tuple(
            Ply(book[r.ply].material.name, r.thickness, book[r.ply].angle_at(0.0)) for r in rows)
        self._z = np.array([r.z_range for r in rows])
        self._t = np.array([r.thickness for r in rows])

    def _active(self, z: FloatArray) -> FloatArray:
        return np.asarray((z[:, None] >= self._z[:, 0]) & (z[:, None] < self._z[:, 1]))

    def plies_at(self, z: float) -> tuple[Ply, ...]:
        """The plies present at span ``z``, outer face first."""
        on = self._active(np.array([float(z)]))[0]
        return tuple(p for p, keep in zip(self._plies, on, strict=True) if keep)

    def thickness(self, z: FloatArray) -> FloatArray:
        zz = np.asarray(z, dtype=np.float64)
        return np.asarray(self._active(zz.ravel()) @ self._t, dtype=np.float64).reshape(zz.shape)

    def validate(self, span: float) -> None:
        """Every station in ``[0, span]`` must carry at least one ply.

        The stack is constant between drop stations, so one point in every interval and both
        span ends are enough.
        """
        cuts = np.array([0.0, *self.stack.drop_stations(0.0, span), span])
        probes = np.concatenate([cuts, 0.5 * (cuts[1:] + cuts[:-1])])
        bad = probes[self.thickness(probes) <= 0.0]
        if bad.size:
            raise ParameterError(f"layup {self.name!r} has no plies at z={bad.min():.4f}"
                                 f" (and {bad.size - 1} more probe(s))")


@dataclass(frozen=True)
class LayupLibrary:
    """Named materials and layups."""

    materials: Mapping[str, Material]
    layups: Mapping[str, Layup] = field(default_factory=dict)

    def material(self, name: str) -> Material:
        try:
            return self.materials[name]
        except KeyError as exc:
            raise ParameterError(f"unknown material {name!r}") from exc

    def layup(self, name: str) -> Layup:
        try:
            return self.layups[name]
        except KeyError as exc:
            raise ParameterError(f"unknown layup {name!r}") from exc
