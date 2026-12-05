"""Failure indices of recovered ply stresses and their per-element envelopes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..composite.materials import Material, OrthotropicMaterial
from ..core.types import AnyArray, FloatArray, IntArray
from .criteria import Allowables, FailureCriterion, default_criteria
from .recovery import PlyResults


@dataclass(frozen=True)
class Envelope:
    """Per element: the largest index over its plies and through-thickness positions, and
    where it occurs. Elements with no rated ply (no allowables) hold NaN and -1."""

    index: FloatArray  # (E,)
    ply: IntArray  # (E,) critical ply (bottom first), -1 if none
    position: IntArray  # (E,) index into POSITIONS, -1 if none
    mode: tuple[str, ...]  # (E,) governing mode ("" if none)


@dataclass(frozen=True)
class FailureResults:
    plies: PlyResults
    indices: dict[str, FloatArray]  # criterion -> (rows,) index (NaN: no allowables)
    modes: dict[str, dict[str, FloatArray]]  # criterion -> mode -> (rows,)

    def envelope(self, criterion: str, n_elements: int) -> Envelope:
        fi = self.indices[criterion]
        rows = np.nonzero(np.isfinite(fi))[0]
        order = rows[np.lexsort((fi[rows], self.plies.element[rows]))]
        # last row of each element in (element, index) order is its maximum
        el = self.plies.element[order]
        last = order[np.r_[el[1:] != el[:-1], True]] if len(order) else order
        index = np.full(n_elements, np.nan)
        ply = np.full(n_elements, -1)
        pos = np.full(n_elements, -1)
        e = self.plies.element[last]
        index[e] = fi[last]
        ply[e] = self.plies.ply[last]
        pos[e] = self.plies.position[last]
        names = list(self.modes[criterion])
        stack = np.column_stack([self.modes[criterion][m][last] for m in names]) \
            if len(last) else np.zeros((0, len(names)))
        mode = [""] * n_elements
        governing = np.argmax(np.nan_to_num(stack, nan=-np.inf), axis=1)  # unrated: NaN
        for i, k in zip(e, governing if len(last) else [], strict=True):
            mode[int(i)] = names[int(k)]
        return Envelope(index, ply, pos, tuple(mode))


#: mode classes: fibre failure (FF, the fibre-direction stress alone, as Puck's FF) and
#: inter-fibre failure (IFF, matrix and shear). Hashin's fibre-tension mode couples the
#: in-plane shear, which dominates in +-45 plies, so like Tsai-Wu it is in neither class.
FIBRE_MODES = ("fibre", "fibre_compression")
INTER_FIBRE_MODES = ("matrix", "shear", "matrix_tension", "matrix_compression")
FF, IFF = "fibre_failure", "inter_fibre_failure"


@dataclass(frozen=True)
class PlyLevel:
    """Rate a smeared laminate material (e.g. a +-45 biax given as one orthotropic ply) at
    ply level: its strains are resolved into plies of ``ply`` at ``angles`` (deg, relative
    to the smeared material's axes), stressed with that ply's stiffness and rated with its
    allowables. Exact for a laminate made of those plies."""

    ply: OrthotropicMaterial
    angles: tuple[float, ...] = (45.0, -45.0)


def rotate_strain(strain: FloatArray, angle_deg: float) -> FloatArray:
    """Engineering strains (eps1, eps2, gamma12) into axes turned by ``angle_deg``."""
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    e1, e2, g = strain.T
    return np.column_stack([c * c * e1 + s * s * e2 + c * s * g,
                            s * s * e1 + c * c * e2 - c * s * g,
                            2 * c * s * (e2 - e1) + (c * c - s * s) * g])


class FailureEvaluator:
    """Applies failure criteria to recovered ply stresses, material by material.

    ``material_factor`` is the partial material safety factor gamma_m (one value, or one per
    material name; absent names get 1). Since FI = 1/R, dividing every strength by gamma_m
    multiplies every index by gamma_m exactly, so the indices are design utilisations.
    ``ply_level`` rates the named smeared materials at ply level (:class:`PlyLevel`).

    Besides each criterion, the results carry two mode-class indices: ``fibre_failure``
    (fibre-direction stress: maximum-stress fibre, Hashin fibre compression) and
    ``inter_fibre_failure`` (matrix and shear modes). Tsai-Wu, Tsai-Hill and Hashin's
    shear-coupled fibre tension mix the modes and belong to neither."""

    def __init__(self, materials: Sequence[Material],
                 criteria: Sequence[FailureCriterion] | None = None,
                 material_factor: float | Mapping[str, float] = 1.0,
                 ply_level: Mapping[str, PlyLevel] | None = None) -> None:
        self.ply_level = dict(ply_level or {})
        self.allowables: dict[str, Allowables | None] = {
            m.name: (Allowables.of(self.ply_level[m.name].ply) if m.name in self.ply_level
                     else Allowables.of(m) if isinstance(m, OrthotropicMaterial) else None)
            for m in materials}
        self.criteria = tuple(criteria) if criteria is not None else default_criteria()
        self.material_factor = {
            m.name: float(material_factor if isinstance(material_factor, (int, float))
                          else material_factor.get(m.name, 1.0)) for m in materials}

    def unrated(self) -> tuple[str, ...]:
        """Materials without strength data (their plies carry NaN indices)."""
        return tuple(k for k, v in self.allowables.items() if v is None)

    def unrated_modes(self) -> dict[str, dict[str, tuple[str, ...]]]:
        """Per partially rated material: criterion -> modes it cannot evaluate (a missing
        strength). Criteria listed with all their modes are unrated for that material."""
        probe = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
        out: dict[str, dict[str, tuple[str, ...]]] = {}
        for name, allow in self.allowables.items():
            if allow is None or allow.complete:
                continue
            out[name] = {}
            for c in self.criteria:
                bad = tuple(m for m, v in c.modes(probe, allow).items() if np.isnan(v).any())
                if bad or np.isnan(c.index(probe, allow)).any():
                    out[name][c.name] = bad or (c.name,)
        return out

    def _stress_states(self, name: str, plies: PlyResults, rows: AnyArray
                       ) -> list[FloatArray]:
        """The stress states to rate: the ply's own, or one per sub-ply (ply level)."""
        if name not in self.ply_level:
            return [plies.stress[rows]]
        spec = self.ply_level[name]
        q = spec.ply.q_matrix()
        return [rotate_strain(plies.strain[rows], a) @ q.T for a in spec.angles]

    def evaluate(self, plies: PlyResults) -> FailureResults:
        n = len(plies.element)
        indices = {c.name: np.full(n, np.nan) for c in self.criteria}
        modes: dict[str, dict[str, FloatArray]] = {}
        for k, name in enumerate(plies.material_names):
            allow = self.allowables.get(name)
            rows = np.nonzero(plies.material == k)[0]
            if allow is None or not len(rows):
                continue
            states = self._stress_states(name, plies, rows)
            gm = self.material_factor.get(name, 1.0)
            for c in self.criteria:
                # the worst sub-ply per row (NaN-aware: unrated stays NaN)
                idx = np.fmax.reduce([c.index(s, allow) for s in states])
                indices[c.name][rows] = gm * idx
                per = [c.modes(s, allow) for s in states]
                for mode in per[0]:
                    v = np.fmax.reduce([m[mode] for m in per])
                    modes.setdefault(c.name, {}).setdefault(mode, np.full(n, np.nan))[rows] = (
                        gm * v)
        for c in self.criteria:
            modes.setdefault(c.name, {c.name: indices[c.name]})
        for cls, names in ((FF, FIBRE_MODES), (IFF, INTER_FIBRE_MODES)):
            parts = {f"{c}.{m}": v for c, ms in modes.items() for m, v in ms.items()
                     if m in names}
            if parts:
                indices[cls] = np.fmax.reduce(list(parts.values()))
                modes[cls] = parts
        return FailureResults(plies, indices, modes)
