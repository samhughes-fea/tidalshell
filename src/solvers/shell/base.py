"""The shell family: one solver-independent shell case in, one shell result out.

A :class:`ShellCase` is a shell-fem mesh with its laminates, supports and one load case.
Every shell solver (shell-fem in process, Nastran, CalculiX) takes the same case object,
so the codes see the same model node for node.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from laminate_constitutive_model.laminate_mechanics import Laminate
from shell_fem.pre_processing.containers.boundary_conditions import BoundaryConditions
from shell_fem.pre_processing.containers.mesh import FEAMesh
from shell_fem.pre_processing.load_library.load_case import LoadCase
from shell_fem.verification.benchmark_stress import ThicknessProfile

from ..contract import ProcessRunner, Solver, SolverStatus, UnsupportedFeatureError

__all__ = [
    "GLOBAL_COMPONENTS",
    "MATERIAL_COMPONENTS",
    "ProcessRunner",
    "ShellCase",
    "ShellResult",
    "ShellSolver",
    "SolverStatus",
    "UnsupportedFeatureError",
    "gauss2_heights",
    "normalised_shape",
]

GLOBAL_COMPONENTS = ("sxx", "syy", "txy", "tyz", "txz")
MATERIAL_COMPONENTS = ("s11", "s22", "t12", "t23", "t13")


@dataclass
class ShellCase:
    """Solver-independent description of one linear static analysis.

    ``buckling_modes`` > 0 also asks for that many linear buckling load factors of
    ``load_case`` (lowest first) and their mode shapes; a solver that cannot run
    buckling raises ``UnsupportedFeatureError``.
    """

    mesh: FEAMesh
    boundary_conditions: BoundaryConditions
    load_case: LoadCase
    title: str = "laminate_model"
    monitor_elements: tuple[int, ...] = ()
    buckling_modes: int = 0


@dataclass
class ShellResult:
    solver: str
    status: SolverStatus
    displacements: dict[int, np.ndarray] = field(default_factory=dict)
    stress_profiles: dict[int, dict[str, ThicknessProfile]] = field(default_factory=dict)
    runtime: float = 0.0
    message: str = ""
    files: dict[str, Path] = field(default_factory=dict)
    info: dict[str, object] = field(default_factory=dict)
    buckling_factors: np.ndarray = field(default_factory=lambda: np.zeros(0))
    buckling_shapes: list[dict[int, np.ndarray]] = field(default_factory=list)
    """Per buckling mode, the translations (ux, uy, uz) of each node, scaled so the largest is 1."""

    @property
    def ok(self) -> bool:
        return self.status is SolverStatus.SUCCESS

    def max_abs_displacement(self, dof: int) -> float:
        values = [abs(v[dof]) for v in self.displacements.values() if np.isfinite(v[dof])]
        return float(max(values)) if values else float("nan")

    def profile(self, element_id: int, frame: str) -> ThicknessProfile | None:
        return self.stress_profiles.get(element_id, {}).get(frame)


class ShellSolver(Solver[ShellCase, ShellResult]):
    """A shell FE code. ``solve`` times the run and converts exceptions into FAILED results."""

    family = "shell"

    def _failed(self, message: str) -> ShellResult:
        return ShellResult(self.name, SolverStatus.FAILED, message=message)


def normalised_shape(translations: Mapping[int, Any]) -> dict[int, np.ndarray]:
    """Node translations scaled so that the largest translation is 1 and that component positive."""
    if not translations:
        return {}
    nodes = list(translations)
    u = np.array([np.asarray(translations[n], dtype=float)[:3] for n in nodes])
    k = int(np.argmax(np.linalg.norm(u, axis=1)))
    c = int(np.argmax(np.abs(u[k])))
    scale = np.linalg.norm(u[k]) * np.sign(u[k, c])
    if scale == 0.0:
        return dict(zip(nodes, u, strict=True))
    return {n: row / scale for n, row in zip(nodes, u, strict=True)}


def gauss2_heights(laminate: Laminate) -> np.ndarray:
    """Two Gauss heights per ply (mid +/- h_k / (2 sqrt 3)), bottom ply first."""
    z = []
    for z_b, z_t in laminate.ply_bounds():
        mid, half = 0.5 * (z_b + z_t), 0.5 * (z_t - z_b)
        z.extend([mid - half / math.sqrt(3.0), mid + half / math.sqrt(3.0)])
    return np.array(z)
