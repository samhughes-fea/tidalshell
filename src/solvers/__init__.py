"""Solver runners and adapters.

shell-fem is the production solver for the kernel mesh
(:mod:`tidalshell.solvers.shellfem`). Nastran, MYSTRAN and CalculiX stay the
benchmark set (:mod:`tidalshell.solvers.runner`). Gmsh stays the comparison
remesher. One blade and one load case share
:class:`tidalshell.results.record.ResultRecord`.

:mod:`tidalshell.solvers.contract` is the interface every solver adapter shares, and
:mod:`tidalshell.solvers.shell` the shell family on it (shell-fem, CalculiX, Nastran,
moved from shell-fem). The plan that brings the blade decks, the section codes and
OpenFAST onto it is ``docs/solver_adapters.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contract import SolverRegistry, SolverStatus
from .runner import (
    MYSTRAN_DIALECT,
    NASTRAN_DIALECT,
    AbaqusResult,
    AbaqusRunner,
    CcxResult,
    CcxRunner,
    MystranRunner,
    NastranRunner,
    SolverDialect,
    SolverError,
    SolverResult,
    SolverRunner,
)
from .shellfem import ShellFemCase, ShellFemRun, ShellFemRunner, kinematics_model

if TYPE_CHECKING:
    from .shell import ShellSolver, shell_solvers

__all__ = [
    "MYSTRAN_DIALECT",
    "NASTRAN_DIALECT",
    "AbaqusResult",
    "AbaqusRunner",
    "CcxResult",
    "CcxRunner",
    "MystranRunner",
    "NastranRunner",
    "ShellFemCase",
    "ShellFemRun",
    "ShellFemRunner",
    "ShellSolver",
    "SolverDialect",
    "SolverError",
    "SolverRegistry",
    "SolverResult",
    "SolverRunner",
    "SolverStatus",
    "kinematics_model",
    "shell_solvers",
]


def __getattr__(name: str) -> Any:
    """The shell family's names, loaded on first use: it needs the suite extra."""
    if name in ("ShellSolver", "shell_solvers"):
        from . import shell

        return getattr(shell, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
