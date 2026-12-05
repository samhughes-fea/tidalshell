"""Shell FE solvers behind one interface (Adapter + Strategy).

Every solver takes the same :class:`ShellCase` and returns a :class:`ShellResult`:

* :class:`ShellFemSolver`  shell-fem in process (static solve, stress recovery, buckling).
* :class:`CalculixSolver`  writes an Abaqus-style ``.inp`` deck (composite S8R/S6 shells),
                           runs ``ccx`` and parses the ``.dat`` tables.
* :class:`NastranSolver`   writes a fixed-field MSC/NX Nastran bulk deck (GRID, CQUAD4,
                           CTRIA3, CQUAD8, PCOMP, MAT8, ...), runs ``nastran`` and
                           parses the ``.f06``.

External solvers always write their deck. When the executable is not installed they
return status ``SKIPPED`` (with the deck path) instead of raising, so a benchmark run
completes on any machine. External decks use their solver's own shell formulation, so
enriched kinematics (full RZT, full layerwise) are a shell-fem-only feature.

Moved from shell-fem's ``simulation_runner.backends`` (2026-12-04): writing and running
other codes is the orchestrator's job (``docs/solver_adapters.md``). The blade decks of
:mod:`tidalshell.export` join this interface in step 3 of that plan.
"""

from ..contract import SolverRegistry
from .base import (
    GLOBAL_COMPONENTS,
    MATERIAL_COMPONENTS,
    ProcessRunner,
    ShellCase,
    ShellResult,
    ShellSolver,
    SolverStatus,
    UnsupportedFeatureError,
    gauss2_heights,
)
from .calculix import CalculiXDeck, CalculiXDeckWriter, CalculiXResultReader, CalculixSolver
from .decks import (
    DeckCatalogue,
    equivalent_alphas,
    equivalent_nodal_forces,
    equivalent_thermal_load,
)
from .nastran import (
    NastranDeck,
    NastranDeckWriter,
    NastranF06Reader,
    NastranFieldFormatter,
    NastranSolver,
)
from .shellfem import ShellFemSolver


def shell_solvers() -> SolverRegistry[ShellSolver]:
    """A registry of every shell solver: ``shell-fem``, ``calculix``, ``nastran``."""
    registry: SolverRegistry[ShellSolver] = SolverRegistry()
    registry.register(ShellFemSolver.name, ShellFemSolver)
    registry.register(CalculixSolver.name, CalculixSolver)
    registry.register(NastranSolver.name, NastranSolver)
    return registry


__all__ = [
    "GLOBAL_COMPONENTS",
    "MATERIAL_COMPONENTS",
    "CalculiXDeck",
    "CalculiXDeckWriter",
    "CalculiXResultReader",
    "CalculixSolver",
    "DeckCatalogue",
    "NastranDeck",
    "NastranDeckWriter",
    "NastranF06Reader",
    "NastranFieldFormatter",
    "NastranSolver",
    "ProcessRunner",
    "ShellCase",
    "ShellFemSolver",
    "ShellResult",
    "ShellSolver",
    "SolverStatus",
    "UnsupportedFeatureError",
    "equivalent_alphas",
    "equivalent_nodal_forces",
    "equivalent_thermal_load",
    "gauss2_heights",
    "shell_solvers",
]
