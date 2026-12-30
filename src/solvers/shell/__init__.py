"""Shell FE solvers behind one interface (Adapter + Strategy).

Every solver takes the same :class:`ShellCase` and returns a :class:`ShellResult`:

* :class:`ShellFemSolver`  shell-fem in process (static solve, stress recovery, buckling).
* :class:`CalculixSolver`  composite S8R/S6 decks, ``ccx`` and its ``.dat`` tables.
* :class:`NastranSolver`   fixed-field Nastran bulk decks and the ``.f06``.

The writers, readers and runners are shell-fem's (``shell_fem.simulation_runner.backends``),
imported here, not copied: they are shell-fem's local verification against proven codes, so
under the shared standard's external-codes rule they have one owner and tidalshell maps its
case and result types onto them (``docs/solver_adapters.md``). External solvers always write
their deck and return ``SKIPPED`` when the program is not installed.
"""

from shell_fem import (
    CalculiXDeckWriter,
    CalculiXResultReader,
    NastranDeckWriter,
    NastranF06Reader,
    NastranFieldFormatter,
    ProcessRunner,
    UnsupportedFeatureError,
)
from shell_fem.simulation_runner.backends import (
    GLOBAL_COMPONENTS,
    MATERIAL_COMPONENTS,
    CalculiXDeck,
    DeckCatalogue,
    NastranDeck,
    equivalent_alphas,
    equivalent_nodal_forces,
    equivalent_thermal_load,
    gauss2_heights,
)

from ..contract import SolverRegistry
from .base import ShellCase, ShellResult, ShellSolver, SolverStatus
from .solvers import (
    CalculixSolver,
    NastranSolver,
    ShellFemSolver,
    to_analysis_model,
    to_shell_result,
)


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
    "to_analysis_model",
    "to_shell_result",
]
