"""shell-fem's solver adapters (native, CalculiX, Nastran) on tidalshell's solver contract.

The adapters are shell-fem's: its local verification against proven codes on the same
model, so under the shared standard's external-codes rule (one adapter, one owner) they
live there and tidalshell imports them. This module only maps a :class:`ShellCase` onto
shell-fem's ``AnalysisModel`` and its ``KernelResult`` back onto a :class:`ShellResult`,
so every shell code sits in the same :class:`~tidalshell.solvers.contract.SolverRegistry`.
"""

from __future__ import annotations

from typing import Any

from shell_fem.simulation_runner.backends import (
    AnalysisModel,
    CalculiXKernelAdapter,
    FEAKernel,
    KernelResult,
    NastranKernelAdapter,
    NativePythonKernelAdapter,
)

from .base import ShellCase, ShellResult, ShellSolver, SolverStatus

__all__ = [
    "CalculixSolver",
    "NastranSolver",
    "ShellFemSolver",
    "to_analysis_model",
    "to_shell_result",
]


def to_analysis_model(case: ShellCase) -> AnalysisModel:
    """The same case as shell-fem's ``AnalysisModel`` (the fields are the same)."""
    return AnalysisModel(
        mesh=case.mesh,
        boundary_conditions=case.boundary_conditions,
        load_case=case.load_case,
        title=case.title,
        monitor_elements=tuple(case.monitor_elements),
        buckling_modes=case.buckling_modes,
    )


def to_shell_result(name: str, result: KernelResult) -> ShellResult:
    """shell-fem's result as a :class:`ShellResult`; the program's version goes in ``info``."""
    info = dict(result.info)
    version = getattr(result, "program_version", "")
    if version:
        info["program_version"] = version
    return ShellResult(
        solver=name,
        status=SolverStatus(result.status.value),
        displacements=result.displacements,
        stress_profiles=result.stress_profiles,
        runtime=result.runtime,
        message=result.message,
        files=result.files,
        info=info,
        buckling_factors=result.buckling_factors,
        buckling_shapes=result.buckling_shapes,
    )


class _ShellFemAdapter(ShellSolver):
    """A :class:`ShellSolver` over one of shell-fem's adapters."""

    adapter: FEAKernel

    def available(self) -> bool:
        return self.adapter.is_available()

    def __getattr__(self, attribute: str) -> Any:
        # writer, reader, runner, executable, work_dir, timeout ... are the adapter's
        if attribute == "adapter":
            raise AttributeError(attribute)
        return getattr(self.adapter, attribute)

    def _execute(self, model: ShellCase) -> ShellResult:
        return to_shell_result(self.name, self.adapter.run(to_analysis_model(model)))


class ShellFemSolver(_ShellFemAdapter):
    """shell-fem in process (``NativePythonKernelAdapter``); takes its ``solver``, ``recoverer``."""

    name = "shell-fem"

    def __init__(self, **options: Any) -> None:
        self.adapter = NativePythonKernelAdapter(**options)


class CalculixSolver(_ShellFemAdapter):
    """CalculiX through shell-fem's ``CalculiXKernelAdapter``; takes its options."""

    name = "calculix"

    def __init__(self, **options: Any) -> None:
        self.adapter = CalculiXKernelAdapter(**options)


class NastranSolver(_ShellFemAdapter):
    """Nastran (or MYSTRAN) through shell-fem's ``NastranKernelAdapter``; takes its options."""

    name = "nastran"

    def __init__(self, **options: Any) -> None:
        self.adapter = NastranKernelAdapter(**options)
