"""What every solver adapter shares, whatever its family (shell FE, section, beam).

An adapter takes one family model and returns one family result. The suite's own tool
(shell-fem, anisotropic-section-model, 1d-fem) is an adapter like the external codes, so
swapping a solver is a registry name, not a code path (``docs/solver_adapters.md``).

* :class:`SolverStatus`: a run succeeded, was skipped (the code is not installed; the
  deck is written) or failed (the message says why).
* :class:`Solver`: template method; :meth:`Solver.solve` times the run and turns an
  exception into a ``FAILED`` result, so one code failing never stops a benchmark.
* :class:`ProcessRunner`: the subprocess seam, substituted in tests.
* :class:`SolverRegistry`: name to factory, built in the composition root.
"""

from __future__ import annotations

import os
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Generic, Protocol, TypeVar


class SolverStatus(Enum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"


class UnsupportedFeatureError(ValueError):
    """The model uses a feature the target code's input cannot express."""


class SolverOutcome(Protocol):
    """What :class:`Solver` needs from a family result: a status, a message and a runtime."""

    status: SolverStatus
    message: str
    runtime: float


ModelT = TypeVar("ModelT")
ResultT = TypeVar("ResultT", bound=SolverOutcome)


class Solver(ABC, Generic[ModelT, ResultT]):
    """One code of one family. Subclasses implement :meth:`_execute` and :meth:`_failed`."""

    name = "solver"
    family = "generic"

    def available(self) -> bool:
        """True when the code can run here (always, for an in-process tool)."""
        return True

    @abstractmethod
    def _execute(self, model: ModelT) -> ResultT:
        """Run the analysis; fill everything except ``runtime``."""

    @abstractmethod
    def _failed(self, message: str) -> ResultT:
        """A ``FAILED`` result of this family carrying ``message``."""

    def solve(self, model: ModelT) -> ResultT:
        start = time.perf_counter()
        try:
            result = self._execute(model)
        except Exception as exc:
            result = self._failed(f"{type(exc).__name__}: {exc}")
        result.runtime = time.perf_counter() - start
        return result


class ProcessRunner:
    """Thin wrapper over subprocess so external execution can be substituted in tests."""

    def run(
        self, args: Sequence[str], cwd: Path, timeout: float, env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run ``args`` in ``cwd``; ``env`` (if given) is added to the inherited environment."""
        full_env = None if env is None else {**os.environ, **env}
        return subprocess.run(
            list(args),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=full_env,
        )


SolverT = TypeVar("SolverT")


class SolverRegistry(Generic[SolverT]):
    """Name to factory, so a new code plugs in without touching callers."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., SolverT]] = {}

    def register(self, name: str, factory: Callable[..., SolverT]) -> None:
        self._factories[name.lower()] = factory

    def create(self, name: str, **options: object) -> SolverT:
        try:
            factory = self._factories[name.lower()]
        except KeyError as exc:
            raise KeyError(
                f"Unknown solver '{name}'. Registered: {', '.join(self._factories)}"
            ) from exc
        return factory(**options)

    def names(self) -> list[str]:
        return list(self._factories)
