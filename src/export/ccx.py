"""CalculiX (ccx) input decks: an independent second solver for cross-checking.

The deck is written by shell-fem's CalculiX writer, the suite's one adapter to CalculiX
(G-0024), so this module needs the ``suite`` extra. The mesh, laminates, material axes and
loads become a shell-fem mesh (:mod:`tidalshell.export.shellfem_mesh`), the model shell-fem
itself would solve, and each load case becomes a linear static (or buckling) step followed by a
vibration step. Quads are written as S8R and triangles as S6, with mid-side nodes on straight
edges. What CalculiX does to a composite shell, and what the writer does about it (plane
stress, repeated section cards, the error on curved offset walls), is in shell-fem's
``CalculiXDeckWriter``.

No rigid loading fixture (RBE2) is offered: CalculiX 2.23 rejects rigid MPCs (``*RIGID BODY``,
``*KINEMATIC``) on shell nodes, and a linear ``*EQUATION`` rigid link to shell nodes is
silently wrong on closed sections (a cantilever tube becomes ~3x stiffer, as if its tip could
not rotate; ``scripts/closed_section_benchmark.py``). Moments are applied as statically
equivalent nodal forces instead (:meth:`tidalshell.loads.cards.NodalForceLoad.pure_moment`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..composite.properties import ElementProperties
from ..core.types import FloatArray
from ..mesh.axes import MaterialAxes
from ..mesh.shell import ShellMesh
from .abaqus import AbaqusDeckWriter, merge_layers, to_s8r
from .steps import CcxLoadCase, ccx_load_cases

__all__ = ["CcxDeckWriter", "CcxLoadCase", "ccx_load_cases", "merge_layers", "to_s8r"]


class CcxDeckWriter:
    """Writes ``<name>.inp`` for CalculiX from the same mesh/properties as the Nastran deck.

    ``buckling`` > 0: the load cases become ``*BUCKLE`` steps extracting this many buckling
    factors (their loads are the reference load), instead of ``*STATIC`` steps. MYSTRAN has no
    composite buckling (PCOMP differential stiffness). ``dialect="abaqus"`` is deprecated: use
    :class:`~tidalshell.export.abaqus.AbaqusDeckWriter`.
    """

    def __init__(self, n_modes: int = 20, buckling: int = 0, dialect: str = "calculix",
                 eigensolver: str = "lanczos", max_frequency: float | None = None) -> None:
        if dialect not in ("calculix", "abaqus"):
            raise ValueError(f"unknown dialect {dialect!r}")
        self.n_modes, self.buckling = n_modes, buckling
        self._abaqus: AbaqusDeckWriter | None = None
        if dialect == "abaqus":
            warnings.warn('CcxDeckWriter(dialect="abaqus") is deprecated: use '
                          "tidalshell.export.abaqus.AbaqusDeckWriter", DeprecationWarning,
                          stacklevel=2)
            self._abaqus = AbaqusDeckWriter(n_modes, buckling, eigensolver, max_frequency)

    def write(self, path: str | Path, mesh: ShellMesh, props: ElementProperties,
              axes: MaterialAxes, loads: Sequence[CcxLoadCase], modal: bool = True,
              print_nodes: Sequence[int] = (), modal_print_nodes: Sequence[int] = (),
              midside: FloatArray | None = None, *, quadratic: bool = True) -> Path:
        """``print_nodes`` (0-based corner nodes) get their displacements printed per load
        step, ``modal_print_nodes`` per mode. Each static step also prints the root reaction,
        and the first one the total structural mass. ``midside`` and ``quadratic`` are
        deprecated: the deck has 8- and 6-node shells with straight edges either way."""
        if self._abaqus is not None:
            return self._abaqus.write(path, mesh, props, axes, loads, modal, midside,
                                      quadratic=quadratic)
        if midside is not None or not quadratic:
            warnings.warn("midside and quadratic are deprecated and ignored: a CalculiX deck has "
                          "quadratic shells with straight edges", DeprecationWarning, stacklevel=2)
        from .shellfem_mesh import fea_mesh, load_case, root_clamp, shell_fem_backends

        path = Path(path)
        deck = shell_fem_backends().CalculiXDeckWriter().write_steps(
            fea_mesh(mesh, props, axes), root_clamp(mesh), [load_case(c) for c in loads],
            path.parent, path.stem, frequency_modes=self.n_modes if modal else 0,
            buckling_modes=self.buckling, print_nodes=(np.asarray(print_nodes, int) + 1).tolist(),
            mode_print_nodes=(np.asarray(modal_print_nodes, int) + 1).tolist())
        return Path(deck.path)
