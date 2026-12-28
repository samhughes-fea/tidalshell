"""shell-fem is the production solver for the kernel mesh (C4 / D7).

Nastran, MYSTRAN, CalculiX and Gmsh stay importable. The kernel submodule pin is
the v0.9.19 release (blunt noses that don't fold, overlays that keep every region), on
top of the v0.9.18 release (decision 0052's sizing rules; windIO caps, cap gauges and layer
extents; ply edges close to a mesh line), on top of the v0.9.15 release (the medial
trailing edge as the kernel default, asked for as pinch here; v0.9.14
section-jet sensitivities and the CR17 removals; v0.9.13 section jet
regions and wall-gauge rates; v0.9.12 the blade field,
section probe and jet, the mesh probe;
earlier #267, #272, #274, #278, #280, #261 and #263; #195 chord points; #182
chord_directions; #173, #174 and #185 for the partition mesher),
``409af5f466dd0f915c2b24a73293fd9b9ab2617e``. This test does not recompute the
2 % convergence series.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tidalshell.app import create_builder, create_solver
from tidalshell.geometry.comparison import comparison_shell_mesh
from tidalshell.loads.cards import GravityLoad
from tidalshell.params import ModelParams
from tidalshell.solvers.runner import CcxRunner, MystranRunner, NastranRunner
from tidalshell.solvers.shellfem import ShellFemRunner

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_solvers_stay() -> None:
    assert MystranRunner and NastranRunner and CcxRunner and comparison_shell_mesh


def test_kernel_pin_stays() -> None:
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD:external/implicit-geometry-kernel"], cwd=ROOT, text=True)
    assert sha.startswith("409af5f466dd0f915c2b24a73293fd9b9ab2617e")


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    mesh = replace(ModelParams().mesh, chord_element_size=1.0, span_element_size=1.0)
    return create_builder(workers=1).build(replace(ModelParams(), mesh=mesh))


@pytest.fixture(scope="module")
def run(model):  # type: ignore[no-untyped-def]
    return ShellFemRunner().solve(model, [GravityLoad()])


def test_deck_and_shell_fem_have_the_same_elements(model, run) -> None:  # type: ignore[no-untyped-def]
    """Each kernel element is the same elements in the decks and in shell-fem: a
    kernel triangle is one CTRIA3 and one shell-fem triangle, not a fan of slivers."""
    parent = np.asarray(model.kernel_parent)
    deck_nodes = np.asarray(model.mesh.element_nodes)
    blade = run.blade
    assert len(blade.source_elements) == len(model.kernel_shell.elements)
    deck_tri = deck_quad = fem_tri = fem_quad = 0
    for src, eids in enumerate(blade.source_elements):
        children = np.flatnonzero(parent == src)
        assert len(eids) == len(children), f"kernel element {src}"
        tri = int(np.count_nonzero(deck_nodes[children, 3] == 0))
        deck_tri += tri
        deck_quad += len(children) - tri
        sizes = [len(blade.mesh.element(int(eid)).node_ids) for eid in eids]
        fem_tri += sizes.count(3)
        fem_quad += sizes.count(4)
    assert (fem_tri, fem_quad) == (deck_tri, deck_quad)
    assert deck_tri > 0 and deck_quad > 0


def test_production_solver_is_shell_fem_on_the_pcomp_assignment(model, run) -> None:  # type: ignore[no-untyped-def]
    assert model.kernel_shell is not None and model.kernel_parent is not None
    assert create_solver().__class__ is ShellFemRunner
    blade = run.blade
    by_pid = {p.pid: p for p in model.properties.properties}
    caps = 0
    for child, src in enumerate(np.asarray(model.kernel_parent)):
        prop = by_pid[int(model.properties.element_pid[child])]
        for eid in blade.source_elements[int(src)]:
            lam = blade.mesh.element(eid).laminate
            assert lam.thickness == pytest.approx(prop.thickness)
            assert lam.offset == pytest.approx(-prop.offset * prop.thickness)
        if prop.offset:
            caps += 1
            assert prop.offset * prop.thickness == pytest.approx(
                float(model.kernel_shell.eccentricity[int(src)]))
    assert caps
    case = run.cases[0]
    assert case.name == "GRAVITY"
    assert np.linalg.norm(case.translation(blade.nodes("root"))) == pytest.approx(0.0, abs=1e-12)
    assert case.translation(blade.nodes("tip"))[2] < 0.0


def test_ribs_and_tip_take_the_kernel_twisted_chord(model) -> None:  # type: ignore[no-untyped-def]
    """Ribs and the tip closure put 0 deg along the kernel's twisted chord at their z
    (kernel ``chord_directions``, decision 0026); skin and webs along span ``+z``."""
    from tidalshell.geometry import KernelShellGeometry

    surface = np.array([model.kernel_shell.surface[int(p)] for p in model.kernel_parent])
    chord = KernelShellGeometry(model.kernel_blade).chord_directions
    x1 = model.axes.x1
    z = model.mesh.centroids()[:, 2]
    for name in ("rib", "tip_closure"):
        sel = surface == name
        assert sel.any(), name
        assert np.allclose(np.linalg.norm(x1[sel], axis=1), 1.0), name
        assert np.allclose(np.einsum("ij,ij->i", x1[sel], chord(z[sel])), 1.0, atol=1e-9), name
    wall = np.isin(surface, ("skin", "web"))
    assert np.all(x1[wall, 2] > 0.0)


def test_production_mesh_is_the_partition_mesher(model) -> None:  # type: ignore[no-untyped-def]
    """Sized by h alone through the partition mesher, the kernel's only mesher since
    v0.9.9 removed the ruled one (#208); no kernel warning fires on the production path."""
    import warnings

    from tidalshell.geometry import KernelShellGeometry

    with warnings.catch_warnings():
        warnings.filterwarnings("error", module="implicit_geometry_kernel")
        part = KernelShellGeometry(model.kernel_blade).shell_mesh(element_size=1.0)
    assert len(part.elements) == len(model.kernel_shell.elements)
