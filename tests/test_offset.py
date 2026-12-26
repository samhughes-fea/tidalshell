"""Shell offsets: walls referenced to the OML (nodes on the outer face, laminate inwards).

A thick tube (t / R = 0.13) meshed on its OUTER radius with the laminate offset inwards. An
offset shell keeps each facet's width at its reference surface (R_o) while its material sits
at R_m = R_o - t / 2, so on a convex section it carries R_o / R_m times the material and is
stiffer than the thick tube: rotation ratio R_m / R_o = 0.933 (the OML convention's area
over-count, shared with NuMAD/ANSYS models and PreComp's contour lengths). Ignoring the
offset gives 0.81, a reversed offset 0.77. The mid-surface model (nodes at R_m, no offset)
is the control: the thick tube within 1 %.
Checked for both Nastran paths (PSHELL with element ZOFFS, PCOMP with Z0) and Abaqus.
CalculiX gives 0.875: its bricks overlap where neighbouring facets meet at an angle, which adds
about t / 2R again (shell-fem's CalculiXDeckWriter). That is 7 % on this tube and small on a
blade, whose offsets are its spar caps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from tidalshell.composite.materials import IsotropicMaterial, Ply
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.core.features import FeatureTable
from tidalshell.export.abaqus import AbaqusDeckWriter
from tidalshell.export.bdf import BdfDeck, ExportModel
from tidalshell.export.ccx import CcxDeckWriter, ccx_load_cases
from tidalshell.loads.cards import NodalForceLoad
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.solvers.runner import MYSTRAN_DIALECT, AbaqusRunner, CcxRunner, MystranRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import closed_section_benchmark as bench

pytestmark = pytest.mark.solver

RO, TH = 0.15, 0.02
E, NU = 70e9, 0.3
M0 = 1.0e4
MAT = IsotropicMaterial("al", E, NU, 2700.0)


def _model(composite: bool) -> tuple[object, ElementProperties, object, NodalForceLoad]:
    mesh = bench.extrude(bench.tube(r=RO, n=48))
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    plies = (Ply("al", TH / 2), Ply("al", TH / 2)) if composite else (Ply("al", TH),)
    prop = ShellProperty(1, "wall", plies, not composite, offset=0.5)
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, TH),
                              np.full(n, 2700.0 * TH), (prop,), (MaterialCard(1, MAT),))
    tip = np.nonzero(np.isclose(mesh.xyz[:, 2], bench.L))[0]
    load = NodalForceLoad(tip, NodalForceLoad.pure_moment(mesh.xyz, tip, M0, 0.0), 201, "MX", 5)
    return mesh, props, axes, load


def _theory(z: float, offset_shell: bool = True) -> float:
    """Thick-tube rotation, times R_m / R_o for the offset shell's area over-count."""
    ri = RO - TH
    rot = M0 * z / (E * np.pi * (RO**4 - ri**4) / 4)
    return rot * (RO - TH / 2) / RO if offset_shell else rot


@pytest.mark.skipif(not MystranRunner().available, reason="MYSTRAN not available")
@pytest.mark.parametrize("composite", [False, True], ids=["pshell", "pcomp"])
def test_mystran_offset_tube(tmp_path: Path, composite: bool) -> None:
    mesh, props, _, load = _model(composite)
    BdfDeck(extra_params=MYSTRAN_DIALECT.extra_params).write(
        ExportModel(mesh, props), tmp_path, [load])  # type: ignore[arg-type]
    st = MystranRunner().run(tmp_path / "model_static.bdf").raise_on_failure().read_op2()
    d = st.displacements[5]
    nid = d.node_gridtype[:, 0]
    keep = nid <= mesh.n_nodes  # type: ignore[attr-defined]
    z = float(mesh.stations[-3])  # type: ignore[attr-defined]
    rot = bench.tip_rotation(mesh.xyz[nid[keep] - 1], d.data[0][keep, :3], z)[0]  # type: ignore[attr-defined]
    assert rot == pytest.approx(_theory(z), rel=0.02)


@pytest.mark.skipif(not CcxRunner().available, reason="CalculiX not available")
def test_calculix_offset_tube_is_too_stiff_by_half_t_over_r(tmp_path: Path) -> None:
    mesh, props, axes, load = _model(True)
    nodes = range(mesh.n_nodes)  # type: ignore[attr-defined]
    deck = CcxDeckWriter().write(tmp_path / "t.inp", mesh, props, axes,  # type: ignore[arg-type]
                                 ccx_load_cases([load], (0.0, 0.0, 0.0)), modal=False,
                                 print_nodes=nodes)
    u = CcxRunner(threads=1).run(deck).raise_on_failure().displacements()[0]
    z = float(mesh.stations[-3])  # type: ignore[attr-defined]
    rot = bench.tip_rotation(mesh.xyz, np.array([u[i + 1] for i in nodes]), z)[0]  # type: ignore[attr-defined]
    assert rot == pytest.approx(_theory(z) * (RO - TH / 2) / RO, rel=0.01)


@pytest.mark.skipif(not AbaqusRunner().available, reason="Abaqus not available")
def test_abaqus_offset_tube(tmp_path: Path) -> None:
    mesh, props, axes, load = _model(True)
    inp = AbaqusDeckWriter().write(
        tmp_path / "t.inp", mesh, props, axes,  # type: ignore[arg-type]
        ccx_load_cases([load], (0.0, 0.0, 0.0)), modal=False)
    labels, frames = AbaqusRunner(cpus=1, memory="2gb").run(inp, timeout=1800
                                                           ).raise_on_failure().mode_shapes()
    u = dict(zip(labels, frames[-1], strict=True))
    uu = np.array([u[i + 1] for i in range(mesh.n_nodes)])  # type: ignore[attr-defined]
    z = float(mesh.stations[-3])  # type: ignore[attr-defined]
    rot = bench.tip_rotation(mesh.xyz, uu, z)[0]  # type: ignore[attr-defined]
    assert rot == pytest.approx(_theory(z), rel=0.02)


@pytest.mark.skipif(not MystranRunner().available, reason="MYSTRAN not available")
def test_mid_surface_control_tube(tmp_path: Path) -> None:
    """Nodes on the mid-radius, no offset: the thick tube itself."""
    mesh = bench.extrude(bench.tube(r=RO - TH / 2, n=48))
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, TH),
                              np.full(n, 2700.0 * TH),
                              (ShellProperty(1, "wall", (Ply("al", TH),), True),),
                              (MaterialCard(1, MAT),))
    tip = np.nonzero(np.isclose(mesh.xyz[:, 2], bench.L))[0]
    load = NodalForceLoad(tip, NodalForceLoad.pure_moment(mesh.xyz, tip, M0, 0.0), 201, "MX", 5)
    BdfDeck(extra_params=MYSTRAN_DIALECT.extra_params).write(ExportModel(mesh, props), tmp_path,
                                                             [load])
    st = MystranRunner().run(tmp_path / "model_static.bdf").raise_on_failure().read_op2()
    d = st.displacements[5]
    nid = d.node_gridtype[:, 0]
    keep = nid <= mesh.n_nodes
    z = float(mesh.stations[-3])
    rot = bench.tip_rotation(mesh.xyz[nid[keep] - 1], d.data[0][keep, :3], z)[0]
    assert rot == pytest.approx(_theory(z, offset_shell=False), rel=0.015)
