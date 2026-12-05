"""End-to-end solver validation with MYSTRAN (skipped when the executable is unavailable)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tidalshell.composite.materials import (
    CLT,
    IsotropicMaterial,
    LayupLibrary,
    OrthotropicMaterial,
    Ply,
)
from tidalshell.composite.properties import (
    ElementProperties,
    MaterialCard,
    ShellProperty,
)
from tidalshell.core.interfaces import LoadCaseSource, Subcase
from tidalshell.export.bdf import BdfDeck, ExportModel
from tidalshell.export.fields import small_card
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.mesh.shell import ShellMesh
from tidalshell.solvers.runner import MYSTRAN_DIALECT, MystranRunner, SolverDialect
from tidalshell.structure import FeatureTable

RUNNER = MystranRunner()
pytestmark = [pytest.mark.solver,
              pytest.mark.skipif(not RUNNER.available, reason="MYSTRAN not available")]

L, B, T, P = 1.0, 0.1, 0.004, 10.0  # strip length, width, thickness, tip load


@dataclass(frozen=True)
class TipForce(LoadCaseSource):
    nodes: tuple[int, ...]  # 1-based ids
    total: float

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(1, "TIP", 7)]

    def bulk_lines(self) -> Sequence[str]:
        f = self.total / len(self.nodes)
        out: list[str] = []
        for n in self.nodes:
            out.extend(small_card(["FORCE", 7, n, 0, f, 0.0, 1.0, 0.0]))
        return out


def strip_mesh(nz: int = 40, nx: int = 4, across: bool = False) -> ShellMesh:
    """Cantilever strip in the x-z plane (span along z, normal along y).

    ``across=True`` numbers every element so that G1->G2 runs across the strip (x), giving
    a material angle of about 90 deg between the element edge and the span axis.
    """
    xs = np.linspace(0.0, B, nx + 1)
    zs = np.linspace(0.0, L, nz + 1)
    xyz = np.array([[x, 0.0, z] for z in zs for x in xs])

    def nid(i: int, k: int) -> int:
        return k * (nx + 1) + i

    quads = []
    for k in range(nz):
        for i in range(nx):
            a, b, c, d = nid(i, k), nid(i, k + 1), nid(i + 1, k + 1), nid(i + 1, k)
            quads.append([a, d, c, b] if across else [a, b, c, d])
    q = np.asarray(quads, dtype=np.int64)
    n = q.shape[0]
    root = np.arange(nx + 1, dtype=np.int32)
    return ShellMesh(xyz, q, np.zeros(n, np.int32), np.zeros(n, np.int32),
                     np.zeros(n, np.int32), np.full(n, -1, np.int8), zs, root)


def run_strip(tmp: Path, mesh: ShellMesh, material: object, ply_angle: float,
              dialect: SolverDialect) -> float:
    lib = LayupLibrary({"m": material}, {})  # type: ignore[dict-item]
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    homo = isinstance(material, IsotropicMaterial)
    props = ElementProperties(
        np.ones(mesh.n_elements, np.int32), axes.theta_deg, np.full(mesh.n_elements, T),
        np.zeros(mesh.n_elements), (ShellProperty(1, "strip", (Ply("m", T, ply_angle),), homo),),
        (MaterialCard(1, lib.material("m")),))
    tip = tuple(int(i) + 1 for i in np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0])
    deck = BdfDeck(extra_params=dialect.extra_params)
    deck.write(ExportModel(mesh, props), tmp, [TipForce(tip, P)])
    res = RUNNER.run(tmp / "model_static.bdf").raise_on_failure()
    disp = res.read_op2().displacements[1]
    nodes = disp.node_gridtype[:, 0]
    return float(np.mean(disp.data[0, np.isin(nodes, tip), 1]))


def test_isotropic_cantilever_matches_beam_theory(tmp_path: Path) -> None:
    mat = IsotropicMaterial("m", 70e9, 0.0, 2700.0)
    delta = run_strip(tmp_path, strip_mesh(), mat, 0.0, MYSTRAN_DIALECT)
    expected = P * L**3 / (3 * 70e9 * B * T**3 / 12)
    assert delta == pytest.approx(expected, rel=0.01)


UD = OrthotropicMaterial("m", 41.8e9, 14.0e9, 0.28, 5.47e9, 1915.0)


def _strip_flexibility(fibre_angle: float) -> float:
    """Tip deflection from CLT with the fibres at ``fibre_angle`` from the span: a narrow strip
    is free of transverse moment, so its bending stiffness is b / d11 with d = D^-1."""
    lam = CLT(LayupLibrary({"m": UD}, {})).laminate([Ply("m", T, fibre_angle)])
    d11 = np.linalg.inv(lam.d)[0, 0]
    return P * L**3 / (3 * B / d11)


@pytest.mark.parametrize("ply_angle", [0.0, 90.0])
def test_composite_orientation_uses_theta(tmp_path: Path, ply_angle: float) -> None:
    """Elements numbered across the strip (G1->G2 across, THETA ~ 90 deg): the solver must add
    THETA to the ply angle so the fibres sit at ``ply_angle`` from the span axis. Specially
    orthotropic plies (no bend-twist coupling) must match CLT."""
    delta = run_strip(tmp_path, strip_mesh(across=True), UD, ply_angle, MYSTRAN_DIALECT)
    assert delta == pytest.approx(_strip_flexibility(ply_angle), rel=0.02)
    if ply_angle == 90.0:  # fibres across: about E1/E2 softer than along
        assert delta > 2.0 * _strip_flexibility(0.0)


def test_off_axis_ply_within_clt_bounds(tmp_path: Path) -> None:
    """A 30 deg ply couples bending and twist (D16 != 0). The clamped root restrains the
    coupled twist, so the strip lies between the free-twist limit (b / d11) and the fully
    restrained limit (b D11) - and well away from both principal orientations."""
    lam = CLT(LayupLibrary({"m": UD}, {})).laminate([Ply("m", T, 30.0)])
    free = P * L**3 / (3 * B / np.linalg.inv(lam.d)[0, 0])
    restrained = P * L**3 / (3 * B * lam.d[0, 0])
    delta = run_strip(tmp_path, strip_mesh(across=True), UD, 30.0, MYSTRAN_DIALECT)
    assert restrained < delta < free
    assert _strip_flexibility(0.0) * 1.2 < delta < _strip_flexibility(90.0) * 0.8


# ----------------------------------------------------------------------------- blade (slow)
@pytest.fixture(scope="module")
def blade_runs(model, tmp_path_factory):  # type: ignore[no-untyped-def]
    from bem import ThinAerofoilCpProvider

    from tidalshell.aero.pipeline import HydroLoadPipeline
    from tidalshell.aero.polars import AnalyticPolarSource
    from tidalshell.app import create_exporter, default_loads

    out = tmp_path_factory.mktemp("mystran_blade")
    hydro = HydroLoadPipeline(AnalyticPolarSource(), ThinAerofoilCpProvider()).run(
        model.geometry, model.dag.table, model.mesh, model.params.aero)
    create_exporter(MYSTRAN_DIALECT).export(model, out, default_loads(model, hydro.load_cases()))
    static = RUNNER.run(out / "model_static.bdf").raise_on_failure()
    modal = RUNNER.run(out / "model_modal.bdf").raise_on_failure()
    return hydro, static, modal


@pytest.mark.slow
def test_blade_reactions_balance_applied_loads(model, blade_runs) -> None:  # type: ignore[no-untyped-def]
    from tidalshell.export.bdf import node_masses

    hydro, static, _ = blade_runs
    op2 = static.read_op2()
    m = model.mesh
    a = model.params.aero
    masses = node_masses(m, model.properties)
    omega = a.tsr * a.velocity / (model.geometry.hub_radius + model.geometry.span)
    r = m.xyz + np.array([0.0, 0.0, model.geometry.hub_radius])
    r[:, 1] = 0.0
    e = hydro.pressure.element_ids - 1
    applied = {
        1: (masses[:, None] * omega**2 * r).sum(0),  # centrifugal (RFORCE)
        2: (-hydro.pressure.gauge_pressure[:, None] * m.normals()[e]
            * m.areas()[e][:, None]).sum(0),  # PLOAD4
        3: np.array([0.0, 0.0, -masses.sum() * a.gravity]),  # GRAV
    }
    applied[4] = applied[1] + applied[2] + applied[3]  # LOAD combination
    for sc, f in applied.items():
        nodal = op2.spc_forces[sc].data[0, :, :3].astype(np.float64)
        reaction = nodal.sum(0)
        # Two precision limits, both far below any modelling error:
        # * OP2 results are single precision: a sum of nodal reactions is exact only to about
        #   eps32 * sum|reaction| (cancellation between large opposite nodal forces);
        # * small-field (8-character) cards such as PCOMP NSM carry ~6 significant digits, so
        #   the solver's loads differ from ours by up to ~1e-5 relative.
        bound = (4 * np.finfo(np.float32).eps * np.abs(nodal).sum(0)
                 + 1e-5 * np.abs(f) + 1e-9)
        residual = np.abs(reaction + f)
        assert np.all(residual <= bound), f"subcase {sc}: residual {residual} > {bound}"


@pytest.mark.slow
def test_blade_modes_against_beam(model, blade_runs) -> None:  # type: ignore[no-untyped-def]
    """First flapwise mode within 10 % of the Euler-Bernoulli beam from our section
    properties (weak principal axis). The edgewise comparison is an open item (shell 23 %
    below the uncoupled beam) and is reported, not asserted."""
    from tidalshell.section.beam import cantilever_frequencies

    _, _, modal = blade_runs
    f = modal.eigenfrequencies()
    sp = model.section_properties()
    beam = cantilever_frequencies([s.z for s in sp], [s.ei_2 for s in sp],
                                  [s.mass_per_length for s in sp], 1)
    assert f[0] == pytest.approx(beam[0], rel=0.10)
    assert len(f) >= 10 and all(np.diff(f) >= 0)


@dataclass(frozen=True)
class TipCompression(LoadCaseSource):
    nodes: tuple[int, ...]  # 1-based ids
    total: float

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(1, "COMPRESSION", 7)]

    def bulk_lines(self) -> Sequence[str]:
        f = self.total / len(self.nodes)
        out: list[str] = []
        for n in self.nodes:
            out.extend(small_card(["FORCE", 7, n, 0, f, 0.0, 0.0, -1.0]))
        return out


def test_linear_buckling_matches_euler(tmp_path: Path) -> None:
    """SOL 105 on a clamped strip under tip compression: the buckling factors are the Euler
    loads P_cr = (2k - 1)^2 pi^2 EI / (4 L^2) over the applied load (k = 1, 2)."""
    if not RUNNER.available:
        pytest.skip("MYSTRAN not available")
    mesh = strip_mesh()
    mat = IsotropicMaterial("m", 70e9, 0.0, 2700.0)
    lib = LayupLibrary({"m": mat}, {})
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    props = ElementProperties(
        np.ones(mesh.n_elements, np.int32), axes.theta_deg, np.full(mesh.n_elements, T),
        np.zeros(mesh.n_elements), (ShellProperty(1, "strip", (Ply("m", T, 0.0),), True),),
        (MaterialCard(1, lib.material("m")),))
    tip = tuple(int(i) + 1 for i in np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0])
    deck = BdfDeck(extra_params=MYSTRAN_DIALECT.extra_params, buckling_load=7, n_buckling=2)
    deck.write(ExportModel(mesh, props), tmp_path, [TipCompression(tip, P)])
    res = RUNNER.run(tmp_path / "model_buckling.bdf").raise_on_failure()
    ei = 70e9 * B * T**3 / 12
    euler = [(2 * k - 1) ** 2 * np.pi**2 * ei / (4 * L**2) / P for k in (1, 2)]
    assert res.buckling_factors() == pytest.approx(euler, rel=5e-3)
