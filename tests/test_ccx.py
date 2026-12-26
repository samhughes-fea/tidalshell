"""CalculiX cross-check: writer + runner validated on closed-form cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from laminate_constitutive_model import integrate_abd

from tidalshell.composite.laminates import laminate_of
from tidalshell.composite.materials import (
    IsotropicMaterial,
    OrthotropicMaterial,
    Ply,
)
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.core.features import FeatureTable
from tidalshell.export.ccx import (
    CcxDeckWriter,
    CcxLoadCase,
    ccx_load_cases,
    merge_layers,
    to_s8r,
)
from tidalshell.mesh.axes import MaterialAxes, MaterialAxisCalculator
from tidalshell.mesh.shell import ShellMesh
from tidalshell.solvers.runner import CcxRunner

RUNNER = CcxRunner(threads=1)
pytestmark = [pytest.mark.solver,
              pytest.mark.skipif(not RUNNER.available, reason="CalculiX not available")]

L, B, T = 1.0, 0.1, 0.004
UD = OrthotropicMaterial("ud", 41.8e9, 14.0e9, 0.28, 5.47e9, 1915.0)


def strip(nz: int = 20, nx: int = 2, across: bool = False) -> ShellMesh:
    """Strip in the x-z plane, span along z. ``across`` puts G1->G2 across the strip."""
    xs, zs = np.linspace(0, B, nx + 1), np.linspace(0, L, nz + 1)
    xyz = np.array([[x, 0.0, z] for z in zs for x in xs])
    quads = []
    for k in range(nz):
        for i in range(nx):
            a, b = k * (nx + 1) + i, (k + 1) * (nx + 1) + i
            quads.append([a, a + 1, b + 1, b] if across else [a, b, b + 1, a + 1])
    q = np.asarray(quads)
    n = len(q)
    return ShellMesh(xyz, q, np.zeros(n, np.int32), np.zeros(n, np.int32),
                     np.zeros(n, np.int32), np.full(n, -1, np.int8), zs,
                     np.arange(nx + 1, dtype=np.int32))


def props_for(mesh: ShellMesh, material: object, angle: float
              ) -> tuple[ElementProperties, MaterialAxes]:
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "s", (Ply(material.name, T, angle),)),),  # type: ignore[attr-defined]
                              (MaterialCard(1, material),))  # type: ignore[arg-type]
    return props, axes


def run_udl(tmp: Path, mesh: ShellMesh, material: object, angle: float, q: float) -> float:
    """Uniform pressure q (Nastran sign: along +normal); returns the mean tip deflection in y."""
    tmp.mkdir(parents=True, exist_ok=True)
    props, axes = props_for(mesh, material, angle)
    tip = [int(i) for i in np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0]]
    lc = CcxLoadCase("udl", element_pressure=(np.arange(mesh.n_elements),
                                              np.full(mesh.n_elements, q)))
    deck = CcxDeckWriter().write(tmp / "strip.inp", mesh, props, axes, [lc], modal=False,
                                 print_nodes=tip)
    disp = RUNNER.run(deck).raise_on_failure().displacements()[0]
    return float(np.mean([disp[i + 1][1] for i in tip]))


def test_s8r_conversion_shares_mid_nodes() -> None:
    m = strip(nz=3, nx=2)
    qm = to_s8r(m)
    n_edges = 3 * 3 + 2 * 4  # 3 x 3 spanwise-direction edges + 2 x 4 across
    assert qm.xyz.shape[0] == m.n_nodes + n_edges
    corners = qm.xyz[qm.s8r[:, :4]]
    np.testing.assert_allclose(qm.xyz[qm.s8r[:, 4:]],
                               0.5 * (corners + np.roll(corners, -1, axis=1)))


def test_pressure_sign_matches_pload4(tmp_path: Path) -> None:
    """A Nastran-sign pressure along the element normal pushes the structure that way: the
    root reaction is -q * area * normal.

    The root row is left unloaded: CalculiX reports RF as the internal force at the supports,
    so load lumped directly onto constrained nodes would not appear in the reaction."""
    m = strip()
    props, axes = props_for(m, IsotropicMaterial("m", 70e9, 0.0, 2700.0), 0.0)
    n = m.normals()[0]
    loaded = np.nonzero(m.centroids()[:, 2] > m.stations[1])[0]  # all but the root row
    area = float(m.areas()[loaded].sum())
    assert area == pytest.approx(L * B * (1 - 1 / (len(m.stations) - 1)))
    lc = CcxLoadCase("p", element_pressure=(loaded, np.full(loaded.size, 100.0)))
    deck = CcxDeckWriter().write(tmp_path / "p.inp", m, props, axes, [lc], modal=False)
    rf = np.array(RUNNER.run(deck).raise_on_failure().reaction_totals()[0])
    np.testing.assert_allclose(rf, -100.0 * area * n, rtol=1e-6, atol=1e-6)


def test_isotropic_strip_udl(tmp_path: Path) -> None:
    q = 100.0
    m = strip()
    delta = run_udl(tmp_path, m, IsotropicMaterial("m", 70e9, 0.0, 2700.0), 0.0, q)
    expected = q * B * L**4 / (8 * 70e9 * B * T**3 / 12)
    assert delta * np.sign(m.normals()[0, 1]) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("angle", [0.0, 90.0])
def test_composite_orientation(tmp_path: Path, angle: float) -> None:
    """Elements numbered across the strip: per-element ply orientations must still put the
    fibres at ``angle`` from the span axis (CLT, free-twist narrow strip)."""
    q = 100.0
    delta = run_udl(tmp_path, strip(across=True), UD, angle, q)
    abd = integrate_abd(laminate_of([Ply("m", T, angle)], {"m": UD}))
    expected = q * B * L**4 / (8 * B / np.linalg.inv(abd[3:, 3:])[0, 0])
    assert abs(delta) == pytest.approx(expected, rel=0.02)


def run_stacks(tmp: Path, mesh: ShellMesh, material: object, stacks: list[tuple[Ply, ...]],
               q: float = 100.0) -> float:
    """Mean tip deflection under a uniform pressure, one property per element."""
    tmp.mkdir(parents=True, exist_ok=True)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    props = ElementProperties(
        np.arange(1, n + 1, dtype=np.int32), axes.theta_deg,
        np.array([sum(p.thickness for p in s) for s in stacks]), np.zeros(n),
        tuple(ShellProperty(e + 1, f"s{e + 1}", s) for e, s in enumerate(stacks)),
        (MaterialCard(1, material),))  # type: ignore[arg-type]
    tip = [int(i) for i in np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0]]
    lc = CcxLoadCase("udl", element_pressure=(np.arange(n), np.full(n, q)))
    deck = CcxDeckWriter().write(tmp / "stacks.inp", mesh, props, axes, [lc], modal=False,
                                 print_nodes=tip)
    disp = RUNNER.run(deck).raise_on_failure().displacements()[0]
    return abs(float(np.mean([disp[i + 1][1] for i in tip])))


@pytest.mark.parametrize("material", [UD, IsotropicMaterial("iso", 70e9, 0.3, 2700.0)],
                         ids=["orthotropic", "isotropic"])
def test_a_tiny_thickness_step_does_not_stiffen_the_wall(tmp_path: Path,
                                                         material: OrthotropicMaterial) -> None:
    """CalculiX joins neighbours of different thickness with a rigid node. With the material in
    plane stress that costs nothing: steps of 0.01 % leave the deflection where it was. (With
    nu13 = nu12 and nu23 = 0.4 it fell by 3 % for the ply and 9 % for the isotropic wall.)"""
    m = strip(across=True)
    even = run_stacks(tmp_path / "even", m, material, [(Ply(material.name, T),)] * m.n_elements)
    steps = [(Ply(material.name, T * (1.0 + 1e-4 * ((e + e // 2) % 2))),)
             for e in range(m.n_elements)]
    assert run_stacks(tmp_path / "steps", m, material, steps) == pytest.approx(even, rel=5e-4)


def test_unequal_layer_counts_run(tmp_path: Path) -> None:
    """One element in forty with 60 layers, the others with 2: CalculiX used to stop with
    "increase nk_". The layers are all one material at practically one angle, so the strip
    deflects as a single-layer one."""
    def stack(k: int) -> tuple[Ply, ...]:
        return tuple(Ply("ud", T / k, 1e-6 * (i % 2)) for i in range(k))

    m = strip()
    one = run_stacks(tmp_path / "one", m, UD, [(Ply("ud", T),)] * m.n_elements)
    mixed = [stack(60 if e == 0 else 2) for e in range(m.n_elements)]
    assert run_stacks(tmp_path / "mixed", m, UD, mixed) == pytest.approx(one, rel=1e-4)


def test_load_translation_matches_nastran_sets() -> None:
    from tidalshell.loads.cards import (
        CentrifugalLoad,
        CombinedLoad,
        GravityLoad,
        NodalForceLoad,
        PressureLoad,
    )

    p = PressureLoad(np.array([3, 5]), np.array([10.0, -2.0]))
    f = NodalForceLoad(np.array([0, 7]), np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]), 201,
                       "MX", 5)
    srcs = [CentrifugalLoad(1.5, 99), p, GravityLoad(9.81), f, CombinedLoad((101, 102, 103))]
    cases = ccx_load_cases(srcs, (0.0, 0.0, -1.0))
    assert [c.name for c in cases] == ["CENTRIFUGAL", "HYDRODYNAMIC", "GRAVITY", "MX",
                                       "COMBINED"]
    nodes, forces = cases[3].nodal_forces  # type: ignore[misc]
    np.testing.assert_array_equal(nodes, [0, 7])
    np.testing.assert_allclose(forces, f.forces)
    elems, vals = cases[1].element_pressure  # type: ignore[misc]
    np.testing.assert_array_equal(elems, [2, 4])  # 0-based
    np.testing.assert_allclose(vals, [-10.0, 2.0])  # PLOAD4 sign
    assert cases[0].centrifugal == (1.5, (0.0, 0.0, -1.0), (0.0, -1.0, 0.0))
    both = cases[4]
    assert both.gravity == cases[2].gravity and both.centrifugal == cases[0].centrifugal
    assert both.element_pressure is cases[1].element_pressure


def test_merge_layers_joins_identical_neighbours_only() -> None:
    plies = [Ply("a", 1.0, 0.0), Ply("a", 2.0, 0.0), Ply("a", 1.0, 45.0), Ply("b", 1.0, 45.0),
             Ply("b", 3.0, 45.0)]
    assert merge_layers(plies) == (Ply("a", 3.0, 0.0), Ply("a", 1.0, 45.0), Ply("b", 4.0, 45.0))


def test_composite_layers_match_clt(tmp_path: Path) -> None:
    """A symmetric cross-ply [0/90/90/0] (written as three merged layers) on the across-
    numbered strip: bending flexibility b / d11 from CLT of the four plies."""
    q, t = 100.0, T / 4
    plies = (Ply("ud", t, 0.0), Ply("ud", t, 90.0), Ply("ud", t, 90.0), Ply("ud", t, 0.0))
    m = strip(across=True)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(m)  # type: ignore[arg-type]
    n = m.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "s", plies),), (MaterialCard(1, UD),))
    tip = [int(i) for i in np.nonzero(np.isclose(m.xyz[:, 2], L))[0]]
    lc = CcxLoadCase("udl", element_pressure=(np.arange(n), np.full(n, q)))
    deck = CcxDeckWriter().write(tmp_path / "xply.inp", m, props, axes, [lc], modal=False,
                                 print_nodes=tip)
    layers = deck.read_text().split("*SHELL SECTION")[1].split("*BOUNDARY")[0].splitlines()[1:]
    assert [float(line.split(",")[0]) for line in layers] == pytest.approx([t, 2 * t, t])
    disp = RUNNER.run(deck).raise_on_failure().displacements()[0]
    delta = float(np.mean([disp[i + 1][1] for i in tip]))
    abd = integrate_abd(laminate_of(plies, {"ud": UD}))
    expected = q * B * L**4 / (8 * B / np.linalg.inv(abd[3:, 3:])[0, 0])
    assert abs(delta) == pytest.approx(expected, rel=0.02)


def test_pure_moment_has_no_resultant_force() -> None:
    """Nodal couple on an unsymmetric node set: zero force, exactly the requested moments."""
    from tidalshell.loads.cards import NodalForceLoad

    rng = np.random.default_rng(3)
    xyz = np.column_stack([rng.uniform(-1, 2, 40), rng.uniform(-0.3, 0.1, 40), np.full(40, 5.0)])
    nodes = np.arange(40)
    f = NodalForceLoad.pure_moment(xyz, nodes, 3.0, -2.0)
    assert np.abs(f.sum(0)).max() < 1e-12
    moment = np.cross(xyz - xyz.mean(0), f).sum(0)
    np.testing.assert_allclose(moment, [3.0, -2.0, 0.0], atol=1e-12)
    cards = NodalForceLoad(nodes, f, 201, "MX", 5).bulk_lines()
    assert len(cards) == 40 and all(c.startswith("FORCE") for c in cards)


@pytest.mark.parametrize("composite", [False, True], ids=["isotropic", "ud_0_90_90_0"])
def test_linear_buckling_matches_euler(tmp_path: Path, composite: bool) -> None:
    """*BUCKLE on a clamped strip under tip compression: P_cr = (2k - 1)^2 pi^2 EI / (4 L^2)
    with EI = b / d11 (narrow strip, CLT) for the [0/90/90/0] laminate. MYSTRAN has no
    composite (PCOMP) buckling; CalculiX is the solver for it."""
    m = strip(nz=40, nx=2)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(m)  # type: ignore[arg-type]
    n = m.n_elements
    if composite:
        mat: object = UD
        plies = tuple(Ply("ud", T / 4, a) for a in (0.0, 90.0, 90.0, 0.0))
        abd = integrate_abd(laminate_of(plies, {"ud": UD}))
        ei = B / np.linalg.inv(abd[3:, 3:])[0, 0]
    else:
        mat = IsotropicMaterial("al", 70e9, 0.0, 2700.0)
        plies = (Ply("al", T, 0.0),)
        ei = 70e9 * B * T**3 / 12
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "s", plies),),
                              (MaterialCard(1, mat),))  # type: ignore[arg-type]
    tip = np.nonzero(np.isclose(m.xyz[:, 2], L))[0]
    p = 10.0
    forces = np.zeros((tip.size, 3))
    forces[:, 2] = -p / tip.size
    lc = CcxLoadCase("compression", nodal_forces=(tip, forces))
    deck = CcxDeckWriter(buckling=2).write(tmp_path / "buckle.inp", m, props, axes, [lc],
                                           modal=False)
    factors = RUNNER.run(deck).raise_on_failure().buckling_factors()
    euler = [(2 * k - 1) ** 2 * np.pi**2 * ei / (4 * L**2) / p for k in (1, 2)]
    assert factors == pytest.approx(euler, rel=0.02)


def test_options_without_effect_warn(tmp_path: Path) -> None:
    from tidalshell.app import CcxExporter

    with pytest.warns(DeprecationWarning, match="curved"):
        CcxExporter(curved=False)
