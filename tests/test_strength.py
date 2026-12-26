"""Ply stress recovery and failure criteria (plan Step 3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from tidalshell.composite.materials import (
    CLT,
    LayupLibrary,
    NonStructuralMaterial,
    OrthotropicMaterial,
    Ply,
)
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.core.features import FeatureTable
from tidalshell.export.bdf import BdfDeck, ExportModel
from tidalshell.geometry.production import _structural
from tidalshell.mesh.axes import MaterialAxes, MaterialAxisCalculator
from tidalshell.mesh.shell import ShellMesh
from tidalshell.solvers.runner import MYSTRAN_DIALECT, MystranRunner
from tidalshell.strength import (
    Allowables,
    FailureEvaluator,
    Hashin,
    MaxStress,
    PlyStressRecovery,
    TsaiHill,
    TsaiWu,
    midsurface_strains,
    nodal_displacements,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_solver import B, L, T, TipForce, strip_mesh

UD = OrthotropicMaterial("ud", 41.8e9, 14.0e9, 0.28, 5.47e9, 1915.0,
                         xt=903e6, xc=660e6, yt=40e6, yc=141e6, s=63e6)
A = Allowables.of(UD)
CRITERIA = (TsaiWu(), TsaiHill(), Hashin(), MaxStress())


# ----------------------------------------------------------------------------- criteria
@pytest.mark.parametrize("criterion", CRITERIA, ids=lambda c: c.name)
def test_uniaxial_allowables_give_unit_index(criterion: object) -> None:
    assert A is not None
    s = np.array([[A.xt, 0, 0], [-A.xc, 0, 0], [0, A.yt, 0], [0, -A.yc, 0], [0, 0, A.s],
                  [0, 0, -A.s]], dtype=float)
    assert criterion.index(s, A) == pytest.approx(1.0, rel=1e-12)  # type: ignore[attr-defined]


@pytest.mark.parametrize("criterion", CRITERIA, ids=lambda c: c.name)
def test_index_is_inverse_strength_ratio(criterion: object) -> None:
    """FI(R s) = R FI(s): scaling the stress state scales the index (FI = 1 / R)."""
    assert A is not None
    rng = np.random.default_rng(3)
    s = rng.normal(size=(50, 3)) * np.array([3e8, 3e7, 3e7])
    fi = criterion.index(s, A)  # type: ignore[attr-defined]
    fi2 = criterion.index(2.5 * s, A)  # type: ignore[attr-defined]
    assert fi2 == pytest.approx(2.5 * fi, rel=1e-10)
    # and the scaled state with FI = 1 sits on the criterion's failure surface
    on = s / fi[:, None]
    assert criterion.index(on, A) == pytest.approx(1.0, rel=1e-10)  # type: ignore[attr-defined]


def test_fibre_only_material_is_rated_for_fibre_modes() -> None:
    """Missing transverse/shear strengths (e.g. carbon UD in the windIO reference files):
    fibre modes stay rated, modes needing a missing strength are NaN, and the coupled
    criteria are unrated."""
    fibre_only = OrthotropicMaterial("cf", 114.5e9, 8.39e9, 0.27, 5.99e9, 1220.0,
                                     xt=1546e6, xc=1047e6)
    a = Allowables.of(fibre_only)
    assert a is not None and not a.complete
    s = np.array([[1546e6, 0, 0], [-0.5 * 1047e6, 0, 0], [0, 1e6, 0]])
    ms = MaxStress().modes(s, a)
    assert ms["fibre"][:2] == pytest.approx([1.0, 0.5])
    assert np.isnan(ms["matrix"]).all() and np.isnan(ms["shear"]).all()
    assert MaxStress().index(s, a)[:2] == pytest.approx([1.0, 0.5])
    # transverse-only state: the rated fibre mode is unloaded, the loaded mode is unrated
    # (listed by FailureEvaluator.unrated_modes, not folded into the index)
    assert MaxStress().index(s, a)[2] == 0.0
    assert np.isnan(TsaiWu().index(s, a)).all() and np.isnan(TsaiHill().index(s, a)).all()
    hs = Hashin().modes(s, a)
    assert hs["fibre_compression"][1] == pytest.approx(0.5)
    # matrix modes are unrated on every row, also where their stress sign is inactive
    assert np.isnan(hs["matrix_tension"]).all() and np.isnan(hs["matrix_compression"]).all()
    assert np.isnan(hs["fibre_tension"][0])  # Hashin fibre tension couples the shear strength
    ev = FailureEvaluator([fibre_only])
    unrated = ev.unrated_modes()["cf"]
    assert set(unrated["max_stress"]) == {"matrix", "shear"}
    assert unrated["tsai_wu"] == ("tsai_wu",)


def test_material_factor_scales_every_index() -> None:
    from tidalshell.strength import PlyResults, gl2010_material_factor

    rng = np.random.default_rng(5)
    stress = rng.normal(size=(20, 3)) * np.array([3e8, 3e7, 3e7])
    n = len(stress)
    plies = PlyResults(np.arange(n), np.zeros(n, int), np.zeros(n, int), np.zeros(n),
                       np.zeros(n, int), ("ud",), np.zeros((n, 3)), stress)
    gm = gl2010_material_factor(unidirectional=True)
    assert gm == pytest.approx(1.35 * 1.35 * 1.1)
    base = FailureEvaluator([UD]).evaluate(plies)
    fac = FailureEvaluator([UD], material_factor={"ud": gm}).evaluate(plies)
    for c in base.indices:
        assert fac.indices[c] == pytest.approx(gm * base.indices[c], rel=1e-12)


def test_tsai_wu_matches_left_hand_side_on_the_surface() -> None:
    """Independent check of Tsai-Wu: at FI = 1 the polynomial itself equals one."""
    assert A is not None
    rng = np.random.default_rng(5)
    s = rng.normal(size=(20, 3)) * np.array([3e8, 3e7, 3e7])
    on = s / TsaiWu().index(s, A)[:, None]
    s1, s2, t = on.T
    f11, f22 = 1 / (A.xt * A.xc), 1 / (A.yt * A.yc)
    lhs = ((1 / A.xt - 1 / A.xc) * s1 + (1 / A.yt - 1 / A.yc) * s2 + f11 * s1**2
           + f22 * s2**2 + t**2 / A.s**2 - np.sqrt(f11 * f22) * s1 * s2)
    assert lhs == pytest.approx(1.0, rel=1e-10)


# ----------------------------------------------------------------------------- kinematics
def _skewed_element() -> tuple[ShellMesh, MaterialAxes, np.ndarray]:
    """One distorted planar quad, rotated arbitrarily in space; returns its frame (rows e1,
    e2, n) for building exact fields."""
    pts = np.array([[0.0, 0.0], [0.13, 0.01], [0.11, 0.09], [-0.02, 0.07]])
    rot = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    xyz = np.column_stack([pts, np.zeros(4)]) @ rot.T + np.array([0.3, -0.2, 1.1])
    mesh = ShellMesh(xyz, np.array([[0, 1, 2, 3]]), np.zeros(1, np.int32),
                     np.zeros(1, np.int32), np.zeros(1, np.int32), np.full(1, -1, np.int8),
                     np.array([0.0, 1.0]), np.zeros(0, np.int32))
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    frame = np.stack([axes.x1[0], np.cross(axes.normal[0], axes.x1[0]), axes.normal[0]])
    return mesh, axes, frame


def test_recovers_linear_membrane_and_curvature_fields_exactly() -> None:
    mesh, axes, frame = _skewed_element()
    eps = np.array([2e-4, -1e-4, 3e-4])
    kap = np.array([0.02, -0.01, 0.015])
    loc = (mesh.xyz - mesh.xyz.mean(0)) @ frame.T  # local x, y, (0)
    x, y = loc[:, 0], loc[:, 1]
    u = np.column_stack([eps[0] * x + 0.5 * eps[2] * y, eps[1] * y + 0.5 * eps[2] * x,
                         np.zeros(4)])
    rot = np.column_stack([-kap[1] * y - 0.5 * kap[2] * x, kap[0] * x + 0.5 * kap[2] * y,
                           np.zeros(4)])
    d = np.hstack([u @ frame, rot @ frame])  # back to the basic frame
    mid = midsurface_strains(mesh, axes, d)
    assert mid.eps0[0] == pytest.approx(eps, rel=1e-10, abs=1e-15)
    assert mid.kappa[0] == pytest.approx(kap, rel=1e-10, abs=1e-15)


# ----------------------------------------------------------------------------- strip vs CLT
RUNNER = MystranRunner()
LAYUP = tuple(Ply("ud", T / 8, a) for a in (0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0))
P = 10.0


def _stress_transform(angle: float) -> np.ndarray:
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c * c, s * s, 2 * c * s], [s * s, c * c, -2 * c * s],
                     [-c * s, c * s, c * c - s * s]])


def _qbar(angle: float) -> np.ndarray:
    """Q-bar from the stress transformation (independent of the recovery's strain path)."""
    t = _stress_transform(angle)
    r = np.diag([1.0, 1.0, 2.0])
    return np.linalg.inv(t) @ UD.q_matrix() @ r @ t @ np.linalg.inv(r)


@pytest.fixture(scope="module")
def strip_run(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    if not RUNNER.available:
        pytest.skip("MYSTRAN not available")
    tmp = tmp_path_factory.mktemp("strip_strength")
    mesh = strip_mesh(across=True)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "strip", LAYUP),), (MaterialCard(1, UD),))
    tip = tuple(int(i) + 1 for i in np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0])
    BdfDeck(extra_params=MYSTRAN_DIALECT.extra_params).write(ExportModel(mesh, props), tmp,
                                                            [TipForce(tip, P)])
    res = RUNNER.run(tmp / "model_static.bdf").raise_on_failure()
    d = nodal_displacements(res.read_op2().displacements[1], mesh.n_nodes)
    plies = PlyStressRecovery(mesh, props, axes).recover(d)
    return mesh, axes, plies, res


@pytest.mark.solver
def test_strip_ply_stresses_match_clt(strip_run) -> None:  # type: ignore[no-untyped-def]
    """Cantilever strip under a tip force: at mid-span interior elements, every ply's
    stresses (bottom, mid, top) match CLT for the free narrow strip (Nx = 0, My = Mxy = 0,
    Mx = P (L - z) / B) within 2 % of the largest ply stress."""
    mesh, axes, plies, _ = strip_run
    lam = CLT(LayupLibrary({"ud": UD}, {})).laminate(LAYUP)
    abd_inv = np.linalg.inv(np.block([[lam.a, lam.b], [lam.b, lam.d]]))
    cen = mesh.centroids()
    inner = np.nonzero((cen[:, 2] > 0.35) & (cen[:, 2] < 0.65)
                       & (np.abs(cen[:, 0] - 0.5 * B) < 0.3 * B))[0]
    assert len(inner)
    for e in inner:
        mx = -axes.normal[e, 1] * P * (L - cen[e, 2]) / B
        sol = abd_inv @ np.array([0, 0, 0, mx, 0, 0])
        rows = np.nonzero(plies.element == e)[0]
        ref = []
        for r in rows:
            angle = LAYUP[plies.ply[r]].angle
            sig_lam = _qbar(angle) @ (sol[:3] + plies.zeta[r] * sol[3:])
            ref.append(_stress_transform(angle) @ sig_lam)
        ref_a = np.array(ref)
        scale = np.abs(ref_a).max()
        assert np.abs(plies.stress[rows] - ref_a).max() <= 0.02 * scale


@pytest.mark.solver
def test_strip_ply_stresses_match_mystran(strip_run) -> None:  # type: ignore[no-untyped-def]
    """The recovery reproduces MYSTRAN's own ply stresses (F06) at the ply mid-planes."""
    mesh, _, plies, res = strip_run
    ref = res.ply_stresses()[1]
    cen = mesh.centroids()
    inner = np.nonzero((cen[:, 2] > 0.1) & (cen[:, 2] < 0.9))[0]
    mid = plies.position == 1
    worst = 0.0
    scale = max(abs(v) for s in ref.values() for v in s)
    for e in inner:
        for r in np.nonzero(mid & (plies.element == e))[0]:
            s = np.array(ref[(int(e) + 1, int(plies.ply[r]) + 1)])
            worst = max(worst, float(np.abs(plies.stress[r] - s).max()))
    assert worst <= 0.01 * scale


@pytest.mark.solver
def test_strip_failure_indices(strip_run) -> None:  # type: ignore[no-untyped-def]
    """Envelopes on the strip: the root is critical, the index peaks on a ply face (stress is
    linear through each ply in bending), and with Yt << Xt the off-axis ply next to the
    tension face governs in matrix tension; the Hashin value is checked by hand there."""
    mesh, _, plies, _ = strip_run
    res = FailureEvaluator([UD]).evaluate(plies)
    cen = mesh.centroids()
    body = cen[:, 2] < 0.9
    for name in ("tsai_wu", "tsai_hill", "hashin", "max_stress"):
        env = res.envelope(name, mesh.n_elements)
        assert np.all(np.isfinite(env.index))
        assert cen[np.nanargmax(env.index), 2] < 0.1
        assert set(env.position[body]) <= {0, 2}
        assert {abs(LAYUP[k].angle) for k in env.ply[body]} == {45.0}
    env = res.envelope("hashin", mesh.n_elements)
    assert set(np.array(env.mode)[body]) == {"matrix_tension"}
    e = int(np.nonzero(body)[0][0])
    r = np.nonzero((plies.element == e) & (plies.ply == env.ply[e])
                   & (plies.position == env.position[e]))[0][0]
    _, s2, t12 = plies.stress[r]
    assert A is not None
    assert env.index[e] == pytest.approx(np.hypot(s2 / A.yt, t12 / A.s), rel=1e-12)


# ----------------------------------------------------------------------------- ply level
def test_rotate_strain_closed_forms() -> None:
    from tidalshell.strength import rotate_strain

    e = 1e-3
    axial = np.array([[e, 0.0, 0.0]])
    assert rotate_strain(axial, 45.0)[0] == pytest.approx([e / 2, e / 2, -e], abs=1e-15)
    assert rotate_strain(axial, -45.0)[0] == pytest.approx([e / 2, e / 2, e], abs=1e-15)
    shear = np.array([[0.0, 0.0, e]])
    assert rotate_strain(shear, 45.0)[0] == pytest.approx([e / 2, -e / 2, 0.0], abs=1e-15)
    rng = np.random.default_rng(7)
    s = rng.normal(size=(20, 3))
    assert rotate_strain(rotate_strain(s, 30.0), -30.0) == pytest.approx(s, abs=1e-14)


def test_ply_level_biax_and_mode_classes() -> None:
    """A smeared +-45 material rated at ply level: under shear strain the sub-plies carry
    fibre stress E1-dominated (FF), under axial strain matrix and shear (IFF)."""
    from tidalshell.strength import FF, IFF, PlyLevel, PlyResults

    biax = OrthotropicMaterial("biax", 11.1e9, 11.1e9, 0.69, 13.5e9, 1940.0,
                               xt=42.9e6, xc=70.7e6, yt=42.6e6, yc=70.7e6, s=103.4e6)
    ev = FailureEvaluator([biax], ply_level={"biax": PlyLevel(UD)})
    strain = np.array([[0.0, 0.0, 4e-3], [4e-3, 0.0, 0.0]])
    n = len(strain)
    plies = PlyResults(np.arange(n), np.zeros(n, int), np.zeros(n, int), np.zeros(n),
                       np.zeros(n, int), ("biax",), strain, np.zeros((n, 3)))
    fr = ev.evaluate(plies)
    q = UD.q_matrix()
    sub = np.array([2e-3, -2e-3, 0.0]) @ q.T  # +45 ply under pure shear strain 4e-3
    # the -45 ply sees the mirror strain: fibre compression of the same magnitude, so the
    # governing sub-ply is the one rated against the lower of Xt and Xc
    assert fr.modes["max_stress"]["fibre"][0] == pytest.approx(
        max(sub[0] / UD.xt, sub[0] / UD.xc), rel=1e-12)
    assert fr.indices[FF][0] == pytest.approx(
        max(fr.modes["max_stress"]["fibre"][0], fr.modes["hashin"]["fibre_compression"][0]),
        rel=1e-12)
    # axial strain: the +-45 plies see equal fibre and transverse strain, IFF governs
    assert fr.indices[IFF][1] > fr.indices[FF][1]
    assert set(fr.modes[FF]) == {"max_stress.fibre", "hashin.fibre_compression"}


def test_non_structural_ply_adds_mass_not_stiffness() -> None:
    db = OrthotropicMaterial("db", 10e9, 10e9, 0.3, 8e9, 1800.0)
    lib = LayupLibrary({"db": db, "gel": NonStructuralMaterial("gel", 1600.0)}, {})
    bare = CLT(lib).laminate([Ply("db", 2e-3)])
    coated = CLT(lib).laminate([Ply("gel", 1e-3), Ply("db", 2e-3)])
    assert coated.a == pytest.approx(bare.a)  # membrane stiffness unchanged
    assert coated.areal_mass == pytest.approx(bare.areal_mass + 1.6)
    assert coated.thickness == pytest.approx(3e-3)
    plies, nsm = _structural(lib, (Ply("db", 2e-3), Ply("gel", 1e-3)))
    assert plies == (Ply("db", 2e-3),) and nsm == pytest.approx(1.6)
