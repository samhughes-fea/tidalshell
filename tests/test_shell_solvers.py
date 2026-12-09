"""Shell solvers behind one interface: deck writers, readers and adapters.

Copied from shell-fem (its ``test_kernels`` and the deck tests of ``test_generality`` and
``test_gap_closure``) with the adapters themselves. shell-fem owns these adapters (G-0024);
both go once tidalshell imports them (``docs/solver_adapters.md``).
Runs of ``ccx`` are skipped where CalculiX is not installed. Long lines are solver output
fixtures (F06 and DAT tables), kept as the codes print them.
"""

# ruff: noqa: E501

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("shell_fem")

from shell_fem import (
    DOF,
    BoundaryConditions,
    CylindricalPanelBuilder,
    FEAMesh,
    FixedDirection,
    FSDTModel,
    HygrothermalState,
    Laminate,
    LoadCase,
    RectangularPlateBuilder,
    StressDistributionVerifier,
    create_default_library,
)

from tidalshell.solvers.contract import (
    ProcessRunner,
    SolverStatus,
    UnsupportedFeatureError,
)
from tidalshell.solvers.shell import (
    CalculiXDeckWriter,
    CalculiXResultReader,
    CalculixSolver,
    NastranDeckWriter,
    NastranF06Reader,
    NastranFieldFormatter,
    NastranSolver,
    ShellCase,
    ShellFemSolver,
    shell_solvers,
)


def simply_supported(mesh: FEAMesh, a: float, b: float) -> BoundaryConditions:
    """w = 0 on all edges plus in-plane rigid-body restraint (soft simple support)."""
    bcs = BoundaryConditions()
    for n in mesh.nodes_on_line(0, 0.0) + mesh.nodes_on_line(0, a):
        bcs.fix([n], [DOF.UZ])
    for n in mesh.nodes_on_line(1, 0.0) + mesh.nodes_on_line(1, b):
        bcs.fix([n], [DOF.UZ])
    bcs.fix([mesh.closest_node((0.0, 0.0))], [DOF.UX, DOF.UY])
    bcs.fix([mesh.closest_node((a, 0.0))], [DOF.UY])
    return bcs


@pytest.fixture(scope="module")
def cfrp():
    return create_default_library().get("T300/5208")


def create_shell_solver(name, **options):
    return shell_solvers().create(name, **options)


A = 0.2


@pytest.fixture
def model(cfrp):
    lam = Laminate.from_angles(cfrp, [0, 45, -45, 90], 0.5e-3)
    mesh = FEAMesh.rectangular_plate(A, A, 6, 6, lam, FSDTModel())
    bcs = simply_supported(mesh, A, A)
    loads = LoadCase().add_pressure(1.0e3).set_hygrothermal(HygrothermalState(-30.0, 0.001))
    loads.add_nodal_load(mesh.closest_node((A / 2, A / 2)), DOF.UZ, 5.0)
    return ShellCase(mesh, bcs, loads, "unit_model", monitor_elements=(15, 22))


# ----------------------------------------------------------------- Nastran
@pytest.mark.parametrize(
    "value", [1.81e11, 0.28, -100.0, 2.25e-05, 1e-3, 123456789.0, -1.2345678e-7, 7.17e9, 3.0, -0.5]
)
def test_nastran_real_fields_fit_and_round_trip(value):
    text = NastranFieldFormatter.real(value)
    assert len(text) <= 8
    assert NastranFieldFormatter.parse_real(text) == pytest.approx(value, rel=5e-4)
    assert "." in text


def test_nastran_field_types():
    assert NastranFieldFormatter.field(12) == "12      "
    assert NastranFieldFormatter.field(None) == " " * 8
    assert NastranFieldFormatter.real(0.0) == "0."
    with pytest.raises(ValueError):
        NastranFieldFormatter.field("TOO-LONG-FIELD")
    lines = NastranFieldFormatter.card("SPC1", [1, 123, *range(1, 12)])
    assert len(lines) == 2 and lines[1].startswith("+       ")


def test_nastran_deck_structure(model, tmp_path):
    deck = NastranDeckWriter().write(model, tmp_path, "job")
    text = deck.path.read_text().splitlines()
    bulk = text[text.index("BEGIN BULK") + 1 :]
    assert all(len(line) <= 72 for line in bulk if not line.startswith("$"))
    assert sum(line.startswith("GRID") for line in bulk) == model.mesh.n_nodes
    assert sum(line.startswith("CQUAD4") for line in bulk) == model.mesh.n_elements
    assert sum(line.startswith("PCOMP") for line in bulk) == 1
    assert sum(line.startswith("MAT8") for line in bulk) == 1
    assert sum(line.startswith("PLOAD2") for line in bulk) == model.mesh.n_elements
    assert any(line.startswith("TEMPD") for line in bulk)
    assert "TEMPERATURE(LOAD) = 3" in "\n".join(text)
    pcomp = bulk.index(next(line for line in bulk if line.startswith("PCOMP")))
    ply_lines = bulk[pcomp + 1 : pcomp + 3]
    angles = [
        NastranFieldFormatter.parse_real(line[8 * k : 8 * k + 8])
        for line in ply_lines
        for k in (3, 7)
    ]
    assert angles == [0.0, 45.0, -45.0, 90.0]
    cquad = next(line for line in bulk if line.startswith("CQUAD4"))
    assert cquad[56:64].strip() == "0"  # MCID 0: basic x axis projected onto each element


def test_nastran_equivalent_moisture_expansion(model, cfrp, tmp_path):
    text = NastranDeckWriter().write(model, tmp_path, "job").path.read_text().splitlines()
    mat8 = text.index(next(line for line in text if line.startswith("MAT8")))
    a1 = NastranFieldFormatter.parse_real(text[mat8 + 1][8:16])
    a2 = NastranFieldFormatter.parse_real(text[mat8 + 1][16:24])
    h = cfrp.hygrothermal
    assert a1 == pytest.approx(h.alpha1 + h.beta1 * 0.001 / -30.0, rel=1e-3, abs=1e-12)
    assert a2 == pytest.approx(h.alpha2 + h.beta2 * 0.001 / -30.0, rel=1e-3)


F06_FIXTURE = """1    UNIT_MODEL                                                         OCTOBER  21, 2026  MSC Nastran  2/21/26   PAGE     9
                                                                                                            SUBCASE 1
0                                             D I S P L A C E M E N T   V E C T O R

      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3
             1      G      0.0            0.0            0.0            0.0            1.234500E-03   0.0
             2      G      1.000000E-06  -2.000000E-06   3.500000E-04   1.000000E-03  -2.000000E-03   0.0
1    UNIT_MODEL                                                         OCTOBER  21, 2026  MSC Nastran  2/21/26   PAGE    10
0                                             D I S P L A C E M E N T   V E C T O R

      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3
             3      G      4.000000E-06   5.000000E-06   6.000000E-04   0.0            0.0            0.0
1    UNIT_MODEL                                                         OCTOBER  21, 2026  MSC Nastran  2/21/26   PAGE    11
                   S T R E S S E S   I N   L A Y E R E D   C O M P O S I T E   E L E M E N T S   ( Q U A D 4 )
   ELEMENT      PLY  STRESSES IN FIBER AND MATRIX DIRECTIONS    INTER-LAMINAR  STRESSES  PRINCIPAL STRESSES (ZERO SHEAR)      MAX
     ID          ID    NORMAL-1     NORMAL-2     SHEAR-12     SHEAR XZ-MAT  SHEAR YZ-MAT  ANGLE    MAJOR        MINOR        SHEAR
        15        1  -4.66E+06    -1.30E+06     2.69E+05      1.0E+03      2.0E+03    4.2   -1.29E+06    -4.68E+06     1.69E+06
        15        2  -2.77E+06    -5.48E+05    -6.90E+05      3.0E+03      4.0E+03  -16.3   -3.49E+05    -2.97E+06     1.31E+06
"""


def test_f06_reader(tmp_path):
    path = tmp_path / "unit.f06"
    path.write_text(F06_FIXTURE)
    disp, plies, fatal = NastranF06Reader().read(path)
    assert sorted(disp) == [1, 2, 3]
    assert disp[1][4] == pytest.approx(1.2345e-3)
    assert disp[3][2] == pytest.approx(6e-4)
    assert np.allclose(plies[15][2], [-2.77e6, -5.48e5, -6.90e5, 4.0e3, 3.0e3])
    assert fatal == []
    profile = NastranF06Reader.thickness_profile(
        15, plies[15], np.array([-0.75e-3, -0.25e-3, 0.25e-3, 0.75e-3])
    )
    assert profile.frame == "material" and profile.values.shape == (2, 5)


class FakeNastranRunner(ProcessRunner):
    """Stands in for the nastran executable by writing a canned .f06."""

    def __init__(self, f06_text):
        self.f06_text = f06_text
        self.calls = []

    def run(self, args, cwd, timeout):
        self.calls.append(list(args))
        stem = Path(args[1]).stem
        (Path(cwd) / f"{stem}.f06").write_text(self.f06_text)
        return subprocess.CompletedProcess(args, 0, "", "")


def test_nastran_adapter_flow_with_stub_runner(model, tmp_path, monkeypatch):
    n = model.mesh.n_nodes
    rows = "\n".join(
        f"        {i:6d}      G      1.0E-06        2.0E-06        {i * 1.0e-6:.6E}   0.0            0.0            0.0"
        for i in range(1, n + 1)
    )
    f06 = (
        "0                                             D I S P L A C E M E N T   V E C T O R\n\n"
        + rows
        + "\n"
    )
    runner = FakeNastranRunner(f06)
    adapter = NastranSolver(work_dir=tmp_path, runner=runner)
    monkeypatch.setattr(adapter, "executable_path", lambda: "/opt/fake/nastran")
    result = adapter.solve(model)
    assert result.status is SolverStatus.SUCCESS, result.message
    assert runner.calls[0][1] == "unit_model.bdf"
    assert result.max_abs_displacement(2) == pytest.approx(n * 1e-6)


def test_nastran_fatal_is_reported(model, tmp_path, monkeypatch):
    runner = FakeNastranRunner("*** USER FATAL MESSAGE 2101 (GP1):  bad grid\n")
    adapter = NastranSolver(work_dir=tmp_path, runner=runner)
    monkeypatch.setattr(adapter, "executable_path", lambda: "/opt/fake/nastran")
    result = adapter.solve(model)
    assert result.status is SolverStatus.FAILED and "FATAL" in result.message


# ----------------------------------------------------------------- CalculiX
def test_calculix_deck_promotes_to_s8r(model, tmp_path):
    deck = CalculiXDeckWriter().write(model, tmp_path, "job")
    text = deck.path.read_text()
    n, e = 6, 6
    assert len(deck.midside_nodes) == n * (e + 1) * 2
    assert "*ELEMENT, TYPE=S8R, ELSET=EALL" in text
    assert "*SHELL SECTION, ELSET=SEC1, COMPOSITE, OFFSET=0" in text
    assert "1, 0, 0, 0, 1, 0" in text  # flat mesh: material axes are global x, y
    assert text.count("*ORIENTATION") == 4
    assert "*EXPANSION, TYPE=ORTHO, ZERO=0." in text and "*TEMPERATURE" in text
    # Mid-side nodes between two simply supported edge nodes are supported too.
    corner_a, corner_b = 1, 2
    m = deck.midside_nodes[(corner_a, corner_b)]
    assert f"\n{m}, 3, 3, 0" in text
    assert len(deck.layer_heights[15]) == 8


def _clamped_blade_with_gravity(cfrp):
    """A tapered, twisted box-spar blade on the kernel's mesh: its capped skins are offset."""
    import implicit_geometry_kernel.mesh as kernel_mesh
    from implicit_geometry_kernel import BladeGeometry
    from shell_fem import Airfoil, BladeBuilder, BoundaryConditions, Station

    af = Airfoil.naca4("0018")
    skin = Laminate.from_angles(cfrp, [45, -45, 0, 0, -45, 45], 1.0e-3)
    cap = Laminate.from_angles(cfrp, [0] * 4, 1.0e-3)
    stations = [
        Station(0.0, 1.0, af, pitch_axis=0.3),
        Station(4.0, 0.8, af, twist=-4.0, pitch_axis=0.3),
    ]
    geo = BladeGeometry(
        stations,
        "2D-F-LC-0R",
        skin.thickness,
        spar_cap_thickness=cap.thickness,
        shear_web_thickness=skin.thickness,
        web_positions=(0.2, 0.5),
        pitch_axis=0.3,
    )
    mesh = kernel_mesh.shell_mesh(geo, h=0.12, zs=list(np.linspace(0.0, 4.0, 9)))
    blade = BladeBuilder.from_shell_mesh(mesh, geo, exclude=("tip_closure",)).build(
        {"skin": skin, "web": skin, "cap": cap}, FSDTModel()
    )
    bcs = BoundaryConditions().clamp(blade.nodes("root"))
    loads = LoadCase().add_body_load((0.0, -9.81 * 50, 0.0))  # 50 g, so the deflection is not tiny
    tip = blade.nodes("tip")[0]
    return blade, ShellCase(blade.mesh, bcs, loads, "clamped_blade"), tip


def test_calculix_deck_writes_gravity_as_a_body_load(cfrp, tmp_path):
    blade, model, _ = _clamped_blade_with_gravity(cfrp)
    text = CalculiXDeckWriter().write(model, tmp_path, "job").path.read_text()
    assert "EALL, GRAV, 490.5, 0, -1, 0" in text
    assert "*CLOAD" not in text  # gravity is not turned into nodal forces and moments
    root = blade.nodes("root")[0]
    assert (
        f"\n{root}, 1, 1, 0" in text and f"\n{root}, 4, 4, 0" in text
    )  # rotations stay fixed, or ccx hinges the edge


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_calculix_runs_a_clamped_offset_blade_under_gravity(cfrp, tmp_path):
    _blade, model, tip = _clamped_blade_with_gravity(cfrp)
    native = ShellFemSolver().solve(model)
    ccx = CalculixSolver(work_dir=tmp_path).solve(model)
    assert ccx.ok, ccx.message
    assert ccx.displacements[tip][1] == pytest.approx(native.displacements[tip][1], rel=0.05)


def test_calculix_rejects_gradient_states(model, tmp_path):
    model.load_case.set_hygrothermal(HygrothermalState(-30.0, temperature_gradient=1e3))
    with pytest.raises(UnsupportedFeatureError):
        CalculiXDeckWriter().write(model, tmp_path, "job")


def test_calculix_dat_reader(tmp_path):
    lines = [
        "",
        "                        S T E P       1",
        " displacements (vx,vy,vz) for set NALL and time  0.1000000E+01",
        "",
        "         1  0.000000E+00  0.000000E+00  0.000000E+00",
        "         2 -2.038103E-05  9.440893E-07  4.906632E-03",
        "",
        " stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EMON and time  0.1000000E+01",
        "",
    ]
    for ip in range(1, 17):
        level = (ip - 1) // 4
        lines.append(
            f"         7  {ip:2d}  {level + 1:.6E}  {10 * (level + 1):.6E}  0.0E+00  {100.0:.6E}  {1.0:.6E}  {2.0:.6E} OR1_shell"
        )
    path = tmp_path / "x.dat"
    path.write_text("\n".join(lines))
    reader = CalculiXResultReader()
    disp, stresses = reader.read(path)
    assert disp[2][2] == pytest.approx(4.906632e-3)
    profile = reader.thickness_profile(7, stresses[7], np.array([-0.3, -0.1, 0.1, 0.3]))
    assert np.allclose(profile.component("s11"), [1, 2, 3, 4])
    assert np.allclose(profile.component("t13"), 1.0) and np.allclose(profile.component("t23"), 2.0)


def test_missing_executables_are_skipped_with_deck(model, tmp_path):
    for adapter in (
        CalculixSolver(executable="no-such-ccx-binary", work_dir=tmp_path / "c"),
        NastranSolver(executable="no-such-nastran-binary", work_dir=tmp_path / "n"),
    ):
        result = adapter.solve(model)
        assert result.status is SolverStatus.SKIPPED
        assert result.files["deck"].exists()
        assert result.runtime >= 0.0


def test_native_kernel_and_registry(model):
    result = create_shell_solver("shell-fem").solve(model)
    assert result.ok and len(result.displacements) == model.mesh.n_nodes
    assert set(result.stress_profiles[15]) == {"global", "material", "material_midply"}
    assert result.profile(15, "material").values.shape == (8, 5)
    assert isinstance(create_shell_solver("CalculiX"), CalculixSolver)
    with pytest.raises(KeyError):
        create_shell_solver("abaqus")


def test_kernel_failures_are_captured(model):
    model.monitor_elements = (999,)
    result = ShellFemSolver().solve(model)
    assert result.status is SolverStatus.FAILED and "KeyError" in result.message


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_calculix_agrees_with_native_solver(model, tmp_path):
    native = ShellFemSolver().solve(model)
    ccx = CalculixSolver(work_dir=tmp_path).solve(model)
    assert ccx.ok, ccx.message
    verifier = StressDistributionVerifier()
    stats = verifier.compare_displacements(native.displacements, ccx.displacements)
    assert stats["UZ"].normalized_max_error < 0.05
    assert native.max_abs_displacement(2) == pytest.approx(ccx.max_abs_displacement(2), rel=0.05)
    profile = verifier.compare_profiles(
        native.profile(15, "material"), ccx.profile(15, "material"), ("s11", "s22", "t12")
    )
    for name, stat in profile.items():
        assert stat.normalized_max_error < 0.1, (name, stat)


# ----------------------------------------------------------------- buckling


def _plate_in_compression():
    from shell_fem.verification.shell_benchmarks import isotropic_laminate

    lam = isotropic_laminate(70e9, 0.3, 0.005)
    named = RectangularPlateBuilder(0.5, 0.5, 6, 6, element="quad8").build_named(lam, FSDTModel())
    edges = {n for k in ("left", "right", "bottom", "top") for n in named.nodes(k)}
    bcs = BoundaryConditions().fix(edges, [DOF.UZ]).fix(named.nodes("left"), [DOF.UX])
    bcs.fix([named.mesh.closest_node((0.0, 0.0, 0.0))], [DOF.UY])
    load = LoadCase().add_line_load(named.nodes("right"), (-1.0, 0, 0))
    return ShellCase(named.mesh, bcs, load, "plate_buckling", buckling_modes=2)


def test_calculix_buckling_deck_replaces_the_static_step(model, tmp_path):
    model.load_case = LoadCase().add_pressure(1.0e3)
    text = CalculiXDeckWriter().write(model, tmp_path, "job", buckling_modes=3).path.read_text()
    assert "*STEP\n*BUCKLE\n3\n" in text
    assert "*STATIC" not in text and "*EL PRINT" not in text
    assert "*NODE PRINT, NSET=NALL\nU" in text


def test_calculix_buckling_reader(tmp_path):
    lines = [
        "",
        "                        S T E P       1",
        "",
        " displacements (vx,vy,vz) for set NALL and time  0.0000000E+00",
        "",
        "         1  1.000000E+00  0.000000E+00  0.000000E+00",
        "",
        "     B U C K L I N G   F A C T O R   O U T P U T",
        "",
        " MODE NO       BUCKLING",
        "                FACTOR",
        "",
        "      1   0.1569515E+01",
        "      2   0.2083347E+01",
        "",
        "                    E I G E N V A L U E    N U M B E R     1",
        "",
        " displacements (vx,vy,vz) for set NALL and time  0.0000000E+00",
        "",
        "         1  0.000000E+00  0.000000E+00 -2.000000E-01",
        "",
        "                    E I G E N V A L U E    N U M B E R     2",
        "",
        " displacements (vx,vy,vz) for set NALL and time  0.0000000E+00",
        "",
        "         1  0.000000E+00  3.000000E-01  0.000000E+00",
        "",
    ]
    path = tmp_path / "b.dat"
    path.write_text("\n".join(lines))
    factors, modes = CalculiXResultReader().read_buckling(path)
    assert np.allclose(factors, [1.569515, 2.083347])
    assert (
        len(modes) == 2
        and np.allclose(modes[0][1], [0, 0, -0.2])
        and np.allclose(modes[1][1], [0, 0.3, 0])
    )


def test_native_kernel_reports_buckling_factors_and_normalised_shapes():
    model = _plate_in_compression()
    result = ShellFemSolver().solve(model)
    assert result.ok, result.message
    assert (
        len(result.buckling_factors) == 2
        and result.buckling_factors[0] < result.buckling_factors[1]
    )
    for shape in result.buckling_shapes:
        u = np.array(list(shape.values()))
        assert np.linalg.norm(u, axis=1).max() == pytest.approx(1.0)


def test_nastran_kernel_rejects_buckling(tmp_path):
    result = NastranSolver(work_dir=tmp_path).solve(_plate_in_compression())
    assert result.status is SolverStatus.FAILED and "UnsupportedFeatureError" in result.message


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_calculix_buckling_agrees_with_native_solver(tmp_path):
    model = _plate_in_compression()
    native = ShellFemSolver().solve(model)
    ccx = CalculixSolver(work_dir=tmp_path, threads=2).solve(model)
    assert ccx.ok, ccx.message
    assert np.allclose(ccx.buckling_factors, native.buckling_factors, rtol=0.01)
    a = np.array([native.buckling_shapes[0][n] for n in model.mesh.node_ids]).ravel()
    b = np.array([ccx.buckling_shapes[0][n] for n in model.mesh.node_ids]).ravel()
    assert (a @ b) ** 2 / ((a @ a) * (b @ b)) > 0.99  # modal assurance criterion


def test_calculix_deck_merges_identical_plies_of_thick_laminates(cfrp, tmp_path):
    lam = Laminate.from_angles(cfrp, [0] * 14 + [45, 45], 0.5e-3)
    mesh = FEAMesh.rectangular_plate(0.2, 0.2, 2, 2, lam, FSDTModel())
    model = ShellCase(
        mesh,
        simply_supported(mesh, 0.2, 0.2),
        LoadCase().add_pressure(1.0e3),
        "thick",
        monitor_elements=(1,),
    )
    deck = CalculiXDeckWriter().write(model, tmp_path, "job")
    section = deck.path.read_text().split("COMPOSITE")[1].split("*")[0].strip().splitlines()[1:]
    assert [float(row.split(",")[0]) for row in section] == pytest.approx([7.0e-3, 1.0e-3])
    expected = [-0.5e-3 + s * 3.5e-3 / np.sqrt(3.0) for s in (-1, 1)] + [
        3.5e-3 + s * 0.5e-3 / np.sqrt(3.0) for s in (-1, 1)
    ]
    assert np.allclose(deck.layer_heights[1], expected)  # two Gauss heights in each merged layer


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_calculix_prints_stresses_of_a_laminate_with_many_plies(cfrp, tmp_path):
    lam = Laminate.from_angles(cfrp, [0] * 20, 0.5e-3)
    mesh = FEAMesh.rectangular_plate(0.2, 0.2, 4, 4, lam, FSDTModel())
    model = ShellCase(
        mesh,
        simply_supported(mesh, 0.2, 0.2),
        LoadCase().add_pressure(1.0e4),
        "many_plies",
        monitor_elements=(6,),
    )
    native = ShellFemSolver().solve(model)
    ccx = CalculixSolver(work_dir=tmp_path).solve(model)
    assert ccx.ok, ccx.message
    assert native.max_abs_displacement(2) == pytest.approx(ccx.max_abs_displacement(2), rel=0.05)
    assert len(ccx.profile(6, "material").z) == 2


# ------------------------------------------------- element types in the decks
@pytest.mark.parametrize("element", ["quad8_curved", "tri6"])
def test_curved_elements_are_written_to_both_decks(cfrp, element, tmp_path):
    lam = Laminate.from_angles(cfrp, [0, 90], 0.25e-3)
    named = CylindricalPanelBuilder(0.1, 0.1, 2, 2, 0, 60, element=element).build_named(
        lam, FSDTModel()
    )
    model = ShellCase(
        named.mesh, BoundaryConditions().clamp(named.nodes("x0")), LoadCase().add_pressure(1e3)
    )
    ccx = CalculiXDeckWriter().write(model, tmp_path, "job").path.read_text()
    bdf = NastranDeckWriter().write(model, tmp_path, "job").path.read_text()
    assert ("TYPE=S8R" if element == "quad8_curved" else "TYPE=S6") in ccx
    assert ("CQUAD8" if element == "quad8_curved" else "CTRIA6") in bdf
    assert not ccx.count("** midside")  # quadratic elements are written without inserted nodes


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_curved_quad8_agrees_with_calculix_on_a_clamped_panel(cfrp, tmp_path):
    lam = Laminate.from_angles(cfrp, [0, 90, 90, 0], 0.25e-3)
    named = CylindricalPanelBuilder(0.2, 0.2, 8, 8, 0, 60, element="quad8_curved").build_named(
        lam, FSDTModel()
    )
    model = ShellCase(
        named.mesh,
        BoundaryConditions().clamp(named.nodes("x0") + named.nodes("x1")),
        LoadCase().add_pressure(1e4),
    )
    native = ShellFemSolver().solve(model)
    ccx = CalculixSolver(work_dir=tmp_path).solve(model)
    assert ccx.ok, ccx.message
    assert native.max_abs_displacement(2) == pytest.approx(ccx.max_abs_displacement(2), rel=0.01)


def test_decks_refuse_solid_elements(cfrp, tmp_path):
    from shell_fem import solid_block

    lam = Laminate.from_angles(cfrp, [0, 90, 0], 0.25e-3)
    mesh = FEAMesh()
    block = solid_block(mesh, lam, 0.01, 0.01, 2, 2, element="hex8")
    model = ShellCase(mesh, BoundaryConditions().fix(block.nodes("x0"), (0, 1, 2)), LoadCase())
    with pytest.raises(UnsupportedFeatureError, match="hex8"):
        CalculiXDeckWriter().write(model, tmp_path, "job")
    with pytest.raises(UnsupportedFeatureError, match="hex8"):
        NastranDeckWriter().write(model, tmp_path, "job")


@pytest.mark.parametrize(
    "element, ccx_type, nastran_card", [("tri3", "S6", "CTRIA3"), ("quad8", "S8R", "CQUAD8")]
)
def test_decks_write_tri3_and_quad8(cfrp, tmp_path, element, ccx_type, nastran_card):
    lam = Laminate.from_angles(cfrp, [0, 90], 0.5e-3)
    mesh = RectangularPlateBuilder(0.2, 0.2, 3, 3, element=element).build(lam, FSDTModel())
    model = ShellCase(
        mesh, simply_supported(mesh, 0.2, 0.2), LoadCase().add_pressure(1e3), "elements"
    )
    ccx = CalculiXDeckWriter().write(model, tmp_path, "ccx").path.read_text()
    assert f"TYPE={ccx_type}" in ccx
    nas = NastranDeckWriter().write(model, tmp_path, "nas").path.read_text().splitlines()
    assert sum(line.startswith(nastran_card) for line in nas) == mesh.n_elements


def test_decks_carry_orientation_offset_springs_and_temperature_fields(cfrp, tmp_path):
    lam = Laminate.from_angles(cfrp, [0, 90], 0.5e-3).with_offset(0.5e-3)
    named = RectangularPlateBuilder(0.2, 0.2, 2, 2).build_named(lam, FSDTModel())
    mesh = named.mesh
    mesh.set_material_axis(FixedDirection((0.0, 1.0, 0.0)))
    bcs = simply_supported(mesh, 0.2, 0.2).add_spring(
        [mesh.closest_node((0.1, 0.1))], [DOF.UZ], 1e5
    )
    loads = LoadCase().add_pressure(1e3)
    for eid, dT in zip(mesh.element_ids, (10.0, 20.0, 30.0, 40.0), strict=True):
        loads.set_hygrothermal(HygrothermalState(dT, temperature_gradient=1e3), element_ids=[eid])
    model = ShellCase(mesh, bcs, loads, "features")
    nas = NastranDeckWriter().write(model, tmp_path, "nas").path.read_text()
    assert "CORD2R" in nas and "CELAS2" in nas and "TEMPP1" in nas
    ccx = CalculiXDeckWriter()
    with pytest.raises(UnsupportedFeatureError):
        ccx.write(
            model, tmp_path, "ccx"
        )  # through-thickness gradients are not supported in CalculiX
    loads2 = LoadCase().add_pressure(1e3)
    text = ccx.write(ShellCase(mesh, bcs, loads2, "features2"), tmp_path, "ccx").path.read_text()
    assert "OFFSET=-0.5" in text and "SPRING1" in text
    assert "0, 1, 0, -1, 0, 0" in text
