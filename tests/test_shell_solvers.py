"""Shell solvers behind one interface: shell-fem's adapters on tidalshell's contract.

The deck writers, readers and runners are shell-fem's and are tested there (its
``test_kernels``, ``test_generality``, ``test_gap_closure`` and recorded CalculiX numbers);
these tests cover what tidalshell adds: the case and result mapping, the registry, status
and failure handling, and that the writers are imported, not copied
(``docs/solver_adapters.md``). Runs of ``ccx`` are skipped where CalculiX is not installed.
Long lines are solver output fixtures (F06 tables), kept as the codes print them.
"""

# ruff: noqa: E501

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("shell_fem")

from laminate_constitutive_model import (
    FSDTModel,
    HygrothermalState,
    Laminate,
    create_default_library,
)
from shell_fem import (
    DOF,
    BoundaryConditions,
    FEAMesh,
    LoadCase,
    RectangularPlateBuilder,
    StressDistributionVerifier,
)

from tidalshell.solvers.contract import SolverStatus
from tidalshell.solvers.shell import (
    CalculixSolver,
    NastranSolver,
    ProcessRunner,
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
    monkeypatch.setattr(adapter.adapter, "executable_path", lambda: "/opt/fake/nastran")
    result = adapter.solve(model)
    assert result.status is SolverStatus.SUCCESS, result.message
    assert runner.calls[0][1] == "unit_model.bdf"
    assert result.max_abs_displacement(2) == pytest.approx(n * 1e-6)


def test_nastran_fatal_is_reported(model, tmp_path, monkeypatch):
    runner = FakeNastranRunner("*** USER FATAL MESSAGE 2101 (GP1):  bad grid\n")
    adapter = NastranSolver(work_dir=tmp_path, runner=runner)
    monkeypatch.setattr(adapter.adapter, "executable_path", lambda: "/opt/fake/nastran")
    result = adapter.solve(model)
    assert result.status is SolverStatus.FAILED and "FATAL" in result.message


# ----------------------------------------------------------------- CalculiX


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
        trailing_edge="pinch",
    )
    mesh = kernel_mesh.shell_mesh(geo, h=0.12, zs=list(np.linspace(0.0, 4.0, 9)))
    blade = BladeBuilder.from_shell_mesh(mesh, geo, exclude=("tip_closure",)).build(
        {"skin": skin, "web": skin, "cap": cap}, FSDTModel()
    )
    bcs = BoundaryConditions().clamp(blade.nodes("root"))
    loads = LoadCase().add_body_load((0.0, -9.81 * 50, 0.0))  # 50 g, so the deflection is not tiny
    tip = blade.nodes("tip")[0]
    return blade, ShellCase(blade.mesh, bcs, loads, "clamped_blade"), tip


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


# ------------------------------------------------- element types in the decks


# ----------------------------------------------------------------- one owner


def test_writers_and_readers_are_shell_fems_not_copies():
    import shell_fem.simulation_runner.backends as backends

    import tidalshell.solvers.shell as shell

    names = (
        "CalculiXDeckWriter",
        "CalculiXResultReader",
        "NastranDeckWriter",
        "NastranF06Reader",
        "ProcessRunner",
        "UnsupportedFeatureError",
        "DeckCatalogue",
    )
    for name in names:
        assert getattr(shell, name) is getattr(backends, name), name
    here = Path(shell.__file__).parent
    assert not [p.name for p in here.glob("*.py") if p.stem in {"calculix", "nastran", "decks"}]


def test_case_and_result_map_field_for_field(model):
    from tidalshell.solvers.shell import to_analysis_model, to_shell_result

    analysis = to_analysis_model(model)
    fields = (
        "mesh",
        "boundary_conditions",
        "load_case",
        "title",
        "monitor_elements",
        "buckling_modes",
    )
    for field in fields:
        assert getattr(analysis, field) == getattr(model, field)
    result = ShellFemSolver().adapter.run(analysis)
    mapped = to_shell_result("shell-fem", result)
    assert mapped.ok and mapped.solver == "shell-fem"
    assert (
        mapped.displacements is result.displacements
        and mapped.stress_profiles is result.stress_profiles
    )


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX (ccx) is not installed")
def test_calculix_result_carries_the_program_version(model, tmp_path):
    ccx = CalculixSolver(work_dir=tmp_path).solve(model)
    assert ccx.ok, ccx.message
    import shell_fem.simulation_runner.backends.base as base

    if "program_version" not in base.KernelResult.__dataclass_fields__:
        pytest.skip("pinned shell-fem predates program_version")
    assert ccx.info["program_version"]
