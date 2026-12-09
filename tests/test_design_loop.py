"""The design loop calls bem and rotor-dynamics for one blade and one load case.

This test does not run Nastran, MYSTRAN, CalculiX or Gmsh, and it does not
recompute blade modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bem import (
    AerodynamicLoadCase,
    Inflow,
    OperatingPoint,
    OuterShape,
    aerodynamic_load_case,
)
from rotor_dynamics import BladeModalModel, HubShaft, assemble_rotor

from tidalshell.composite.properties import ElementProperties
from tidalshell.design_loop import (
    blade_load_case,
    default_benchmarks,
    distributed_forces,
    outer_shape,
    run,
)
from tidalshell.mesh.shell import ShellMesh
from tidalshell.results.record import SOLVER_GMSH, SOLVER_SHELL_FEM, BladeResult
from tidalshell.solvers.runner import SolverError
from tidalshell.solvers.shellfem import ShellFemCase, ShellFemRun

ROOT = Path(__file__).resolve().parents[1]
_BEM_PIN = "dcdffb942692c84aa262dbdf39041ada2a8cc6d7"
_ROTOR_PIN = "253f79b8a1fe4a0cf10ad92648e9744249cb4fec"


@dataclass
class _Params:
    name: str = "tidal_12m"


class _FemMesh:
    def __init__(self, xyz: np.ndarray) -> None:
        self._xyz = {i + 1: xyz[i] for i in range(len(xyz))}

    def node_coordinates(self, nid: int) -> np.ndarray:
        return self._xyz[int(nid)]


class _Blade:
    def __init__(self, xyz: np.ndarray) -> None:
        self.mesh = _FemMesh(xyz)


class _Kernel:
    def __init__(self, xyz: np.ndarray, stations: tuple[float, ...]) -> None:
        self.nodes = xyz
        self.elements = ((0, 1, 2, 3), (4, 5, 6, 7))
        self.stations = stations


@dataclass
class _Foil:
    name: str = "plate"


@dataclass
class _Station:
    z: float
    chord: float
    twist: float
    airfoil: _Foil


class _KernelBlade:
    def __init__(self, stations: tuple[_Station, ...] | None = None) -> None:
        foil = _Foil()
        self.stations = stations or (
            _Station(10.0, 1.5, 0.0, foil), _Station(11.0, 1.5, 0.0, foil))


class _Geometry:
    def __init__(self, hub: float) -> None:
        self.hub_radius = hub


class _Model:
    def __init__(self, mesh: ShellMesh, kernel: object | None,
                 blade: _KernelBlade | None = None, hub: float = 0.0) -> None:
        self.params = _Params()
        self.mesh = mesh
        self.kernel_shell = kernel
        self.kernel_blade = blade if blade is not None else _KernelBlade()
        self.geometry = _Geometry(hub)
        n = mesh.n_elements
        self.properties = ElementProperties(
            np.ones(n, dtype=np.int32), np.zeros(n), np.ones(n), np.full(n, 2.0), (), ())


def _mesh() -> ShellMesh:
    xyz = np.array([
        [0.0, 0.0, 10.0], [1.0, 0.0, 10.0], [1.0, 1.0, 10.0], [0.0, 1.0, 10.0],
        [0.0, 0.0, 11.0], [1.0, 0.0, 11.0], [1.0, 1.0, 11.0], [0.0, 1.0, 11.0],
        [0.5, 0.5, 10.5],
    ])
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    zeros = np.zeros(2, dtype=np.int32)
    return ShellMesh(
        xyz, quads, zeros, zeros, zeros, np.zeros(2, dtype=np.int8),
        np.array([10.0, 11.0]), np.array([0, 1, 2, 3], dtype=np.int32))


def _polar(aerofoil: str, alpha_rad: float) -> tuple[float, float, float]:
    assert aerofoil == "plate"
    assert np.isfinite(alpha_rad)
    return 0.0, 0.04, 0.02


def _outer() -> OuterShape:
    return OuterShape(
        z_m=(10.0, 11.0), chord_m=(1.5, 1.5), twist_deg=(0.0, 0.0),
        aerofoil=("plate", "plate"))


def _point() -> OperatingPoint:
    return OperatingPoint(
        inflow=Inflow(speed_m_s=8.0, density_kg_m3=1.25),
        rotor_speed_rad_s=1.2, pitch_deg=0.0, n_blades=1)


def _blade() -> BladeModalModel:
    shapes = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    return BladeModalModel(
        frequencies_hz=np.array([3.5, 1.5]), mode_shapes=shapes, mass=np.array([1.0, 2.0]))


def _hub() -> HubShaft:
    return HubShaft(hub_mass_kg=800.0, hub_inertia_kg_m2=40.0, shaft_stiffness_nm_per_rad=1.0e6)


class _Builder:
    def __init__(self, order: list[str], model: _Model) -> None:
        self.kernel_mesh = True
        self._order = order
        self._model = model

    def build(self, params: object) -> _Model:
        assert getattr(params, "name", None) == "tidal_12m"
        self._order.append("kernel")
        return self._model


class _Solver:
    def __init__(self, order: list[str], run_out: ShellFemRun) -> None:
        self._order = order
        self._run = run_out
        self.loads: list[Any] = []

    def solve(self, model: object, loads: list[Any]) -> ShellFemRun:
        self._order.append("shell-fem")
        self.loads = list(loads)
        assert model is not None
        return self._run


class _Absent:
    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        self.executed = False

    def available(self) -> bool:
        return False

    def execute(self, params: object, model: object, source: object,
                out_dir: object) -> BladeResult:
        self.executed = True
        raise AssertionError(f"{self.name} was started")


class _Present:
    def __init__(self, result: BladeResult) -> None:
        self.name = result.solver
        self.reason = ""
        self.result = result

    def available(self) -> bool:
        return True

    def execute(self, params: object, model: object, source: object,
                out_dir: object) -> BladeResult:
        assert source.subcases()[0].label == "operating"  # type: ignore[attr-defined]
        return self.result


def _production() -> tuple[_Model, ShellFemRun]:
    mesh = _mesh()
    model = _Model(mesh, _Kernel(mesh.xyz[:8], (10.0, 11.0)))
    disp = {
        1: np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        5: np.array([0.0, 0.0, -2.0, 0.0, 0.0, 0.0]),
    }
    solved = ShellFemRun(_Blade(mesh.xyz), (ShellFemCase("operating", 5, disp),))
    return model, solved


def test_loop_calls_bem_and_assembles_the_given_blade_modes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tidalshell.design_loop as loop

    model, solved = _production()
    order: list[str] = []
    solver = _Solver(order, solved)
    probes = (
        _Absent("nastran", "Nastran executable not found"),
        _Absent("mystran", "MYSTRAN executable not found"),
        _Absent("calculix", "CalculiX executable not found"),
        _Absent("gmsh", "gmsh is not installed"),
    )
    blade = _blade()
    shapes = blade.mode_shapes
    calls = {"bem": 0, "rotor": 0}

    def aero(outer: OuterShape, point: OperatingPoint, polar: object,
             **kwargs: object) -> AerodynamicLoadCase:
        calls["bem"] += 1
        assert outer == _outer()
        assert outer == outer_shape(model)
        assert point.n_blades == 1
        assert polar is _polar
        assert kwargs.get("loss_model", "none") == "none"
        return aerodynamic_load_case(outer, point, polar, **kwargs)  # type: ignore[arg-type]

    def assemble(blades: tuple[BladeModalModel, ...], hub: HubShaft, speed: float,
                 loads: object = None):
        calls["rotor"] += 1
        assert len(blades) == 1 and blades[0] is blade
        assert loads is None
        assert speed == _point().rotor_speed_rad_s
        assert hub.hub_mass_kg == 800.0
        return assemble_rotor(blades, hub, speed, loads)

    monkeypatch.setattr(loop, "aerodynamic_load_case", aero)
    monkeypatch.setattr(loop, "assemble_rotor", assemble)
    result = run(
        _Params(), "operating", _point(), _polar, blade, _hub(),  # type: ignore[arg-type]
        out_dir=tmp_path, builder=_Builder(order, model), solver=solver,  # type: ignore[arg-type]
        benchmarks=probes)
    direct = aerodynamic_load_case(outer_shape(model), _point(), _polar)
    assembled = assemble_rotor((blade,), _hub(), _point().rotor_speed_rad_s)
    assert calls == {"bem": 1, "rotor": 1}
    assert order == ["kernel", "shell-fem"]
    assert all(not probe.executed for probe in probes)
    assert len(solver.loads) == 1
    assert solver.loads[0].label == "operating"
    nodes = model.kernel_shell.nodes  # type: ignore[attr-defined]
    forces = solver.loads[0].forces
    assert forces == pytest.approx(distributed_forces(nodes, direct))
    assert forces[:, 0].sum() == pytest.approx(0.5 * direct.force_x_n_per_m.sum())
    assert forces[:, 1].sum() == pytest.approx(0.5 * direct.force_y_n_per_m.sum())
    assert forces[:, 2].sum() == pytest.approx(0.0)
    assert result.load.lift_n_per_m == pytest.approx(direct.lift_n_per_m)
    assert result.load.drag_n_per_m == pytest.approx(direct.drag_n_per_m)
    assert result.load.pitch_moment_nm_per_m == pytest.approx(direct.pitch_moment_nm_per_m)
    assert result.record.production.solver == SOLVER_SHELL_FEM
    assert result.record.production.frequencies is None
    assert result.record.not_run == {
        "nastran": "Nastran executable not found",
        "mystran": "MYSTRAN executable not found",
        "calculix": "CalculiX executable not found",
        "gmsh": "gmsh is not installed",
    }
    assert set(result.record.entries) == {SOLVER_SHELL_FEM}
    saved = (tmp_path / "results.json").read_text(encoding="utf-8")
    assert "operating" in saved and "not_run" in saved
    assert result.rotor.frequencies_hz == pytest.approx(assembled.frequencies_hz)
    assert result.rotor.frequencies_hz == pytest.approx(np.sort(blade.frequencies_hz))
    assert result.rotor.modal_response is None
    assert result.rotor.rotor_speed_rad_s == 1.2
    assert result.blade is blade
    assert blade.mode_shapes is shapes


def test_a_benchmark_that_can_run_writes_the_record_and_a_failure_does_not() -> None:
    model, solved = _production()
    mesh = model.mesh
    comparison = _Model(mesh, None)
    from tidalshell.results.record import from_gmsh

    gmsh = from_gmsh(comparison, "operating")  # type: ignore[arg-type]
    failing = _Absent("nastran", "unused")
    failing.available = lambda: True  # type: ignore[method-assign]

    def boom(*_args: object) -> BladeResult:
        raise SolverError("deck failed")

    failing.execute = boom  # type: ignore[method-assign]
    order: list[str] = []
    result = run(
        _Params(), "operating", _point(), _polar, _blade(), _hub(),  # type: ignore[arg-type]
        builder=_Builder(order, model), solver=_Solver(order, solved),  # type: ignore[arg-type]
        benchmarks=(failing, _Present(gmsh)))
    assert result.record.entry(SOLVER_GMSH).mesh_id == gmsh.mesh_id
    assert result.record.not_run["nastran"] == "deck failed"
    assert "gmsh" not in result.record.not_run


def test_pitch_moment_is_a_couple_about_the_station() -> None:
    nodes = np.array([[1.0, 0.0, 10.0], [-1.0, 0.0, 10.0], [1.0, 0.0, 11.0], [-1.0, 0.0, 11.0]])
    zeros = np.zeros(2)
    moment = np.array([4.0, 4.0])
    load = AerodynamicLoadCase(
        _point(), np.array([10.0, 11.0]), zeros, zeros, moment, zeros, zeros,
        zeros, zeros, zeros, zeros)
    forces = distributed_forces(nodes, load)
    assert forces.sum(axis=0) == pytest.approx(0.0)
    for z in (10.0, 11.0):
        row = forces[np.abs(nodes[:, 2] - z) < 1e-12]
        arm = nodes[np.abs(nodes[:, 2] - z) < 1e-12]
        moment_z = float(np.sum(arm[:, 0] * row[:, 1] - arm[:, 1] * row[:, 0]))
        assert moment_z == pytest.approx(2.0)


def test_the_station_network_stack_is_gone_and_a_non_kernel_builder_is_refused() -> None:
    class Legacy:
        kernel_mesh = False

        def build(self, params: object) -> object:
            raise AssertionError("a non-kernel mesh was built")

    with pytest.raises(SolverError, match="kernel blade"):
        run(_Params(), "operating", _point(), _polar, _blade(), _hub(),  # type: ignore[arg-type]
            builder=Legacy(), solver=_Solver([], ShellFemRun(_Blade(np.zeros((1, 3))), ())))  # type: ignore[arg-type]
    assert not (ROOT / "src" / "extract").exists()
    assert not (ROOT / "src" / "composite" / "residual_mass.py").exists()
    joined = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert "def trailing_edge_wedge" not in joined


def test_default_benchmarks_report_why_they_cannot_start() -> None:
    names = [probe.name for probe in default_benchmarks()]
    assert names == ["nastran", "mystran", "calculix", "gmsh"]
    for probe in default_benchmarks():
        if not probe.available():
            assert probe.reason


def test_the_loop_calls_the_published_packages_and_does_not_recompute_modes() -> None:
    text = (ROOT / "src" / "design_loop.py").read_text(encoding="utf-8")
    lowered = text.lower()
    assert "from bem import" in text
    assert "from rotor_dynamics import" in text
    assert "aerodynamic_load_case(" in text
    assert "assemble_rotor(" in text
    for banned in ("onedfem", "1d_fem", "1d-fem", "cadquery", "opencascade",
                   "tidalshell.aero", "numpy.linalg.eig", "scipy.linalg"):
        assert banned not in lowered
    pins = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'numpy>=1.26' in pins and 'scipy>=1.11' in pins and 'numba>=0.59' in pins
    assert 'gmsh==4.15.2' in pins
    assert 'implicit-geometry-kernel>=0.9.10,<0.9.12' in pins
    assert f"bem.git@{_BEM_PIN}" in pins
    assert f"rotor-dynamics.git@{_ROTOR_PIN}" in pins
    gate = (ROOT / "scripts" / "kernel_convergence.py").read_text(encoding="utf-8")
    assert "THRESHOLD = 0.02" in gate


def test_kernel_stations_set_the_radii_and_the_forces_use_span() -> None:
    """A separate outer shape cannot disagree with the kernel blade.

    ``z_m`` is the rotor radius. Node z is the span coordinate, so the same
    load covers the mesh only after the hub radius is removed.
    """
    blade = _KernelBlade((
        _Station(0.0, 2.0, 8.0, _Foil("root")),
        _Station(2.0, 1.0, 1.0, _Foil("tip")),
    ))
    xyz = np.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 2.0], [-1.0, 0.0, 2.0],
    ])
    quads = np.array([[0, 1, 1, 0], [2, 3, 3, 2]], dtype=np.int32)
    zeros = np.zeros(2, dtype=np.int32)
    mesh = ShellMesh(xyz, quads, zeros, zeros, zeros, np.zeros(2, dtype=np.int8),
                     np.array([0.0, 2.0]), np.zeros(1, dtype=np.int32))
    model = _Model(mesh, _Kernel(xyz, (0.0, 2.0)), blade, hub=1.0)

    def polar(name: str, alpha: float) -> tuple[float, float, float]:
        assert name in {"root", "tip"}
        assert np.isfinite(alpha)
        return 0.0, 0.04, 0.02

    shape = outer_shape(model)
    assert shape.z_m == (1.0, 3.0)
    assert shape.chord_m == (2.0, 1.0)
    assert shape.twist_deg == (8.0, 1.0)
    assert shape.aerofoil == ("root", "tip")
    load = blade_load_case(model, _point(), polar)
    assert load.z_m == pytest.approx((1.0, 3.0))
    assert load.pitch_moment_nm_per_m != pytest.approx(0.0)
    forces = distributed_forces(xyz, load, 1.0)
    assert forces[:, 2].sum() == pytest.approx(0.0)
    with pytest.raises(ValueError, match="cover"):
        distributed_forces(xyz, load, 0.0)


def test_run_does_not_take_a_separate_outer_shape() -> None:
    import inspect

    names = list(inspect.signature(run).parameters)
    assert "outer_shape" not in names
    assert names[:5] == ["params", "load_case", "operating_point", "polar", "blade"]


def test_missing_kernel_stations_are_refused() -> None:
    model, solved = _production()
    model.kernel_blade = None
    with pytest.raises(SolverError, match="kernel blade"):
        run(_Params(), "operating", _point(), _polar, _blade(), _hub(),  # type: ignore[arg-type]
            builder=_Builder([], model), solver=_Solver([], solved))


def test_a_second_blade_azimuth_is_refused() -> None:
    hub = HubShaft(
        hub_mass_kg=1.0, hub_inertia_kg_m2=1.0, shaft_stiffness_nm_per_rad=1.0,
        azimuth_rad=(0.0, np.pi))
    with pytest.raises(ValueError, match="one blade"):
        run(_Params(), "operating", _point(), _polar, _blade(), hub,  # type: ignore[arg-type]
            builder=_Builder([], _production()[0]),  # type: ignore[arg-type]
            solver=_Solver([], _production()[1]))
