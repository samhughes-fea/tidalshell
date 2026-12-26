"""One blade, one load case: kernel geometry, bem, the rotor, then the solvers.

The order is fixed. The kernel blade pinned on this branch is built first.
Chord, twist and aerofoil are that blade's stations. :func:`bem.aerodynamic_load_case`
is called once for them, with the operating point and the section polar passed
in (inflow, rotor speed, pitch, and the polar are not geometry). The distributed
lift, drag and pitch moment it returns are the load the production solve
receives. shell-fem then solves that mesh with the existing production call,
:meth:`tidalshell.solvers.shellfem.ShellFemRunner.solve`.

:func:`rotor_dynamics.assemble_rotor` places that one blade's modes on the hub
and shaft at the same rotor speed. The frequencies and mode shapes are the
blade modal model passed in. The loop does not solve a blade eigenproblem.

Nastran, MYSTRAN, CalculiX and the Gmsh comparison remesh run only when the
code already on this branch can start them. A solver that cannot be started
is recorded as not run. Nothing is installed to make one available.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from bem import (
    AerodynamicLoadCase,
    Inflow,
    OperatingPoint,
    OuterShape,
    SectionPolar,
    aerodynamic_load_case,
)
from rotor_dynamics import BladeModalModel, HubShaft, RotorResult, assemble_rotor

from .aero.rotor import section_polar as section_polar
from .core.types import FloatArray
from .loads.cards import SID_TRACTION, NodalForceLoad
from .model_options import options_of
from .results.record import (
    SOLVER_CALCULIX,
    SOLVER_GMSH,
    SOLVER_MYSTRAN,
    SOLVER_NASTRAN,
    BladeResult,
    ResultRecord,
    from_calculix,
    from_gmsh,
    from_mystran,
    from_nastran,
    from_shell_fem,
)
from .solvers.runner import SolverError, SolverResult, SolverRunner

if TYPE_CHECKING:
    from .app import BladeModel, BladeModelBuilder
    from .core.interfaces import LoadCaseSource
    from .params import ModelParams
    from .solvers.shellfem import ShellFemRunner

_AERO_SUBCASE = 5
_SPAN_ATOL = 1e-8
#: Cm is taken from the polar. A provider without pitching_moment returns 0,
#: which is "the polar has no Cm", not a measured section moment.
CM_PLACEHOLDER = (
    "pitch-moment coefficient is a placeholder (Cm = 0); no partial safety factors"
)


@dataclass(frozen=True, slots=True)
class DesignLoopResult:
    """The shared results record, the bem load, and the assembled rotor.

    ``blade`` is the modal model passed to :func:`rotor_dynamics.assemble_rotor`.
    Its frequencies and mode shapes are the caller's. The loop does not replace them.
    """

    record: ResultRecord
    load: AerodynamicLoadCase
    rotor: RotorResult
    blade: BladeModalModel


class Benchmark(Protocol):
    """One solver already wired. ``available`` is false when it cannot be started."""

    name: str

    @property
    def reason(self) -> str: ...

    def available(self) -> bool: ...

    def execute(self, params: ModelParams, model: BladeModel, source: LoadCaseSource,
                out_dir: Path | None) -> BladeResult: ...


def hub_radius(model: object) -> float:
    """Hub radius [m] of ``model``, or 0 when the model does not carry one."""
    geometry = getattr(model, "geometry", None)
    radius = getattr(geometry, "hub_radius", None)
    if radius is None:
        blade = getattr(getattr(model, "params", None), "blade", None)
        radius = getattr(blade, "hub_radius", None)
    return 0.0 if radius is None else float(radius)


def outer_shape(model: object) -> OuterShape:
    """Chord, twist and aerofoil at the kernel blade stations already on ``model``.

    ``r_m`` is the distance from the rotor axis: the station span coordinate
    plus :func:`hub_radius`. Mesh nodes stay on the span coordinate. The
    operating point and the section polar are not read from the blade.
    """
    blade = getattr(model, "kernel_blade", None)
    stations = () if blade is None else tuple(getattr(blade, "stations", ()))
    if not stations:
        raise SolverError("the design loop loads the kernel blade")
    hub = hub_radius(model)
    r_m: list[float] = []
    chord_m: list[float] = []
    twist_deg: list[float] = []
    aerofoil: list[str] = []
    for station in stations:
        r_m.append(hub + float(station.z))
        chord_m.append(float(station.chord))
        twist_deg.append(float(station.twist))
        foil = station.airfoil
        name = foil if isinstance(foil, str) else str(getattr(foil, "name", ""))
        aerofoil.append(name)
    hub_m = hub if hub > 0.0 else None
    tip_m = None if hub_m is None else r_m[-1]
    return OuterShape(r_m=tuple(r_m), chord_m=tuple(chord_m), twist_deg=tuple(twist_deg),
                      aerofoil=tuple(aerofoil), hub_radius_m=hub_m, tip_radius_m=tip_m)


def operating_point_from_params(params: ModelParams, *,
                                speed_m_s: float | None = None,
                                density_kg_m3: float | None = None,
                                rotor_speed_rad_s: float | None = None,
                                pitch_deg: float | None = None,
                                n_blades: int | None = None) -> OperatingPoint:
    """One operating point from ``params.aero``. Explicit arguments replace a field."""
    aero = params.aero
    speed = float(aero.velocity if speed_m_s is None else speed_m_s)
    density = float(aero.rho if density_kg_m3 is None else density_kg_m3)
    pitch = float(aero.pitch_deg if pitch_deg is None else pitch_deg)
    blades = int(aero.n_blades if n_blades is None else n_blades)
    if rotor_speed_rad_s is None:
        radius = float(params.blade.hub_radius) + float(params.blade.span)
        omega = float(aero.tsr) * speed / radius
    else:
        omega = float(rotor_speed_rad_s)
    return OperatingPoint(
        inflow=Inflow(speed_m_s=speed, density_kg_m3=density),
        rotor_speed_rad_s=omega, pitch_deg=pitch, n_blades=blades)


def blade_load_case(model: object, operating_point: OperatingPoint,
                    polar: SectionPolar) -> AerodynamicLoadCase:
    """The one aerodynamic load case :func:`run` solves, on :func:`outer_shape`."""
    rung = options_of(getattr(model, "params", None)).require_stage("loss_model")
    return aerodynamic_load_case(
        outer_shape(model), operating_point, polar, loss_model=rung)


def analyse_blade_load_case(model: object, operating_point: OperatingPoint,
                            polar: SectionPolar, *,
                            loss_model: str = "none") -> AerodynamicLoadCase:
    """Record a labelled loss-model variant. Does not call require_stage."""
    return aerodynamic_load_case(
        outer_shape(model), operating_point, polar, loss_model=loss_model)


def distributed_forces(nodes: FloatArray, load: AerodynamicLoadCase,
                       hub_radius: float = 0.0) -> FloatArray:
    """Nodal forces (n, 3) for one bem load case on kernel node coordinates ``nodes``.

    ``load.r_m`` is the distance from the rotor axis. Node ``z`` is the span
    coordinate, so the load stations are shifted by ``hub_radius`` before they
    are interpolated. Each span station of the nodes takes ``force_Y_n_per_m``
    (edgewise, along x) and ``force_X_n_per_m`` (flapwise, along y) there, times
    the tributary length between station midpoints. The section force is shared
    equally by the nodes at that station. The pitch moment is a couple about the
    station centroid in the same sense as bem's positive pitch (blade +x, leading
    edge to trailing edge, rotates toward +y), so the couple adds no force.
    """
    xyz = np.asarray(nodes, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        raise ValueError("kernel nodes are an (n, 3) array")
    stations = np.asarray(load.r_m, dtype=np.float64) - float(hub_radius)
    z = xyz[:, 2]
    if (float(z.min()) + _SPAN_ATOL < float(stations[0])
            or float(z.max()) - _SPAN_ATOL > float(stations[-1])):
        raise ValueError("the aerodynamic load does not cover the blade span")
    uniq, inverse = np.unique(np.round(z, 9), return_inverse=True)
    if uniq.size < 2:
        raise ValueError("the kernel blade needs at least two span stations")
    edges = np.empty(uniq.size + 1)
    edges[0] = uniq[0]
    edges[-1] = uniq[-1]
    edges[1:-1] = 0.5 * (uniq[:-1] + uniq[1:])
    length = np.diff(edges)
    counts = np.bincount(inverse, minlength=uniq.size)
    force_x = np.interp(uniq, stations, np.asarray(load.force_Y_n_per_m, dtype=np.float64))
    force_y = np.interp(uniq, stations, np.asarray(load.force_X_n_per_m, dtype=np.float64))
    moment = np.interp(uniq, stations, np.asarray(load.pitch_moment_nm_per_m, dtype=np.float64))
    forces = np.zeros((xyz.shape[0], 3))
    forces[:, 0] = force_x[inverse] * length[inverse] / counts[inverse]
    forces[:, 1] = force_y[inverse] * length[inverse] / counts[inverse]
    for station in range(uniq.size):
        chosen = np.flatnonzero(inverse == station)
        local = xyz[chosen, :2] - xyz[chosen, :2].mean(axis=0)
        polar = float(np.dot(local[:, 0], local[:, 0]) + np.dot(local[:, 1], local[:, 1]))
        torsion = float(moment[station] * length[station])
        if polar > 0.0 and torsion != 0.0:
            forces[chosen, 0] += torsion * (-local[:, 1]) / polar
            forces[chosen, 1] += torsion * local[:, 0] / polar
    return forces


def aerodynamic_load(model: BladeModel, load: AerodynamicLoadCase, name: str) -> NodalForceLoad:
    """``load`` as the nodal force case the production solve already accepts."""
    shell = model.kernel_shell
    if shell is None:
        raise SolverError("the design loop loads the kernel blade")
    nodes = np.asarray(shell.nodes, dtype=np.float64)  # type: ignore[attr-defined]
    forces = distributed_forces(nodes, load, hub_radius(model))
    index = np.arange(nodes.shape[0])
    return NodalForceLoad(index, forces, SID_TRACTION, name, _AERO_SUBCASE)


def run(params: ModelParams, load_case: str, operating_point: OperatingPoint,
        polar: SectionPolar, blade: BladeModalModel, hub_shaft: HubShaft, *,
        out_dir: str | Path | None = None,
        builder: BladeModelBuilder | None = None,
        solver: ShellFemRunner | None = None,
        benchmarks: Sequence[Benchmark] | None = None) -> DesignLoopResult:
    """Run one blade and one load case and write the shared results record.

    The outer shape is :func:`outer_shape` of the kernel blade. ``operating_point``
    and ``polar`` stay arguments. ``aerodynamic_load_case`` is called once.
    ``assemble_rotor`` is called with ``blade`` alone, so the assembled
    frequencies are that blade's frequencies. ``blade`` is not rebuilt and no
    blade eigenproblem is solved.
    """
    if not load_case:
        raise ValueError("the aerodynamic load case needs a name")
    if not isinstance(blade, BladeModalModel):
        raise TypeError("blade must be one BladeModalModel")
    if not isinstance(hub_shaft, HubShaft):
        raise TypeError("hub_shaft must be a HubShaft")
    if hub_shaft.azimuth_rad is not None and hub_shaft.azimuth_rad.shape != (1,):
        raise ValueError("this loop assembles one blade, so azimuth_rad has one entry")
    options_of(params).require_production()
    if builder is None:
        from .app import create_builder
        builder = create_builder()
    if not builder.kernel_mesh:
        raise SolverError("the design loop builds the kernel blade")
    if solver is None:
        from .app import create_solver
        solver = create_solver()
    model = builder.build(params)
    case = blade_load_case(model, operating_point, polar)
    source = aerodynamic_load(model, case, load_case)
    solved = solver.solve(model, [source])
    record = ResultRecord(params.name, load_case)
    record.write(from_shell_fem(model, solved, load_case))
    dest = None if out_dir is None else Path(out_dir)
    for probe in default_benchmarks() if benchmarks is None else benchmarks:
        _record_benchmark(probe, params, model, source, dest, record)
    assembled = assemble_rotor((blade,), hub_shaft, operating_point.rotor_speed_rad_s)
    if dest is not None:
        record.dump(dest / "results.json")
    return DesignLoopResult(record, case, assembled, blade)


def default_benchmarks() -> tuple[Benchmark, ...]:
    """Nastran, MYSTRAN, CalculiX, then the Gmsh comparison remesh."""
    probes: tuple[Benchmark, ...] = (_Nastran(), _Mystran(), _Calculix(), _Gmsh())
    return probes


def _record_benchmark(probe: Benchmark, params: ModelParams, model: BladeModel,
                      source: LoadCaseSource, out_dir: Path | None,
                      record: ResultRecord) -> None:
    if not probe.available():
        record.skip(probe.name, probe.reason)
        return
    try:
        record.write(probe.execute(params, model, source, out_dir))
    except (SolverError, ImportError, OSError) as exc:
        record.skip(probe.name, str(exc))


class _DeckSolver:
    """Nastran-family runner. The executable check is the one the runner already has."""

    name: str
    missing: str

    def __init__(self) -> None:
        self._ready = False

    def available(self) -> bool:
        self._ready = self._runner().available
        return self._ready

    @property
    def reason(self) -> str:
        return "" if self._ready else self.missing

    def _runner(self) -> SolverRunner:
        raise NotImplementedError

    def execute(self, params: ModelParams, model: BladeModel, source: LoadCaseSource,
                out_dir: Path | None) -> BladeResult:
        del params
        from .app import create_exporter

        runner = self._runner()
        with _Workspace(out_dir, self.name) as folder:
            written = create_exporter(runner.dialect).export(model, folder, [source])
            static = runner.run(written["model_static.bdf"]).raise_on_failure()
            modal = runner.run(written["model_modal.bdf"]).raise_on_failure()
        subcase = source.subcases()[0]
        return self._result(model, static, modal, subcase.label, subcase.id)

    def _result(self, model: BladeModel, static: SolverResult, modal: SolverResult,
                label: str, subcase: int) -> BladeResult:
        raise NotImplementedError


class _Nastran(_DeckSolver):
    name = SOLVER_NASTRAN
    missing = "Nastran executable not found"

    def _runner(self) -> SolverRunner:
        from .solvers.runner import NastranRunner
        return NastranRunner()

    def _result(self, model: BladeModel, static: SolverResult, modal: SolverResult,
                label: str, subcase: int) -> BladeResult:
        return from_nastran(model, static, modal, label, subcase)


class _Mystran(_DeckSolver):
    name = SOLVER_MYSTRAN
    missing = "MYSTRAN executable not found"

    def _runner(self) -> SolverRunner:
        from .solvers.runner import MystranRunner
        return MystranRunner()

    def _result(self, model: BladeModel, static: SolverResult, modal: SolverResult,
                label: str, subcase: int) -> BladeResult:
        return from_mystran(model, static, modal, label, subcase)


class _Calculix:
    name = SOLVER_CALCULIX
    missing = "CalculiX executable not found"

    def __init__(self) -> None:
        self._ready = False

    def available(self) -> bool:
        from .solvers.runner import CcxRunner
        self._ready = CcxRunner().available
        return self._ready

    @property
    def reason(self) -> str:
        return "" if self._ready else self.missing

    def execute(self, params: ModelParams, model: BladeModel, source: LoadCaseSource,
                out_dir: Path | None) -> BladeResult:
        del params
        from .app import CcxExporter
        from .solvers.runner import CcxRunner

        with _Workspace(out_dir, self.name) as folder:
            deck = CcxExporter().export(model, folder, [source])
            solved = CcxRunner().run(deck).raise_on_failure()
        return from_calculix(model, solved, source.subcases()[0].label)


class _Gmsh:
    name = SOLVER_GMSH

    def __init__(self) -> None:
        self._reason = "gmsh is not installed"

    def available(self) -> bool:
        self._reason = "gmsh is not installed"
        try:
            import gmsh  # noqa: F401
        except ImportError:
            return False
        except OSError as exc:
            self._reason = f"gmsh cannot be started: {exc}"
            return False
        self._reason = "the geometry kernel is not installed"
        try:
            import importlib
            importlib.import_module("implicit_geometry_kernel")
        except (ImportError, OSError):
            return False
        self._reason = ""
        return True

    @property
    def reason(self) -> str:
        return self._reason

    def execute(self, params: ModelParams, model: BladeModel, source: LoadCaseSource,
                out_dir: Path | None) -> BladeResult:
        del model, out_dir
        from .app import create_builder

        comparison = create_builder(kernel_mesh=False).build(params)
        return from_gmsh(comparison, source.subcases()[0].label)


class _Workspace:
    """Directory for one benchmark deck. A caller-supplied ``out_dir`` is kept."""

    def __init__(self, out_dir: Path | None, name: str) -> None:
        self._out = out_dir
        self._name = name
        self._temp: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        if self._out is not None:
            folder = self._out / self._name
            folder.mkdir(parents=True, exist_ok=True)
            return folder
        self._temp = tempfile.TemporaryDirectory(prefix=f"tidalshell-{self._name}-")
        return Path(self._temp.name)

    def __exit__(self, *exc: object) -> None:
        if self._temp is not None:
            self._temp.cleanup()
