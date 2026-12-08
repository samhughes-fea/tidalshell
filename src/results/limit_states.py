"""Write shell and beam limit states onto a matrix run.

Only cases whose aerodynamic status is ``run`` are solved. ``awaiting_site`` and
``unresolved`` keep null slots. Buckling and blade vibration stay split into a
shell half and a beam half. :func:`rotor_dynamics.assemble_rotor` places the
modes those solvers already returned on the hub and shaft. It is not given a
blade eigenproblem to solve again. Rotating-frame terms, when selected, are
solved in 1d-fem; the rotor gyroscopic matrix stays zero.

The critical deflection is 10% of the blade length. A failure index at or above
1 is kept. A frequency comparison past 2% is kept. Nothing here changes the
mesh, the element count, or a partial safety factor.

``record_tracks`` writes ``run.timings`` from :func:`fold_reports`: the lossy
wall-clock totals. The collector's tree is kept on ``run.stage_reports``.
:func:`write_matrix_performance` prints that tree. A stage that does not run
is left out. A stage that fails keeps the seconds up to the failure and the
error text.

:mod:`tidalshell.results.limit_state_reports` reads a dump of this record and
writes the limit-state reports. It also writes the performance report from
``stage_reports`` when that tree is present. It does not solve. The
result-levels archive is the data behind those reports; it is written only
when ``store_result_levels`` is set.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from ..composite.materials import OrthotropicMaterial
from ..model_options import BEAM_ELEMENT, TIMOSHENKO_ELEMENT, ModelOptions
from ..stage_log import (
    STAGE,
    RunHeader,
    StageCollector,
    StageReport,
    collecting,
    echoing,
    fold_reports,
    stage,
)
from ..strength.evaluate import FailureEvaluator
from ..strength.recovery import POSITIONS, PlyResults
from .added_mass import Buoyancy, StripHeavePlates
from .matrix_run import STATUS_RUN, TRACKS, CaseRecord, MatrixRun
from .performance import write_performance_report
from .rotation_terms import eigen_settings, gyroscopic_in_blade, solves_variant, uses_added_mass

# Solved once per rotor and written on every solved case. The cases sum counts each once.
_SHARED_STAGES = frozenset({"shell_vibration", "beam_vibration"})

DEFLECTION_LIMIT = 0.10
DESIGN_LIFE_YEARS = 20.0
FREQUENCY_GATE = 0.02
_BEAM = BEAM_ELEMENT
_ORDERS = ("axial", "bending_y", "bending_z", "shear_y", "shear_z", "torsion", "load")

LoadCaseFn = Callable[[CaseRecord], object]
DistributedFn = Callable[[CaseRecord], np.ndarray]


@dataclass
class ShellModel:
    """A shell mesh and the load case built from one matrix case."""

    mesh: object
    boundary: object
    load_case: LoadCaseFn
    span_axis: int = 2
    #: Kernel station and region keyed by shell-fem element id.
    locators: dict[int, tuple[float, str]] | None = None


@dataclass
class BeamModel:
    """A straight beam whose nodes run along x, which is the blade span.

    ``distributed`` returns one row per sample, columns
    ``[x, y, z, Fx, Fy, Fz, Mx, My, Mz]`` in the beam axes. ``x`` is the span.
    """

    coordinates: np.ndarray
    section: dict[str, np.ndarray]
    material: dict[str, np.ndarray]
    outer_profile: np.ndarray
    distributed: DistributedFn
    element_type: str = _BEAM
    #: Per-element ``SectionAnalysis`` from anisotropic-section-model. None on scalars.
    section_analyses: tuple[Any, ...] | None = None
    #: Pretwist rate (rad/m) per element. None when the beam is not pretwisted.
    pretwist_rate: np.ndarray | None = None
    #: 1d-fem ``strip_heave`` plates per element (``results.added_mass``), placed by the
    #: geometry kernel. Needed on ``rotation_terms='added_mass'`` only.
    added_mass: StripHeavePlates | None = None
    #: Weight and buoyancy of the blade in water (``results.added_mass.Buoyancy``) from
    #: the kernel's outer-mould-line areas. Used on ``rotation_terms='added_mass'`` only.
    buoyancy: Buoyancy | None = None


@dataclass
class HubAssembly:
    """Published hub and shaft passed through to rotor-dynamics."""

    hub_mass_kg: float
    hub_inertia_kg_m2: float
    shaft_stiffness_nm_per_rad: float
    source: str


def record_tracks(run: MatrixRun, *, shell: ShellModel | None, beam: BeamModel | None,
                  hub: HubAssembly | None, blade_length_m: float,
                  materials: Sequence[OrthotropicMaterial] = (),
                  published_hz: Sequence[tuple[str, float]] = (),
                  sn_exponent: float | None = None,
                  store_result_levels: bool | Collection[str] = False,
                  include_plies: bool | Collection[str] = False,
                  options: ModelOptions | None = None) -> MatrixRun:
    """Solve every ``run`` case and write the nine slots and ``run.timings``.

    ``shell`` or ``beam`` may be absent. That half is recorded as a miss and the
    other half is still solved. ``sn_exponent`` is used only when the caller
    supplies one. This function does not choose one.
    ``store_result_levels`` writes the result-levels sidecar after a shell-fem
    solve and after a 1d-fem static run. True stores every solved case; a
    collection of ids stores those. Gauss, element, nodal and total are always
    in that archive. The ply level is large on a full-blade mesh, so it is written
    only when ``include_plies`` is true or names the case. The beam sidecar
    keeps the 1d-fem secondary and tertiary containers; the job tree is
    removed only after that archive is attached. The consistency ladder on
    the beam sidecar is a reported block, not a gate.

    ``timings`` holds one entry per solved case, plus ``fatigue``, ``cases_sum``
    and ``total`` for the run. Those values are :func:`fold_reports`: nested
    spans are dropped. ``stage_reports`` keeps every collected span, including
    depth, CPU seconds, measures and the error text. ``cases_sum`` adds the
    case stages and counts the shared vibration solves once, so it can be set
    beside ``total``. Bem seconds are the load run's ``aerodynamic_load_case``
    report.     ``options`` defaults to today's production rungs.     Timoshenko on a 6x6
    section, condensed refined zigzag (same 6 DOF as FSDT, whole-stack
    exact-plus-equilibrium recovery), and 1d-fem rotating-frame blade modes
    (centrifugal / Coriolis; rotor-dynamics stays assembly only) are labelled
    variants this checkout can run. They are not the default. Other beam-theory,
    kinematics and rotation-term variants are refused until they are implemented.
    """
    logging.disable(logging.INFO)
    try:
        return _record(run, shell, beam, hub, blade_length_m, materials, published_hz,
                       sn_exponent, store_result_levels, include_plies, options)
    finally:
        logging.disable(logging.NOTSET)


def _record(run: MatrixRun, shell: ShellModel | None, beam: BeamModel | None,
            hub: HubAssembly | None, blade_length_m: float,
            materials: Sequence[OrthotropicMaterial],
            published_hz: Sequence[tuple[str, float]], sn_exponent: float | None,
            store_result_levels: bool | Collection[str],
            include_plies: bool | Collection[str],
            options: ModelOptions | None) -> MatrixRun:
    chosen = options if options is not None else ModelOptions()
    chosen.require_stage("beam_theory")
    chosen.require_stage("shell_kinematics")
    chosen.require_stage("rotation_terms")
    length = float(blade_length_m)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("blade length must be positive")
    if sn_exponent is not None and (not math.isfinite(sn_exponent) or sn_exponent <= 0.0):
        raise ValueError("an S-N exponent must be positive")
    started = time.perf_counter()
    cases: dict[str, dict[str, object]] = {}
    timings: dict[str, object] = {"cases": cases}
    run.timings = timings
    sink: StageCollector | None = None
    collected: list[StageReport] = []

    def _fold(batch: list[StageReport]) -> dict[str, object]:
        collected.extend(batch)
        return fold_reports(batch)

    try:
        with echoing(), collecting() as sink:
            shell_modes = _shell_modes(shell) if shell is not None else _absent("shell vibration")
            beam_modes = _beam_modes(beam) if beam is not None else _absent("beam vibration")
            rotating_cache: dict[tuple[str, float], dict[str, object]] = {}
            shared = _fold(sink.take())
            shell_history: list[dict[str, object]] = []
            beam_history: list[dict[str, object]] = []
            for case in run.run_cases:
                try:
                    _write_case(run, case, shell, beam, hub, length, materials, shell_modes,
                                beam_modes, rotating_cache, shell_history, beam_history,
                                store_result_levels, include_plies, chosen)
                finally:
                    stages = _fold(sink.take())
                    for key, value in shared.items():
                        stages.setdefault(key, _copy_stage(value))
                    if case.id in run.bem_times:
                        stages["bem"] = run.bem_times[case.id]
                    cases[case.id] = stages
            for case in run.cases:
                if case.id in cases or case.id not in run.bem_times:
                    continue
                cases[case.id] = {"bem": run.bem_times[case.id]}
            with stage("tidalshell", "fatigue"):
                run.fatigue = _fatigue(shell_history, beam_history, materials, sn_exponent)
            fatigue = _fold(sink.take())
            if "fatigue" in fatigue:
                timings["fatigue"] = fatigue["fatigue"]
            compared = _frequency_rows(beam_modes, published_hz)
            if compared:
                run.misses = tuple([*run.misses, {
                    "track": "blade_vibration",
                    "mesh_retuned": False,
                    "partial_safety_factors": None,
                    "gate": FREQUENCY_GATE,
                    "comparisons": compared,
                    "miss": any(bool(row.get("miss")) for row in compared),
                }])
            return run
    finally:
        if sink is not None and sink.reports:
            rest = _fold(sink.take())
            if "fatigue" in rest:
                timings["fatigue"] = rest["fatigue"]
        if sink is not None:
            run.stage_reports = tuple(_stage_dict(item) for item in collected)
        timings["cases_sum"] = _cases_sum(cases)
        timings["total"] = time.perf_counter() - started + _bem_seconds(run)
        summary = logging.getLogger("tidalshell.analysis")
        summary.setLevel(STAGE)
        summary.log(STAGE, "analysis timings", extra={"analysis_timings": dict(timings)})


def write_matrix_performance(run: MatrixRun, docs_dir: str | Path) -> Path | None:
    """Write the collected stage tree beside the six limit-state reports.

    ``run.timings`` is left as the folded totals. This reads
    ``run.stage_reports``. A dump that has no tree writes nothing and does not
    invent spans.
    """
    reports = _reports(run.stage_reports)
    if not reports:
        return None
    dest = Path(docs_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{_stem(run.blade)}-performance.md"
    write_performance_report(reports, path, _run_header(run))
    return path


def _reports(stored: tuple[dict[str, Any], ...] | None) -> tuple[StageReport, ...]:
    if not stored:
        return ()
    return tuple(_report(item) for item in stored)


def _report(item: dict[str, Any]) -> StageReport:
    raw = item.get("measures") or {}
    measures: dict[str, int | float | str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(key, str) and _measure(value):
                measures[key] = value
    error = item.get("error")
    return StageReport(
        str(item["package"]), str(item["stage"]), float(item["seconds"]),
        None if error in (None, "") else str(error),
        int(item["depth"]), float(item["started"]), float(item["cpu_seconds"]),
        measures,
    )


def _measure(value: object) -> TypeGuard[int | float | str]:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def _stage_dict(item: StageReport) -> dict[str, Any]:
    return {
        "package": item.package,
        "stage": item.stage,
        "depth": item.depth,
        "seconds": item.seconds,
        "cpu_seconds": item.cpu_seconds,
        "measures": {key: item.measures[key] for key in sorted(item.measures)},
        "error": item.error,
        "started": item.started,
    }


def _run_header(run: MatrixRun) -> RunHeader | None:
    raw = run.run_header
    if not isinstance(raw, dict):
        return None
    python = raw.get("python")
    cpu = raw.get("cpu_count")
    revisions = raw.get("revisions")
    kept: dict[str, str] = {}
    if isinstance(revisions, dict):
        for name, sha in revisions.items():
            if isinstance(name, str) and isinstance(sha, str) and name and sha:
                kept[name] = sha
    return RunHeader(
        python if isinstance(python, str) and python else None,
        None if isinstance(cpu, bool) or not isinstance(cpu, int) else cpu,
        kept,
    )


def _stem(blade: str) -> str:
    """The same stem the six limit-state reports use."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in blade).strip("-")
    return cleaned or "blade"


def _write_case(run: MatrixRun, case: CaseRecord, shell: ShellModel | None,
                beam: BeamModel | None, hub: HubAssembly | None, length: float,
                materials: Sequence[OrthotropicMaterial], shell_modes: dict[str, object],
                beam_modes: dict[str, object],
                rotating_cache: dict[tuple[str, float], dict[str, object]],
                shell_history: list[dict[str, object]],
                beam_history: list[dict[str, object]],
                store_result_levels: bool | Collection[str],
                include_plies: bool | Collection[str],
                options: ModelOptions) -> None:
    if case.status != STATUS_RUN:
        return
    shell_def, shell_stress, shell_strain, shell_peak, shell_buckle, solved = _shell_case(
        shell, case, length, options)
    store = _wants_levels(store_result_levels, case.id)
    beam_def, beam_stress, beam_strain, beam_peak, beam_buckle, built, runner = _beam_case(
        beam, case, length, store_levels=store)
    try:
        with stage("tidalshell", "comparison"):
            comparison = _comparison(shell_stress, shell_strain, beam_stress, beam_strain)
        if isinstance(beam_stress, dict) and "miss" not in beam_stress:
            beam_stress = {**beam_stress, "comparison": comparison["stress"]}
        if isinstance(beam_strain, dict) and "miss" not in beam_strain:
            beam_strain = {**beam_strain, "comparison": comparison["strain"]}
        if isinstance(shell_stress, dict) and "miss" not in shell_stress:
            shell_stress = {**shell_stress, "failure_indices": _indices(shell_stress, materials)}
            shell_history.append({"case_id": case.id, "peak_stress_pa": shell_peak})
        if isinstance(beam_stress, dict) and "miss" not in beam_stress:
            beam_history.append({"case_id": case.id, "peak_stress_pa": beam_peak})
        slots = {
            "shell_deflection": shell_def,
            "beam_deflection": beam_def,
            "outer_ply_clpt_stress": shell_stress,
            "outer_ply_clpt_strain": shell_strain,
            "extreme_fibre_beam_stress": beam_stress,
            "extreme_fibre_beam_strain": beam_strain,
            "buckling": {
                "shell": shell_buckle, "beam": beam_buckle,
                "partial_safety_factors": None, "mesh_retuned": False,
            },
            "blade_vibration": _blade_vibration(
                shell_modes, beam_modes, rotating_cache, beam, case, options),
            "rotor_vibration": _rotor(
                case, hub, run.n_blades, shell_modes,
                _rotor_beam_modes(beam_modes, rotating_cache, beam, case, options)),
        }
        for name in TRACKS:
            run.write_track(case.id, name, slots[name])
        if solved is not None and store:
            _store_result_levels(run, case, shell, solved, include_plies)
        if runner is not None and store:
            _store_beam_result_levels(run, case, built, runner)
    finally:
        if built is not None:
            shutil.rmtree(built["temp"], ignore_errors=True)


def _shell_case(shell: ShellModel | None, case: CaseRecord, length: float,
                options: ModelOptions,
                ) -> tuple[object, object, object, float | None, object, object | None]:
    if shell is None:
        miss = _absent("the shell mesh was not supplied")
        return miss, miss, miss, None, miss, None
    try:
        from shell_fem import StructuralGlobalSolver, deflection_profile, outer_ply_stress_strain

        from .shell_kinematics import stack_stress_strain, uses_stack_recovery
        with stage("shell_fem", "shell_static"):
            load = shell.load_case(case)
            solved = StructuralGlobalSolver().solve(shell.mesh, shell.boundary, load)
            profile = deflection_profile(solved, axis=shell.span_axis)
        if uses_stack_recovery(options):
            with stage("shell_fem", "stack_ply"):
                field = stack_stress_strain(solved)
        else:
            with stage("shell_fem", "outer_ply"):
                field = outer_ply_stress_strain(solved)
    except (RuntimeError, ValueError, TypeError) as exc:
        miss = _absent(str(exc))
        return miss, miss, miss, None, miss, None
    translation = np.asarray(profile.translation, dtype=float)
    peak = _peak(translation)
    stress = _ply("stress", field, shell.span_axis)
    strain = _ply("strain", field, shell.span_axis)
    buckle = _timed_miss("shell_fem", "shell_buckling", lambda: _shell_buckling(shell, load))
    return (
        _motion(profile.stations, translation, profile.rotation, profile.twist, length, peak,
                {"axis": int(profile.axis)}),
        stress, strain, _ply_peak(field), buckle, solved,
    )


def _beam_case(beam: BeamModel | None, case: CaseRecord, length: float,
               *, store_levels: bool = False,
               ) -> tuple[object, object, object, float | None, object, dict[str, object] | None,
                          object | None]:
    if beam is None:
        miss = _absent("the beam model was not supplied")
        return miss, miss, miss, None, miss, None, None
    built: dict[str, object] | None = None
    runner: object | None = None
    try:
        from onedfem.post_processing.limit_states import deflection_profile, extreme_fibre_profile
        with stage("onedfem", "beam_static"):
            built = _elements(beam, beam.distributed(case))
            displacement, runner = _static(built, full=store_levels)
            profile = deflection_profile(built["coordinates"], displacement, beam.element_type)
        with stage("onedfem", "extreme_fibre"):
            fibre = extreme_fibre_profile(built["elements"], displacement, beam.outer_profile)
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if built is not None:
            shutil.rmtree(built["temp"], ignore_errors=True)
        miss = _absent(str(exc))
        return miss, miss, miss, None, miss, None, None
    buckle = _timed_miss("onedfem", "beam_buckling", lambda: _beam_buckle(built))
    translation = np.asarray(profile.displacement, dtype=float)[:, :3]
    peak = _peak(translation)
    stress_peak = float(np.max(np.abs(fibre.extreme_stress)))
    return (
        _motion(profile.s, translation, profile.displacement[:, 3:6], None, length, peak,
                {"position_m": _list(profile.position)}),
        {
            "s_m": _list(fibre.s), "y_m": _list(fibre.y), "z_m": _list(fibre.z),
            "stress_pa": _list(fibre.stress), "extreme_stress_pa": _list(fibre.extreme_stress),
            "partial_safety_factors": None, "mesh_retuned": False,
        },
        {
            "s_m": _list(fibre.s), "strain": _list(fibre.strain),
            "extreme_strain": _list(fibre.extreme_strain),
            "partial_safety_factors": None, "mesh_retuned": False,
        },
        stress_peak,
        buckle,
        built,
        runner,
    )


def _shell_buckling(shell: ShellModel, load: object) -> dict[str, object]:
    try:
        from shell_fem import linear_buckling
        buckle = linear_buckling(shell.mesh, shell.boundary, load, n_modes=1)
    except (RuntimeError, ValueError, TypeError) as exc:
        return _absent(str(exc))
    recorded = {
        "load_factors": _list(buckle.load_factors), "modes": _list(buckle.modes),
        "load_case": str(buckle.load_case), "partial_safety_factors": None,
    }
    span = _shell_mode_span(shell, buckle.modes)
    if span is not None:
        recorded["span"] = span
    return recorded


def _shell_modes(shell: ShellModel) -> dict[str, object]:
    try:
        from shell_fem import vibration_modes
        with stage("shell_fem", "shell_vibration"):
            modes = vibration_modes(shell.mesh, shell.boundary, n_modes=6)
    except (RuntimeError, ValueError, TypeError) as exc:
        return _absent(str(exc))
    frequencies = np.asarray(modes.frequencies_hz, dtype=float)
    shapes = np.asarray(modes.modes, dtype=float)
    return {
        "frequencies_hz": _list(frequencies),
        "angular_frequencies_rad_s": _list(modes.angular_frequencies_rad_s),
        "modes": _list(shapes),
        "modal_mass": [1.0] * int(frequencies.size),
        "partial_safety_factors": None,
        "mesh_retuned": False,
    }


def _beam_modes(beam: BeamModel, options: ModelOptions | None = None,
                omega: float | None = None) -> dict[str, object]:
    chosen = options if options is not None else ModelOptions()
    rotating = solves_variant(chosen, omega)
    built = None
    try:
        name = ("beam_in_water" if uses_added_mass(chosen)
                else "beam_rotating" if rotating else "beam_vibration")
        with stage("onedfem", name):
            built = _elements(beam, _quiet(beam))
            modes = _vibration_modes(built, chosen, omega)
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        return _absent(str(exc))
    finally:
        if built is not None:
            shutil.rmtree(built["temp"], ignore_errors=True)
    recorded: dict[str, object] = {
        "frequencies_hz": _list(modes.frequencies_hz),
        "modes": _list(modes.mode_shapes),
        "modal_mass": [1.0] * int(np.asarray(modes.frequencies_hz).size),
        "partial_safety_factors": None,
        "mesh_retuned": False,
    }
    if rotating:
        recorded["rotation_terms"] = chosen.rotation_terms
        recorded["rotor_speed_rad_s"] = 0.0 if omega is None else float(omega)
        recorded["gyroscopic"] = gyroscopic_in_blade(chosen)
    if uses_added_mass(chosen) and beam.added_mass is not None:
        recorded["added_mass"] = beam.added_mass.record()
    if uses_added_mass(chosen):
        recorded["buoyancy"] = None if beam.buoyancy is None else beam.buoyancy.record()
    return recorded


def _blade_vibration(
        shell_modes: dict[str, object], beam_modes: dict[str, object],
        rotating_cache: dict[tuple[str, float], dict[str, object]],
        beam: BeamModel | None, case: CaseRecord, options: ModelOptions,
) -> dict[str, object]:
    recorded: dict[str, object] = {
        "shell": shell_modes, "beam": beam_modes,
        "partial_safety_factors": None, "mesh_retuned": False,
    }
    rotating = _cached_rotating(rotating_cache, beam, case, options)
    if rotating is not None:
        recorded["beam_rotating"] = rotating
    return recorded


def _rotor_beam_modes(
        beam_modes: dict[str, object],
        rotating_cache: dict[tuple[str, float], dict[str, object]],
        beam: BeamModel | None, case: CaseRecord, options: ModelOptions,
) -> dict[str, object]:
    rotating = _cached_rotating(rotating_cache, beam, case, options)
    if rotating is not None and not rotating.get("miss"):
        return rotating
    return beam_modes


def _cached_rotating(
        rotating_cache: dict[tuple[str, float], dict[str, object]],
        beam: BeamModel | None, case: CaseRecord, options: ModelOptions,
) -> dict[str, object] | None:
    omega = 0.0 if case.rotor_speed_rad_s is None else float(case.rotor_speed_rad_s)
    if beam is None or not solves_variant(options, omega):
        return None
    key = (options.rotation_terms, omega)
    if key not in rotating_cache:
        rotating_cache[key] = _beam_modes(beam, options, omega)
    return rotating_cache[key]


def _rotor(case: CaseRecord, hub: HubAssembly | None, n_blades: int,
           shell_modes: dict[str, object], beam_modes: dict[str, object]) -> dict[str, object]:
    if hub is None:
        return {"shell": _absent("the hub and shaft were not supplied"),
                "beam": _absent("the hub and shaft were not supplied"),
                "partial_safety_factors": None, "mesh_retuned": False}
    from rotor_dynamics import HubShaft, assemble_rotor
    azimuth = _azimuths(case.azimuth_deg, n_blades)
    shaft = HubShaft(hub.hub_mass_kg, hub.hub_inertia_kg_m2, hub.shaft_stiffness_nm_per_rad,
                     azimuth_rad=azimuth)
    speed = 0.0 if case.rotor_speed_rad_s is None else float(case.rotor_speed_rad_s)
    halves = {}
    for name, modes in (("shell", shell_modes), ("beam", beam_modes)):
        if modes.get("miss"):
            halves[name] = modes
            continue
        blade = _modal(modes)
        if isinstance(blade, dict):
            halves[name] = blade
            continue
        # The modes are the ones already solved. Time assemble_rotor only.
        with stage("rotor_dynamics", "rotor_assembly"):
            assembled = assemble_rotor((blade,) * n_blades, shaft, speed)
        if not np.allclose(sorted(blade.frequencies_hz.tolist() * n_blades),
                           np.sort(assembled.frequencies_hz)):
            raise RuntimeError("rotor-dynamics changed the blade frequencies")
        halves[name] = {
            "frequencies_hz": _list(assembled.frequencies_hz),
            "rotor_speed_rad_s": assembled.rotor_speed_rad_s,
            "n_blades": n_blades,
            "blade_frequencies_hz": _list(blade.frequencies_hz),
            "source": hub.source,
            "partial_safety_factors": None,
        }
        participation = getattr(assembled, "participation", None)
        if participation is not None:
            halves[name]["participation"] = _list(participation)
    return {**halves, "partial_safety_factors": None, "mesh_retuned": False}


def _modal(modes: dict[str, object]) -> object:
    from rotor_dynamics import BladeModalModel

    frequencies = np.asarray(modes["frequencies_hz"], dtype=float).reshape(-1)
    shapes = np.asarray(modes["modes"], dtype=float)
    keep = frequencies > 0.0
    if not np.any(keep):
        return _absent("the blade modes have no positive frequency")
    frequencies = frequencies[keep]
    shapes = shapes[:, keep]
    mass = np.ones(frequencies.size)
    return BladeModalModel(frequencies, shapes, mass)


def _indices(stress: dict[str, object],
             materials: Sequence[OrthotropicMaterial]) -> dict[str, object]:
    if not materials:
        return _absent("no laminate allowables were supplied")
    values = np.asarray(stress["stress_material_pa"], dtype=float)
    elements = np.asarray(stress["element_ids"], dtype=int)
    order = {int(eid): i for i, eid in enumerate(dict.fromkeys(elements.tolist()))}
    ply = np.asarray(stress["ply_index"], dtype=int)
    face = [str(item) for item in stress["face"]]  # type: ignore[index]
    position = np.array([POSITIONS.index(name) if name in POSITIONS else 0 for name in face])
    plies = PlyResults(
        np.array([order[int(eid)] for eid in elements]), ply, position,
        np.asarray(stress["z_m"], dtype=float), np.zeros(len(elements), dtype=int),
        tuple(material.name for material in materials[:1]),
        np.asarray(stress["strain_material"], dtype=float), values)
    rated = FailureEvaluator(materials[:1], material_factor=1.0).evaluate(plies)
    failing = []
    summary = {}
    critical = None
    z_m = np.asarray(stress["z_m"], dtype=float)
    for name, index in rated.indices.items():
        finite = index[np.isfinite(index)]
        summary[name] = None if finite.size == 0 else float(np.max(finite))
        if finite.size:
            row = int(np.nanargmax(np.where(np.isfinite(index), index, -np.inf)))
            found = float(index[row])
            if critical is None or found > float(critical["index"]):
                critical = {
                    "element": int(elements[row]), "ply": int(ply[row]),
                    "face": face[row], "station_m": float(z_m[row]),
                    "criterion": name, "index": found,
                }
        for row in np.flatnonzero(np.isfinite(index) & (index >= 1.0)):
            failing.append({
                "element": int(elements[row]), "ply": int(ply[row]), "face": face[row],
                "criterion": name, "index": float(index[row]),
            })
    return {
        "indices": summary, "failing": failing, "critical": critical,
        "partial_safety_factors": None,
        "label": "partial safety factors are absent",
    }


def _comparison(shell_stress: object, shell_strain: object, beam_stress: object,
                beam_strain: object) -> dict[str, object]:
    stress = _along(shell_stress, beam_stress, "stress_material_pa", 0, "extreme_stress_pa")
    strain = _along(shell_strain, beam_strain, "strain_material", 0, "extreme_strain")
    return {"stress": stress, "strain": strain}


def _along(shell: object, beam: object, shell_key: str, column: int, beam_key: str,
           ) -> dict[str, object]:
    shell_missing = not isinstance(shell, dict) or shell.get("miss")
    beam_missing = not isinstance(beam, dict) or beam.get("miss")
    if shell_missing or beam_missing:
        return _absent("the shell and beam profiles are not both available")
    stations, low, high = _shell_span(shell, shell_key, column)
    beam_s = np.asarray(beam["s_m"], dtype=float)
    ends = np.asarray(beam[beam_key], dtype=float)
    if stations.size == 0 or beam_s.size == 0:
        return _absent("a profile has no stations")
    beam_low = np.interp(stations, beam_s, ends[:, 0])
    beam_high = np.interp(stations, beam_s, ends[:, 1])
    return {
        "stations_m": _list(stations),
        "shell_min": _list(low), "shell_max": _list(high),
        "beam_min": _list(beam_low), "beam_max": _list(beam_high),
        "peak_abs_difference": float(max(np.max(np.abs(low - beam_low)),
                                         np.max(np.abs(high - beam_high)))),
        "partial_safety_factors": None,
    }


def _shell_span(field: dict[str, object], key: str, column: int,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.asarray(field["xyz_m"], dtype=float)
    values = np.asarray(field[key], dtype=float)[:, column]
    axis = int(field.get("span_axis", 2))
    coord = xyz[:, axis]
    stations = []
    low = []
    high = []
    for station in _unique(coord):
        mask = np.abs(coord - station) <= 1e-8
        sample = values[mask]
        stations.append(station)
        low.append(float(np.min(sample)))
        high.append(float(np.max(sample)))
    return np.asarray(stations), np.asarray(low), np.asarray(high)


def _fatigue(shell_history: list[dict[str, object]], beam_history: list[dict[str, object]],
             materials: Sequence[OrthotropicMaterial], exponent: float | None) -> dict[str, object]:
    ultimate = materials[0].xt if materials and materials[0].xt > 0.0 else None
    return {
        "aim_years": DESIGN_LIFE_YEARS,
        "partial_safety_factors": None,
        "label": "partial safety factors are absent",
        "shell": _life(shell_history, ultimate, exponent),
        "beam": _life(beam_history, ultimate, exponent),
    }


def _life(history: list[dict[str, object]], ultimate: float | None,
          exponent: float | None) -> dict[str, object]:
    peaks = [float(row["peak_stress_pa"]) for row in history if row["peak_stress_pa"] is not None]
    peak = max(peaks) if peaks else None
    cycles = None
    reason = "the rotor file does not give the cycles in 20 years"
    if peak is None:
        reason = "there is no stress history"
    elif ultimate is None or exponent is None:
        reason = "no S-N exponent or ultimate stress was supplied; life in years is not computed"
    elif peak > 0.0:
        cycles = float((ultimate / peak) ** exponent)
        reason = ("N is the cycle count at the largest stress in the solved-case history. "
                  "The rotor file does not give how many of those cycles fall in 20 years")
    return {
        "history": history, "peak_stress_pa": peak, "cycles_n": cycles,
        "life_years": None, "aim_years": DESIGN_LIFE_YEARS, "reason": reason,
        "partial_safety_factors": None,
    }


def _frequency_rows(beam_modes: dict[str, object],
                    published: Sequence[tuple[str, float]]) -> list[dict[str, object]]:
    if not published or beam_modes.get("miss"):
        return []
    computed = [float(value) for value in beam_modes["frequencies_hz"]]  # type: ignore[index]
    rows = []
    for name, target in published:
        nearest = min(computed, key=lambda value: abs(value - target))
        relative = abs(nearest - target) / target if target else None
        rows.append({
            "name": name, "published_hz": float(target), "nearest_hz": nearest,
            "relative": relative, "miss": relative is not None and relative > FREQUENCY_GATE,
            "mesh_retuned": False,
        })
    return rows


def _elements(beam: BeamModel, distributed: np.ndarray) -> dict[str, object]:
    element_type = _element_class(beam.element_type)
    coordinates = np.asarray(beam.coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or coordinates.shape[0] < 2:
        raise ValueError("beam coordinates must have shape (n_nodes, 3)")
    n_elem = coordinates.shape[0] - 1
    ids = np.arange(coordinates.shape[0], dtype=np.int32)
    element_dictionary: dict[str, object] = {
        "ids": np.arange(n_elem, dtype=np.int32),
        "connectivity": np.array([[i, i + 1] for i in range(n_elem)], dtype=np.int32),
        "types": np.array([beam.element_type] * n_elem),
        "integration_orders": {name: np.full(n_elem, 4, dtype=np.int64) for name in _ORDERS},
    }
    if beam.section_analyses is not None:
        if len(beam.section_analyses) != n_elem:
            raise ValueError("section_analyses must have one entry per element")
        element_dictionary["section_analysis_per_element"] = tuple(beam.section_analyses)
    if beam.pretwist_rate is not None:
        rates = np.asarray(beam.pretwist_rate, dtype=float)
        if rates.shape != (n_elem,):
            raise ValueError("pretwist_rate must have shape (n_elem,)")
        element_dictionary["pretwist_rate"] = rates
    grid = {"coordinates": coordinates, "ids": ids}
    point = np.empty((0, 9))
    load = np.asarray(distributed, dtype=float)
    if load.size == 0:
        load = np.empty((0, 9))
    if load.ndim != 2 or load.shape[1] != 9:
        raise ValueError("a distributed beam load has shape (n, 9)")
    temp = tempfile.mkdtemp()
    job = os.path.join(temp, "job")
    for folder in ("element_stiffness_matrices", "element_force_vectors"):
        os.makedirs(os.path.join(job, folder))
    elements = []
    stiffness = []
    mass = []
    element_objects = []
    force_objects = []
    _silence()
    for eid in range(n_elem):
        element = element_type(
            element_id=eid, element_dictionary=element_dictionary, grid_dictionary=grid,
            material_dictionary=beam.material, section_dictionary=beam.section,
            point_load_array=point, distributed_load_array=load, job_results_dir=job)
        elements.append(element)
        element_objects.append(element.element_stiffness_matrix())
        force_objects.append(element.element_force_vector())
        stiffness.append(np.asarray(element_objects[-1].K_e, dtype=float))
        mass.append(np.asarray(element.element_mass_matrix().M_e, dtype=float))
    return {
        "elements": elements, "coordinates": coordinates, "stiffness": stiffness, "mass": mass,
        "element_objects": element_objects, "force_objects": force_objects, "temp": temp,
        "job": job, "grid": grid, "element_dictionary": element_dictionary,
        "ids": ids, "point": point, "distributed": load,
        "material": beam.material, "section": beam.section,
        "added_mass": beam.added_mass,
        "buoyancy": beam.buoyancy,
    }


def _element_class(name: str) -> type:
    import importlib

    if name == TIMOSHENKO_ELEMENT:
        module = importlib.import_module(
            "onedfem.pre_processing.element_library.linear.beam.fosdt"
            ".timoshenko.linear_timoshenko_3D")
        return module.LinearTimoshenkoBeamElement3D
    module = importlib.import_module(
        "onedfem.pre_processing.element_library.linear.beam.zosdt"
        ".euler_bernoulli.linear_euler_bernoulli_3D")
    return module.LinearEulerBernoulliBeamElement3D


def _static(built: dict[str, object], *, full: bool = False,
            ) -> tuple[np.ndarray, object | None]:
    from onedfem.simulation_runner.static.linear_static_simulation import (
        LinearStaticSimulationRunner,
    )

    runner = LinearStaticSimulationRunner(
        elements=np.asarray(built["elements"], dtype=object), grid_dictionary=built["grid"],
        element_dictionary=built["element_dictionary"], material_dictionary=built["material"],
        section_dictionary=built["section"], point_load_array=built["point"],
        distributed_load_array=built["distributed"],
        element_objects=np.asarray(built["element_objects"], dtype=object),
        force_objects=np.asarray(built["force_objects"], dtype=object), job_name="static",
        job_results_dir=str(built["job"]), simulation_settings={"solver": {"type": "direct"}})
    _silence()
    if not full:
        return np.asarray(runner.solve_linear_system_only(), dtype=float), None
    returned = runner.run()
    built["static_returned"] = returned
    displacement = getattr(returned, "displacements", None)
    if displacement is None:
        displacement = runner.U_global
    return np.asarray(displacement, dtype=float), runner


def _beam_buckle(built: dict[str, object]) -> dict[str, object]:
    try:
        from onedfem.post_processing.limit_states import buckling_result
        buckle = buckling_result(_buckling(built))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        return _absent(str(exc))
    recorded = {
        "load_factors": _list(buckle.load_factors), "modes": _list(buckle.mode_shapes),
        "partial_safety_factors": None,
    }
    span = _beam_mode_span(built, buckle.mode_shapes)
    if span is not None:
        recorded["span"] = span
    return recorded


def _buckling(built: dict[str, object]) -> object:
    from onedfem.simulation_runner.buckling.buckling_simulation import (
        LinearBucklingSimulationRunner,
    )

    settings = _spectral(built)
    settings["simulation_settings"] = {
        "solver": {"type": "direct"},
        "buckling": {"num_modes": 1, "buckling_prestress": "linear_static",
                     "buckling_load_factor": 1.0},
    }
    runner = LinearBucklingSimulationRunner(settings=settings, job_name="buckling")
    _silence()
    runner.run()
    return runner


def _vibration_modes(built: dict[str, object], options: ModelOptions,
                     omega: float | None) -> object:
    """Blade vibration modes from a still-air or rotating-frame eigen run.

    1d-fem's ``EigenSimulationRunner.run`` wraps still-air results. The
    rotating-frame path stores ``rotating_frame_result`` and does not set
    ``vibration_frequencies_hz``, so this reads that result when present.
    """
    from onedfem.post_processing.limit_states import blade_vibration_modes

    runner = _make_eigen_runner(built, options, omega)
    _silence()
    try:
        solved = runner.run()
    except RuntimeError:
        rotating = getattr(runner, "rotating_frame_result", None)
        if rotating is None:
            raise
        solved = None
    rotating = getattr(runner, "rotating_frame_result", None)
    if rotating is not None:
        return blade_vibration_modes(
            (rotating.frequencies_hz, np.asarray(rotating.modes.real, dtype=float)))
    if solved is not None:
        return blade_vibration_modes(solved)
    return blade_vibration_modes(runner)


def _make_eigen_runner(built: dict[str, object], options: ModelOptions,
                       omega: float | None) -> object:
    from onedfem.simulation_runner.eigen.eigen_simulation import EigenSimulationRunner

    origin = np.asarray(built["coordinates"][0], dtype=float)
    settings = _spectral(built)
    plates = built.get("added_mass")
    buoyancy = built.get("buoyancy")
    settings["simulation_settings"] = eigen_settings(
        options, omega, origin,
        None if plates is None else plates.settings(),  # type: ignore[attr-defined]
        None if buoyancy is None else buoyancy.settings())  # type: ignore[attr-defined]
    return EigenSimulationRunner(settings=settings, job_name="vibration")


def _spectral(built: dict[str, object]) -> dict[str, object]:
    return {
        "elements": np.asarray(built["elements"], dtype=object),
        "mesh_dictionary": {"node_ids": built["ids"], "coordinates": built["coordinates"]},
        "grid_dictionary": built["grid"],
        "element_dictionary": built["element_dictionary"],
        "material_dictionary": built["material"],
        "section_dictionary": built["section"],
        "point_load_array": built["point"],
        "distributed_load_array": built["distributed"],
        "job_results_dir": built["job"],
        "element_stiffness_matrices": np.stack(built["stiffness"]),  # type: ignore[arg-type]
        "element_mass_matrices": np.stack(built["mass"]),  # type: ignore[arg-type]
        "element_objects": np.asarray(built["element_objects"], dtype=object),
        "force_objects": np.asarray(built["force_objects"], dtype=object),
    }


def _motion(stations: object, translation: np.ndarray, rotation: object, twist: object,
            length: float, peak: float, extra: dict[str, object]) -> dict[str, object]:
    limit = DEFLECTION_LIMIT * length
    return {
        "stations_m": _list(stations), "translation_m": _list(translation),
        "rotation_rad": _list(rotation), "twist_rad": None if twist is None else _list(twist),
        "blade_length_m": length, "limit_m": limit, "peak_translation_m": peak,
        "miss": bool(peak > limit), "mesh_retuned": False, "partial_safety_factors": None,
        **extra,
    }


def _ply(kind: str, field: object, span_axis: int) -> dict[str, object]:
    base = {
        "element_ids": _list(field.element_ids), "face": [str(item) for item in field.face],
        "ply_index": _list(field.ply_index), "z_m": _list(field.z), "xyz_m": _list(field.xyz),
        "span_axis": int(span_axis), "partial_safety_factors": None, "mesh_retuned": False,
    }
    recoverer = getattr(field, "recoverer", None)
    if recoverer:
        base["recoverer"] = str(recoverer)
    if kind == "stress":
        base["stress_global_pa"] = _list(field.stress_global)
        base["stress_material_pa"] = _list(field.stress_material)
        base["strain_material"] = _list(field.strain_material)
        shear = getattr(field, "shear_global", None)
        if shear is not None:
            base["shear_global_pa"] = _list(shear)
            base["shear_material_pa"] = _list(field.shear_material)
            base["normal_stress_pa"] = _list(field.normal_stress)
    else:
        base["strain_global"] = _list(field.strain_global)
        base["strain_mechanical"] = _list(field.strain_mechanical)
        base["strain_material"] = _list(field.strain_material)
    return base


def _ply_peak(field: object) -> float:
    return float(np.max(np.abs(np.asarray(field.stress_material, dtype=float))))


def _shell_mode_span(shell: ShellModel, modes: object) -> dict[str, object] | None:
    """Section-mean translation of the first stored shell mode, along the span."""
    column = _first_column(modes)
    if column is None:
        return None
    try:
        from shell_fem.simulation_runner.shell_mesh import as_shell_mesh
        mesh = as_shell_mesh(shell.mesh)
        nodal = np.asarray(mesh.standard_array(column), dtype=float)
        xyz = np.asarray(mesh.coordinates_array(), dtype=float)
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if nodal.ndim != 2 or nodal.shape[0] != xyz.shape[0] or nodal.shape[1] < 3:
        return None
    return _section_amplitude(xyz[:, int(shell.span_axis)], nodal[:, :3])


def _beam_mode_span(built: dict[str, object], modes: object) -> dict[str, object] | None:
    """Nodal translation of the first stored beam mode, along the beam axis."""
    column = _first_column(modes)
    coordinates = np.asarray(built["coordinates"], dtype=float)
    if column is None or coordinates.ndim != 2 or coordinates.shape[0] < 2:
        return None
    n_nodes = coordinates.shape[0]
    if column.size % n_nodes != 0:
        return None
    per_node = column.size // n_nodes
    if per_node < 3:
        return None
    nodal = column.reshape(n_nodes, per_node)[:, :3]
    return _section_amplitude(coordinates[:, 0], nodal)


def _first_column(modes: object) -> np.ndarray | None:
    array = np.asarray(modes, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        return None
    return array[:, 0] if array.shape[1] >= 1 else None


def _section_amplitude(coord: np.ndarray, translation: np.ndarray) -> dict[str, object] | None:
    if coord.size == 0 or translation.shape[0] != coord.size:
        return None
    stations: list[float] = []
    amplitude: list[float] = []
    for station in _unique(coord):
        mask = np.abs(coord - station) <= 1e-8
        mean = translation[mask].mean(axis=0)
        stations.append(float(station))
        amplitude.append(float(np.linalg.norm(mean)))
    if not stations:
        return None
    return {"stations_m": stations, "amplitude": amplitude}


def _wants_levels(store: bool | Collection[str], case_id: str) -> bool:
    if isinstance(store, bool):
        return store
    return case_id in store


def _store_result_levels(
        run: MatrixRun, case: CaseRecord, shell: ShellModel | None, solved: object,
        include_plies: bool | Collection[str],
) -> None:
    """Write shell-fem levels. A failure is a stage error, not a track miss."""
    if shell is None:
        return
    try:
        from shell_fem import ResultsExtractor

        from .result_levels import from_extractor
        with stage("shell_fem", "result_levels"):
            extractor = ResultsExtractor(solved)
            commits = {}
            header = run.run_header
            if isinstance(header, dict):
                revisions = header.get("revisions")
                if isinstance(revisions, dict):
                    commits = {str(name): str(sha) for name, sha in revisions.items()
                               if isinstance(name, str) and isinstance(sha, str)}
            archive = from_extractor(
                extractor, locators=shell.locators, span_axis=shell.span_axis,
                suite_commits=commits, include_plies=_wants_levels(include_plies, case.id))
            from .energy_maps import with_energy_maps
            archive = with_energy_maps(archive)
        run.attach_result_levels(case.id, archive)
    except (RuntimeError, ValueError, TypeError):
        return


def _store_beam_result_levels(
        run: MatrixRun, case: CaseRecord, built: dict[str, object] | None, runner: object,
) -> None:
    """Keep 1d-fem containers in the sidecar. Failure is not a track miss."""
    if built is None:
        return
    try:
        from .result_levels import BEAM_SOLVER, from_beam
        with stage("onedfem", "result_levels"):
            commits = {}
            header = run.run_header
            if isinstance(header, dict):
                revisions = header.get("revisions")
                if isinstance(revisions, dict):
                    commits = {str(name): str(sha) for name, sha in revisions.items()
                               if isinstance(name, str) and isinstance(sha, str)}
            archive = from_beam(
                runner, coordinates=np.asarray(built["coordinates"], dtype=float),
                element_dictionary=built["element_dictionary"],  # type: ignore[arg-type]
                returned=built.get("static_returned"), span_axis=0, suite_commits=commits)
            from .energy_maps import with_energy_maps
            archive = with_energy_maps(archive)
        run.attach_result_levels(case.id, archive, solver=BEAM_SOLVER)
    except (RuntimeError, ValueError, TypeError, OSError):
        return


def _absent(reason: str) -> dict[str, object]:
    return {"miss": True, "reason": reason, "mesh_retuned": False, "partial_safety_factors": None}


def _peak(translation: np.ndarray) -> float:
    if translation.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(translation, axis=1)))


def _azimuths(azimuth_deg: float, n_blades: int) -> np.ndarray:
    start = math.radians(float(azimuth_deg))
    step = 2.0 * math.pi / n_blades
    return start + step * np.arange(n_blades)


def _unique(values: np.ndarray) -> list[float]:
    ordered = np.sort(values)
    picked = [float(ordered[0])]
    for value in ordered[1:]:
        if float(value) - picked[-1] > 1e-8:
            picked.append(float(value))
    return picked


def _quiet(beam: BeamModel) -> np.ndarray:
    return np.empty((0, 9))


def _list(values: object) -> list[object]:
    array = np.asarray(values)
    if array.ndim == 0:
        number = float(array)
        return [number]
    return array.tolist()


def _timed_miss(
        package: str, name: str, call: Callable[[], dict[str, object]],
) -> dict[str, object]:
    """Time ``call``. A miss result is reported as that stage's error."""
    result: dict[str, object] | None = None
    try:
        with stage(package, name):
            result = call()
            if result.get("miss"):
                reason = str(result.get("reason", "")) or "stage failed"
                raise RuntimeError(reason)
            return result
    except (RuntimeError, ValueError, TypeError, OSError):
        if result is not None:
            return result
        raise


def _copy_stage(value: object) -> object:
    if isinstance(value, dict):
        return dict(value)
    return value


def _cases_sum(cases: dict[str, dict[str, object]]) -> float:
    total = 0.0
    seen: set[str] = set()
    for stages in cases.values():
        for name, value in stages.items():
            if name in _SHARED_STAGES:
                if name in seen:
                    continue
                seen.add(name)
            total += _seconds(value)
    return total


def _bem_seconds(run: MatrixRun) -> float:
    return float(sum(_seconds(value) for value in run.bem_times.values()))


def _seconds(value: object) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        raw = value.get("seconds")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.0
        return float(raw)
    return 0.0


def _silence() -> None:
    logging.getLogger("onedfem").setLevel(logging.ERROR)
