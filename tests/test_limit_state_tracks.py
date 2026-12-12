"""Solved matrix cases receive shell and beam limit states. Unsolved cases do not."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from laminate_constitutive_model.laminate_materials import MaterialCard
from laminate_constitutive_model.laminate_materials_3d import (
    ElasticProperties3D,
    StrengthProperties3D,
)
from shell_fem import (
    DOF,
    BoundaryConditions,
    CLPTModel,
    FEAMesh,
    Laminate,
    LoadCase,
)

from tidalshell.composite.materials import OrthotropicMaterial
from tidalshell.loads.matrix import run_dlc_matrix
from tidalshell.results.limit_states import (
    FREQUENCY_GATE,
    BeamModel,
    HubAssembly,
    ShellModel,
    record_tracks,
)
from tidalshell.results.matrix_run import (
    STATUS_AWAITING_SITE,
    STATUS_RUN,
    TRACKS,
    CaseRecord,
    MatrixRun,
)

ROOT = Path(__file__).resolve().parents[1]


def _case(case_id: str, status: str, speed: float) -> CaseRecord:
    load = None if status != STATUS_RUN else {
        "inflow_m_s": 8.0, "density_kg_m3": 1.225, "rotor_speed_rad_s": speed,
        "pitch_deg": 0.0, "n_blades": 1, "z_m": [0.0, 0.5],
        "force_x_n_per_m": [0.0, 0.0], "force_y_n_per_m": [10.0, 10.0],
        "lift_n_per_m": [10.0, 10.0], "drag_n_per_m": [0.0, 0.0],
        "pitch_moment_nm_per_m": [0.0, 0.0],
    }
    return CaseRecord(
        case_id, case_id.split("@")[0], "power production", "", 8.0, "V",
        speed, "rotor_speed_rated", 0.0, 0.0, status, "", load)


def _run() -> MatrixRun:
    shape = {"z_m": [0.0, 0.5], "chord_m": [0.05, 0.05], "twist_deg": [0.0, 0.0],
             "aerofoil": ["plate", "plate"]}
    return MatrixRun(
        "strip", "wind", "toy", "toy.yaml", "rotor.yaml", 0.0, 0.0, 1.225, 1, 0.0,
        shape, {"label": "placeholder"}, (), (),
        (_case("1.1@V", STATUS_RUN, 1.2), _case("6.1@site", STATUS_AWAITING_SITE, 0.0)))


def _aluminium() -> MaterialCard:
    return MaterialCard(
        "aluminium", ElasticProperties3D.isotropic(70.0e9, 0.3),
        StrengthProperties3D(1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6), density=2700.0)


def _shell() -> ShellModel:
    length, width, thickness = 0.5, 0.05, 0.005
    mesh = FEAMesh.rectangular_plate(
        length, width, 4, 1, Laminate.from_angles(_aluminium(), [0.0], thickness), CLPTModel())
    boundary = BoundaryConditions().fix(mesh.node_ids, [DOF.UY, DOF.RX])
    boundary.clamp(mesh.nodes_on_line(0, 0.0))

    def load_case(case: CaseRecord) -> LoadCase:
        force = 20.0 if case.id.startswith("1.1") else 10.0
        edge = mesh.nodes_on_line(0, length)
        # Compression gives a buckling factor. The transverse part bends the strip.
        return LoadCase(case.id).add_line_load(edge, (-force, 0.0, force / width))

    return ShellModel(mesh, boundary, load_case, span_axis=0)


def _beam() -> BeamModel:
    n_elem = 4
    length = 0.5
    modulus = 70.0e9
    inertia = 1.0e-9
    coordinates = np.array([[i * length / n_elem, 0.0, 0.0] for i in range(n_elem + 1)])
    section = {
        "A": np.full(n_elem, 1.0e-4), "I_x": np.full(n_elem, 1.0e-12),
        "I_y": np.full(n_elem, inertia), "I_z": np.full(n_elem, inertia),
        "J_t": np.full(n_elem, 1.0e-12),
    }
    material = {
        "E": np.full(n_elem, modulus), "G": np.full(n_elem, modulus / 2.6),
        "nu": np.full(n_elem, 0.3), "rho": np.full(n_elem, 2700.0),
    }

    def distributed(case: CaseRecord) -> np.ndarray:
        scale = 20.0 if case.id.startswith("1.1") else 10.0
        rows = np.zeros((2, 9))
        rows[:, 0] = (0.0, length)
        rows[:, 5] = scale
        return rows

    profile = np.array([[0.0, 0.01], [0.0, -0.01]])
    return BeamModel(coordinates, section, material, profile, distributed)


def test_solved_cases_receive_both_solvers_and_unsolved_cases_stay_empty() -> None:
    material = OrthotropicMaterial("aluminium", 70.0e9, 70.0e9, 0.3, 27.0e9, 2700.0, xt=1.0, xc=1.0,
                                   yt=1.0, yc=1.0, s=1.0)
    run = record_tracks(
        _run(), shell=_shell(), beam=_beam(),
        hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"), blade_length_m=0.5,
        materials=(material,), published_hz=(("first", 1.0e6),), sn_exponent=4.0)
    parked = run.case("6.1@site")
    assert parked.status == STATUS_AWAITING_SITE
    assert all(parked.tracks[name] is None for name in TRACKS)
    solved = run.case("1.1@V")
    shell_tip = solved.tracks["shell_deflection"]
    beam_tip = solved.tracks["beam_deflection"]
    assert shell_tip["limit_m"] == pytest.approx(0.05)
    assert shell_tip["miss"] is (shell_tip["peak_translation_m"] > shell_tip["limit_m"])
    assert beam_tip["limit_m"] == pytest.approx(0.05)
    assert beam_tip["miss"] is (beam_tip["peak_translation_m"] > beam_tip["limit_m"])
    assert beam_tip["mesh_retuned"] is False
    assert "load_factors" in solved.tracks["buckling"]["shell"]
    assert "load_factors" in solved.tracks["buckling"]["beam"]
    assert solved.tracks["blade_vibration"]["shell"]["frequencies_hz"]
    assert solved.tracks["blade_vibration"]["beam"]["frequencies_hz"]
    rotor = solved.tracks["rotor_vibration"]
    assert rotor["partial_safety_factors"] is None
    assert rotor["shell"]["blade_frequencies_hz"] == pytest.approx(
        solved.tracks["blade_vibration"]["shell"]["frequencies_hz"])
    assert rotor["shell"]["frequencies_hz"] == pytest.approx(
        solved.tracks["blade_vibration"]["shell"]["frequencies_hz"])
    failing = solved.tracks["outer_ply_clpt_stress"]["failure_indices"]["failing"]
    assert failing and failing[0]["index"] >= 1.0
    indices = solved.tracks["outer_ply_clpt_stress"]["failure_indices"]
    assert indices["partial_safety_factors"] is None
    assert "peak_abs_difference" in solved.tracks["extreme_fibre_beam_stress"]["comparison"]
    assert "peak_abs_difference" in solved.tracks["extreme_fibre_beam_strain"]["comparison"]
    assert run.fatigue["aim_years"] == 20.0
    assert run.fatigue["partial_safety_factors"] is None
    assert run.fatigue["shell"]["life_years"] is None
    assert run.fatigue["beam"]["life_years"] is None
    assert run.fatigue["shell"]["cycles_n"] > 0.0
    assert run.misses[0]["miss"] is True
    assert run.misses[0]["mesh_retuned"] is False
    assert run.misses[0]["gate"] == FREQUENCY_GATE
    assert run.partial_safety_factors is None
    text = (ROOT / "scripts" / "kernel_convergence.py").read_text(encoding="utf-8")
    pins = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "THRESHOLD = 0.02" in text
    # The version has one home, src/__init__.py, which pyproject.toml reads.
    assert '__version__ = "0.1.0"' in (ROOT / "src" / "__init__.py").read_text(encoding="utf-8")
    assert "implicit-geometry-kernel>=0.9.11,<0.9.12" in pins


_STAGE_KEYS = (
    "bem", "shell_static", "beam_static", "outer_ply", "extreme_fibre", "comparison",
    "shell_buckling", "beam_buckling", "shell_vibration", "beam_vibration", "rotor_assembly",
)


class _KernelStation:
    def __init__(self, z: float, chord: float, twist: float, name: str) -> None:
        self.z = z
        self.chord = chord
        self.twist = twist
        self.airfoil = name


class _KernelBlade:
    twist_sense = "nose_down"
    stations = (
        _KernelStation(0.0, 0.1, 0.0, "root"),
        _KernelStation(0.5, 0.08, 0.0, "tip"),
    )


def _polar(name: str, alpha: float) -> tuple[float, float, float]:
    assert name
    assert alpha == alpha
    return 0.1, 0.02, 0.0


def _stage_seconds(value: object) -> float:
    if isinstance(value, dict):
        seconds = value["seconds"]
        assert isinstance(seconds, float)
        assert seconds >= 0.0
        assert value["error"]
        return seconds
    assert isinstance(value, float)
    assert value >= 0.0
    return value


def test_stage_timings_cover_the_stand_in_case(tmp_path: Path) -> None:
    (tmp_path / "design_load_cases" / "wind").mkdir(parents=True)
    (tmp_path / "stand-in").mkdir()
    (tmp_path / "catalogue.yaml").write_text(
        "schema: 1\nblades:\n  stand-in:\n    folder: stand-in\n"
        "    dlc: {category: wind, template: toy, rotor: dlc_rotor.yaml}\n",
        encoding="utf-8")
    (tmp_path / "design_load_cases" / "wind" / "toy.yaml").write_text(
        "schema: dlc-template@1\ncategory: wind\n"
        "rotor_parameters: [V_r]\ndlcs:\n"
        "  - {id: \"1.1\", situation: power production, speeds: [V_r]}\n",
        encoding="utf-8")
    (tmp_path / "stand-in" / "dlc_rotor.yaml").write_text(
        "schema: dlc-rotor@1\nblade: stand-in\ncategory: wind\n"
        "template: toy\nparameters: {V_r: 8, rotor_speed_rated: 10}\n",
        encoding="utf-8")
    material = OrthotropicMaterial(
        "aluminium", 70.0e9, 70.0e9, 0.3, 27.0e9, 2700.0,
        xt=1.0, xc=1.0, yt=1.0, yc=1.0, s=1.0)
    run = record_tracks(
        run_dlc_matrix(
            "stand-in", _KernelBlade(), _polar, reference_root=tmp_path,
            hub_radius=0.2, n_blades=1, pitch_deg=0.0, azimuth_deg=0.0,
            density_kg_m3=1.225),
        shell=_shell(), beam=_beam(), hub=HubAssembly(10.0, 1.0, 1.0e6, "stand-in hub"),
        blade_length_m=0.5, materials=(material,), sn_exponent=4.0)
    timings = run.timings
    assert timings is not None
    cases = timings["cases"]
    assert isinstance(cases, dict)
    assert set(cases) == {"1.1@V_r"}
    stages = cases["1.1@V_r"]
    assert isinstance(stages, dict)
    spent = [_stage_seconds(stages[key]) for key in _STAGE_KEYS]
    for name in ("fatigue", "cases_sum", "total"):
        assert _stage_seconds(timings[name]) >= 0.0
    assert timings["total"] >= sum(spent)
