"""Condensed refined zigzag is a labelled 6-DOF variant. Default FSDT is unchanged."""

from __future__ import annotations

import pytest
from laminate_constitutive_model.laminate_materials import MaterialCard
from laminate_constitutive_model.laminate_materials_3d import (
    ElasticProperties3D,
    StrengthProperties3D,
)
from shell_fem import (
    DOF,
    BoundaryConditions,
    FEAMesh,
    FSDTModel,
    Laminate,
    LoadCase,
    RefinedZigZagModel,
)

from tidalshell.composite.materials import OrthotropicMaterial
from tidalshell.model_options import ModelOptions
from tidalshell.results.limit_states import (
    FREQUENCY_GATE,
    ShellModel,
    record_tracks,
)
from tidalshell.results.matrix_run import STATUS_AWAITING_SITE, STATUS_RUN, CaseRecord, MatrixRun
from tidalshell.results.shell_kinematics import (
    overlay_from_tracks,
    same_dof_as_fsdt,
    uses_stack_recovery,
)
from tidalshell.solvers.shellfem import kinematics_model


def _run() -> MatrixRun:
    load = {
        "inflow_m_s": 8.0, "density_kg_m3": 1.225, "rotor_speed_rad_s": 1.2,
        "pitch_deg": 0.0, "n_blades": 1, "z_m": [0.0, 0.5],
        "force_x_n_per_m": [0.0, 0.0], "force_y_n_per_m": [10.0, 10.0],
        "lift_n_per_m": [10.0, 10.0], "drag_n_per_m": [0.0, 0.0],
        "pitch_moment_nm_per_m": [0.0, 0.0],
    }
    solved = CaseRecord(
        "1.1@V", "1.1", "power production", "", 8.0, "V",
        1.2, "rotor_speed_rated", 0.0, 0.0, STATUS_RUN, "", load)
    parked = CaseRecord(
        "6.1@site", "6.1", "power production", "", 8.0, "V",
        0.0, "rotor_speed_rated", 0.0, 0.0, STATUS_AWAITING_SITE, "", None)
    shape = {"z_m": [0.0, 0.5], "chord_m": [0.05, 0.05], "twist_deg": [0.0, 0.0],
             "aerofoil": ["plate", "plate"]}
    return MatrixRun(
        "strip", "wind", "toy", "toy.yaml", "rotor.yaml", 0.0, 0.0, 1.225, 1, 0.0,
        shape, {"label": "placeholder"}, (), (), (solved, parked))


def _cfrp() -> MaterialCard:
    return MaterialCard(
        "t300",
        ElasticProperties3D(181.0e9, 10.3e9, 10.3e9, 0.28, 0.28, 0.3, 7.17e9, 7.17e9, 3.0e9),
        StrengthProperties3D(1500.0e6, 1500.0e6, 40.0e6, 246.0e6, 68.0e6),
        density=1600.0,
    )


def _plate(kinematics) -> ShellModel:
    mesh = FEAMesh.rectangular_plate(
        0.06, 0.06, 4, 4, Laminate.from_angles(_cfrp(), [0.0, 90.0, 0.0], 1.0e-3), kinematics)
    boundary = BoundaryConditions().fix(mesh.node_ids, [DOF.UX, DOF.UY, DOF.RX, DOF.RY])
    boundary.clamp(mesh.nodes_on_line(0, 0.0))

    def load_case(case: CaseRecord) -> LoadCase:
        del case
        return LoadCase("plate").add_pressure(1.0e4)

    return ShellModel(mesh, boundary, load_case, span_axis=0)


def _allowables() -> OrthotropicMaterial:
    return OrthotropicMaterial(
        "t300", 181.0e9, 10.3e9, 0.28, 7.17e9, 1600.0, xt=1500.0e6, xc=1500.0e6,
        yt=40.0e6, yc=246.0e6, s=68.0e6)


def test_condensed_zigzag_is_labelled_and_keeps_fsdt_dof() -> None:
    options = ModelOptions(shell_kinematics="condensed_refined_zigzag")
    options.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        options.require_production()
    assert ModelOptions().shell_kinematics == "fsdt"
    zigzag = kinematics_model(options)
    fsdt = kinematics_model(ModelOptions())
    assert isinstance(zigzag, RefinedZigZagModel)
    assert zigzag.condensed is True
    assert isinstance(fsdt, FSDTModel)
    plate_fsdt = _plate(fsdt)
    plate_crz = _plate(zigzag)
    assert plate_fsdt.mesh.n_dof == plate_crz.mesh.n_dof
    assert same_dof_as_fsdt(plate_fsdt.mesh)
    assert same_dof_as_fsdt(plate_crz.mesh)
    assert FREQUENCY_GATE == 0.02
    assert uses_stack_recovery(options)
    assert not uses_stack_recovery(ModelOptions())


def test_zigzag_reads_the_whole_stack_fsdt_stays_outer_faces() -> None:
    material = _allowables()
    fsdt_run = record_tracks(
        _run(), shell=_plate(FSDTModel()), beam=None,
        hub=None, blade_length_m=0.06, materials=(material,))
    zigzag_run = record_tracks(
        _run(), shell=_plate(RefinedZigZagModel(condensed=True)), beam=None,
        hub=None, blade_length_m=0.06, materials=(material,),
        options=ModelOptions(shell_kinematics="condensed_refined_zigzag"))
    fsdt = fsdt_run.case("1.1@V").tracks["outer_ply_clpt_stress"]
    zigzag = zigzag_run.case("1.1@V").tracks["outer_ply_clpt_stress"]
    assert "recoverer" not in fsdt
    assert set(fsdt["face"]) <= {"bottom", "top"}
    assert zigzag["recoverer"] == "exact+equilibrium"
    assert set(zigzag["face"]) == {"bottom", "mid", "top"}
    assert set(zigzag["ply_index"]) == {0, 1, 2}
    assert len(zigzag["element_ids"]) == 4 * 4 * 3 * 3
    assert len(fsdt["element_ids"]) == 4 * 4 * 2
    assert "shear_global_pa" in zigzag
    assert "normal_stress_pa" in zigzag
    assert "shear_global_pa" not in fsdt
    hashin = zigzag["failure_indices"]["indices"]["hashin"]
    assert hashin is None or isinstance(hashin, float)
    overlay = overlay_from_tracks(zigzag_run, "condensed_refined_zigzag")
    held = overlay["shell_kinematics"]["condensed_refined_zigzag"]
    if hashin is not None:
        assert held["peak_hashin"] == pytest.approx(hashin)
    else:
        assert "peak_hashin" not in held
    assert ModelOptions().shell_kinematics == "fsdt"


def test_missing_allowables_leave_hashin_absent() -> None:
    run = record_tracks(
        _run(), shell=_plate(RefinedZigZagModel(condensed=True)), beam=None,
        hub=None, blade_length_m=0.06, materials=(),
        options=ModelOptions(shell_kinematics="condensed_refined_zigzag"))
    stress = run.case("1.1@V").tracks["outer_ply_clpt_stress"]
    assert stress["failure_indices"]["miss"] is True
    assert "allowables were supplied" in stress["failure_indices"]["reason"]
    overlay = overlay_from_tracks(run, "condensed_refined_zigzag")
    held = overlay.get("shell_kinematics", {}).get("condensed_refined_zigzag", {})
    assert "peak_hashin" not in held


def test_layerwise_stays_unimplemented() -> None:
    with pytest.raises(ValueError, match="shell_kinematics='layerwise'"):
        ModelOptions(shell_kinematics="layerwise").require_implemented()
    with pytest.raises(ValueError, match="shell_kinematics='clpt'"):
        kinematics_model(ModelOptions(shell_kinematics="clpt"))
