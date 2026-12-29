"""Schema, locator, dump pointer and a tiny archive round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from laminate_constitutive_model import (
    CLPTModel,
    ElasticProperties3D,
    Laminate,
    MaterialCard,
    StrengthProperties3D,
)
from shell_fem import (
    DOF,
    BoundaryConditions,
    FEAMesh,
    LoadCase,
    ResultsExtractor,
    StructuralGlobalSolver,
)

from tidalshell.results.consistency import MESH_SWEEP_ABSENT
from tidalshell.results.limit_states import BeamModel, HubAssembly, ShellModel, record_tracks
from tidalshell.results.matrix_run import STATUS_AWAITING_SITE, STATUS_RUN, CaseRecord, MatrixRun
from tidalshell.results.result_levels import (
    BEAM_SOLVER,
    GROUPS,
    SCHEMA,
    Locator,
    ResultLevelsArchive,
    estimate_archive_bytes,
    from_extractor,
    locators_from_kernel,
    region_of,
)

# A full-blade production mesh of the size the limit-state reports record. No stored
# mesh is in this checkout, so size is scaled from the tiny archive below.
_FULL_ELEMENTS = 16652
_FULL_GAUSS_PER_ELEMENT = 4
_FULL_PLIES = 10
_FULL_PLY_POSITIONS = 3
_FULL_NODES = 17000


def _case(case_id: str, status: str, speed: float) -> CaseRecord:
    load = None if status != STATUS_RUN else {
        "inflow_m_s": 8.0, "density_kg_m3": 1.225, "rotor_speed_rad_s": speed,
        "pitch_deg": 0.0, "n_blades": 1, "z_m": [0.0, 0.5],
        "force_x_n_per_m": [0.0, 0.0], "force_y_n_per_m": [10.0, 10.0],
        "lift_n_per_m": [10.0, 10.0], "drag_n_per_m": [0.0, 0.0],
        "pitch_moment_nm_per_m": [0.0, 0.0],
        "inflow_angle_rad": [0.2, 0.2], "angle_of_attack_rad": [0.1, 0.1],
        "axial_induction": [0.3, 0.3], "tangential_induction": [0.01, 0.01],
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


def _tiny_archive() -> tuple[ResultLevelsArchive, object]:
    shell = _shell()
    solved = StructuralGlobalSolver().solve(
        shell.mesh, shell.boundary, shell.load_case(_run().case("1.1@V")))
    archive = from_extractor(
        ResultsExtractor(solved), span_axis=shell.span_axis, solver="shell-fem",
        suite_commits={"tidalshell": "abc1234"})
    return archive, solved


class _Part:
    def __init__(self) -> None:
        self.nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0],
                               [0.0, 0.0, 1.0], [0.2, 0.1, 0.5], [0.8, 0.1, 0.5],
                               [0.8, -0.1, 0.5], [0.2, -0.1, 0.5]])
        self.elements = ((0, 1, 2, 3), (4, 5, 6, 7))
        self.partition = ("spar_cap_suction_surface", "shear_web_1")
        self.layers = (("spar_cap_suction_surface", "skin_suction_surface"),
                       ("shear_web_1",))
        self.surface = ("skin", "web")
        self.stations = (0.5,)


def test_schema_lists_the_five_groups() -> None:
    assert SCHEMA == "tidalshell/result-levels@1"
    assert GROUPS == ("gauss", "ply", "element", "nodal", "total")
    locator = Locator(1.2, "cap", 17, gauss_index=2, ply_index=4, through_thickness_m=0.003)
    assert locator.region == "cap"
    assert locator.element_id == 17
    assert locator.gauss_index == 2
    assert locator.ply_index == 4


def test_region_follows_kernel_partition_and_layers() -> None:
    assert region_of(partition="spar_cap_suction_surface",
                     layers=("spar_cap_suction_surface", "skin_suction_surface"),
                     surface="skin") == "cap"
    assert region_of(partition="skin_pressure_surface", layers=("skin_pressure_surface",),
                     surface="skin") == "skin"
    assert region_of(partition="shear_web_1", layers=("shear_web_1",), surface="web") == "web"
    assert region_of(partition="rib_2", layers=("rib_2",), surface="rib") == "rib"
    # the kernel names the closure's partition after the skin
    assert region_of(partition="skin", layers=("skin",), surface="tip_closure") == "tip_closure"
    mapped = locators_from_kernel(_Part(), source_elements=((1,), (2, 3)))
    assert mapped[1][1] == "cap"
    assert mapped[2][1] == "web"
    assert mapped[3][1] == "web"
    assert mapped[1][0] == pytest.approx(0.5)


def test_dump_pointer_is_optional(tmp_path: Path) -> None:
    run = _run()
    path = run.dump(tmp_path / "dlc-matrix-run.json")
    loaded = MatrixRun.load(path)
    assert loaded.result_levels is None
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema"] == "tidalshell/dlc-matrix-run@1"
    assert doc["result_levels"] is None
    del doc["result_levels"]
    older = tmp_path / "older.json"
    older.write_text(json.dumps(doc), encoding="utf-8")
    restored = MatrixRun.load(older)
    assert restored.result_levels is None
    assert restored.case("1.1@V").tracks["shell_deflection"] is None


def test_tiny_archive_roundtrips_all_five_levels(tmp_path: Path) -> None:
    archive, solved = _tiny_archive()
    assert archive.index["schema"] == SCHEMA
    assert tuple(archive.index["groups"]) == GROUPS
    assert archive.index["solver"] == "shell-fem"
    assert archive.index["suite_commits"]["tidalshell"] == "abc1234"
    assert archive.index["units"]["stress"] == "Pa"
    assert "element local" in archive.index["frame"]["strains_resultants"]
    counts = archive.index["counts"]
    assert all(int(counts[name]) > 0 for name in GROUPS)
    gauss_region = archive.arrays["gauss_region"]
    assert all(str(value) for value in gauss_region)
    dest = archive.dump(tmp_path / "levels.json")
    loaded = ResultLevelsArchive.load(dest)
    extractor = ResultsExtractor(solved)
    gauss = extractor.gauss_points()
    nodes = extractor.nodes()
    totals = extractor.totals()
    assert loaded.arrays["gauss_N"] == pytest.approx(gauss.N)
    assert loaded.arrays["element_energy_total"] == pytest.approx(extractor.elements().energy_total)
    assert loaded.arrays["nodal_displacement"] == pytest.approx(nodes.displacement)
    assert loaded.arrays["total_strain_energy"][0] == pytest.approx(totals.strain_energy)
    assert loaded.arrays["ply_stress_material"].shape[0] == counts["ply"]
    assert loaded.index["locator"] == [
        "station_m", "region", "element_id", "gauss_index", "ply_index",
        "through_thickness_m",
    ]
    on_disk = loaded.size_bytes(dest)
    assert on_disk > 0
    scaled = estimate_archive_bytes(
        loaded, n_gauss=_FULL_ELEMENTS * _FULL_GAUSS_PER_ELEMENT,
        n_ply=_FULL_ELEMENTS * _FULL_GAUSS_PER_ELEMENT * _FULL_PLIES * _FULL_PLY_POSITIONS,
        n_element=_FULL_ELEMENTS, n_nodal=_FULL_NODES, on_disk=on_disk)
    # No stored 16,652-element mesh was present to measure. Ply dominates.
    assert scaled["ply"] > scaled["gauss"]
    assert scaled["all"] > scaled["element"]
    assert scaled["all"] > 0


def test_opt_in_shell_path_writes_the_dump_pointer(tmp_path: Path) -> None:
    run = record_tracks(
        _run(), shell=_shell(), beam=None, hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True, include_plies=True)
    run.run_header = {
        "python": "3.12.3", "cpu_count": 2,
        "revisions": {"shell-fem": "16d0aeec697c4090af9210bc3f75ade3a0ea0c47"},
    }
    path = run.dump(tmp_path / "dlc-matrix-run.json")
    loaded = MatrixRun.load(path)
    assert loaded.result_levels is not None
    relative = loaded.result_levels["1.1@V"]
    sidecar = path.parent / relative
    assert sidecar.is_file()
    archive = ResultLevelsArchive.load(sidecar)
    assert archive.index["schema"] == SCHEMA
    assert archive.index["suite_commits"]["shell-fem"].startswith("16d0aee")
    assert all(int(archive.index["counts"][name]) > 0 for name in GROUPS)
    skipped = record_tracks(
        _run(), shell=_shell(), beam=None, hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5)
    assert skipped.dump(tmp_path / "plain.json")
    assert MatrixRun.load(tmp_path / "plain.json").result_levels is None
    default = record_tracks(
        _run(), shell=_shell(), beam=None, hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True)
    default.dump(tmp_path / "default.json")
    pointer = MatrixRun.load(tmp_path / "default.json").result_levels
    assert pointer is not None
    without_ply = ResultLevelsArchive.load(tmp_path / pointer["1.1@V"])
    assert int(without_ply.index["counts"]["gauss"]) > 0
    assert int(without_ply.index["counts"]["ply"]) == 0
    assert int(without_ply.index["counts"]["element"]) > 0


def test_tiny_beam_archive_roundtrips_and_records_the_ladder(tmp_path: Path) -> None:
    run = record_tracks(
        _run(), shell=None, beam=_beam(), hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True)
    path = run.dump(tmp_path / "beam-run.json")
    loaded = MatrixRun.load(path)
    assert loaded.result_levels is not None
    key = f"1.1@V#{BEAM_SOLVER}"
    assert key in loaded.result_levels
    archive = ResultLevelsArchive.load(tmp_path / loaded.result_levels[key])
    assert archive.index["schema"] == SCHEMA
    assert archive.index["solver"] == BEAM_SOLVER
    counts = archive.index["counts"]
    assert int(counts["gauss"]) > 0
    assert int(counts["ply"]) == 0
    assert int(counts["element"]) == 4
    assert int(counts["nodal"]) == 5
    assert int(counts["total"]) == 1
    assert archive.arrays["gauss_energy_density"].shape[0] == counts["gauss"]
    assert "element_energy_total" in archive.arrays
    roundtrip = ResultLevelsArchive.load(archive.dump(tmp_path / "beam-levels.json"))
    assert roundtrip.arrays["element_energy_total"] == pytest.approx(
        archive.arrays["element_energy_total"])
    ladder = roundtrip.index["consistency"]
    assert ladder["gate"] is False
    assert ladder["pin_includes_pr71"] is True  # 1d-fem origin/main includes #71
    assert ladder["mesh_sweep"]["status"] == "absent"
    checks = ladder["checks"]
    for name in (
            "gauss_integrates_to_element", "element_sums_to_total",
            "total_equals_half_work", "reactions_balance_applied",
            "nodal_recovers_gauss",
    ):
        assert checks[name]["absent"] is False
        assert np.isfinite(checks[name]["relative"])
    assert checks["nodal_recovers_gauss"]["rule"].startswith("shape-function")
    assert roundtrip.index.get("pin_gap") is None


def test_mesh_sweep_is_absent() -> None:
    root = Path(__file__).resolve().parents[1]
    dumps = []
    for folder in (root / "runs", root / "docs"):
        if folder.is_dir():
            dumps.extend(folder.glob("**/*-result-levels/*.json"))
    assert dumps == []
    assert MESH_SWEEP_ABSENT["status"] == "absent"
    assert MESH_SWEEP_ABSENT["mesh_sizes"] is None
