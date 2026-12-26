"""ASM 6x6 comparison and ply recovery on a small station. Catalogue-rotor cells stay absent."""

from __future__ import annotations

import json

import numpy as np
import pytest
from anisotropic_section_model.thin_walled import (
    MidlineGeometry,
    MidlineWall,
    WallLaminate,
)
from laminate_constitutive_model.laminate_materials import MaterialCard
from laminate_constitutive_model.laminate_materials_3d import (
    ElasticProperties3D,
    StrengthProperties3D,
)
from laminate_constitutive_model.laminate_mechanics import Ply
from shell_fem import (
    DOF,
    BoundaryConditions,
    CLPTModel,
    FEAMesh,
    Laminate,
    LoadCase,
    ResultsExtractor,
    StructuralGlobalSolver,
)

from tidalshell.results.consistency import MESH_SWEEP_ABSENT
from tidalshell.results.limit_states import BeamModel, HubAssembly, record_tracks
from tidalshell.results.matrix_run import STATUS_AWAITING_SITE, STATUS_RUN, CaseRecord, MatrixRun
from tidalshell.results.result_levels import BEAM_SOLVER, ResultLevelsArchive, from_extractor
from tidalshell.results.section_recovery import (
    ASM_FORCES,
    ONEDFEM_FORCES,
    PLY_POINT_ABSENT,
    PRODUCTION_INTEGRATOR,
    analyse_thin_walled,
    asm_stiffness,
    compare_asm_to_props,
    compare_asm_to_published,
    compare_ply_points,
    coupling_terms,
    forces_from_onedfem,
    load_published,
    named_from_asm,
    recover_plies,
    section_forces_at_station,
    shell_forces_at_station,
    wall_samples,
)
from tidalshell.section.props import WallBranch, thin_wall_properties

E, NU = 70e9, 0.3
G = E / (2.0 * (1.0 + NU))
CFRP = MaterialCard(
    "cfrp", ElasticProperties3D.from_ply_constants(140e9, 10e9, 0.3, 5e9, 5e9, 3.5e9), None,
    density=1600.0)


def iso(thickness: float) -> WallLaminate:
    return WallLaminate.isotropic(E, NU, thickness)


def box(width: float, height: float, flange: int = 1, web: int = 2) -> MidlineGeometry:
    points = {
        1: (-width / 2, -height / 2), 2: (width / 2, -height / 2),
        3: (width / 2, height / 2), 4: (-width / 2, height / 2),
    }
    walls = [
        MidlineWall(1, 1, 2, flange), MidlineWall(2, 2, 3, web),
        MidlineWall(3, 3, 4, flange), MidlineWall(4, 4, 1, web),
    ]
    return MidlineGeometry(points, walls)


def box_branches(width: float, height: float, tf: float, tw: float) -> list[WallBranch]:
    hw, hh = width / 2, height / 2
    return [
        WallBranch(np.array([[-hw, -hh], [hw, -hh]]), E, G, tf, 1.0),
        WallBranch(np.array([[hw, -hh], [hw, hh]]), E, G, tw, 1.0),
        WallBranch(np.array([[hw, hh], [-hw, hh]]), E, G, tf, 1.0),
        WallBranch(np.array([[-hw, hh], [-hw, -hh]]), E, G, tw, 1.0),
    ]


def polygon_tube(radius: float, n: int) -> MidlineGeometry:
    points = {
        i + 1: (radius * np.cos(2 * np.pi * i / n), radius * np.sin(2 * np.pi * i / n))
        for i in range(n)
    }
    walls = [MidlineWall(i + 1, i + 1, (i + 1) % n + 1, 1) for i in range(n)]
    return MidlineGeometry(points, walls)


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


def _beam() -> BeamModel:
    n_elem = 4
    length = 0.5
    coordinates = np.array([[i * length / n_elem, 0.0, 0.0] for i in range(n_elem + 1)])
    section = {
        "A": np.full(n_elem, 1.0e-4), "I_x": np.full(n_elem, 1.0e-12),
        "I_y": np.full(n_elem, 1.0e-9), "I_z": np.full(n_elem, 1.0e-9),
        "J_t": np.full(n_elem, 1.0e-12),
    }
    material = {
        "E": np.full(n_elem, E), "G": np.full(n_elem, G),
        "nu": np.full(n_elem, NU), "rho": np.full(n_elem, 2700.0),
    }

    def distributed(case: CaseRecord) -> np.ndarray:
        rows = np.zeros((2, 9))
        rows[:, 0] = (0.0, length)
        rows[:, 5] = 20.0 if case.id.startswith("1.1") else 10.0
        return rows

    profile = np.array([[0.0, 0.01], [0.0, -0.01]])
    return BeamModel(coordinates, section, material, profile, distributed)


def _aluminium() -> MaterialCard:
    return MaterialCard(
        "aluminium", ElasticProperties3D.isotropic(E, NU),
        StrengthProperties3D(1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6), density=2700.0)


def _cantilever_plate(length: float, width: float, thickness: float, force: float):
    mesh = FEAMesh.rectangular_plate(
        length, width, 8, 2, Laminate.from_angles(_aluminium(), [0.0], thickness), CLPTModel())
    boundary = BoundaryConditions().fix(mesh.node_ids, [DOF.UY, DOF.RX])
    boundary.clamp(mesh.nodes_on_line(0, 0.0))
    edge = mesh.nodes_on_line(0, length)
    load = LoadCase("1.1@V").add_line_load(edge, (0.0, 0.0, force / width))
    solved = StructuralGlobalSolver().solve(mesh, boundary, load)
    return mesh, ResultsExtractor(solved)


# --------------------------------------------------------------------------- 6x6


def test_onedfem_section_forces_map_onto_asm_order() -> None:
    assert ONEDFEM_FORCES == ("N", "Vy", "Vz", "T", "My", "Mz")
    assert ASM_FORCES == ("N", "M_y", "M_z", "V_y", "V_z", "T")
    mapped = forces_from_onedfem(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    assert list(mapped) == pytest.approx([1.0, 5.0, 6.0, 2.0, 3.0, 4.0])


def test_box_6x6_against_props_named_terms() -> None:
    width, height, tf, tw = 0.4, 0.2, 3e-3, 1e-3
    k = asm_stiffness(box(width, height), {1: iso(tf), 2: iso(tw)})
    props = thin_wall_properties(
        box_branches(width, height, tf, tw),
        [[(0, False), (1, False), (2, False), (3, False)]],
    )
    report = compare_asm_to_props(k, props)
    assert report["production_integrator"] == PRODUCTION_INTEGRATOR
    terms = report["named"]["terms"]
    # Membrane EA and EI agree; props omits wall plate-bending E t^3/12, which
    # is small for these thicknesses. GJ is Bredt in both, ASM also keeps the
    # open Saint-Venant t^3/3 term.
    assert terms["EA"]["relative"] < 1e-8
    assert terms["EI_flap"]["relative"] < 1e-3
    assert terms["EI_edge"]["relative"] < 1e-3
    assert terms["GJ"]["relative"] < 1e-2
    assert terms["GA_flap"]["absent"] is True
    assert terms["GA_edge"]["absent"] is True
    named = named_from_asm(k)
    assert named["EA"] == pytest.approx(props.ea, rel=1e-8)
    assert named["GA_flap"] > 0.0


def test_cus_tube_extension_twist_is_absent_from_props() -> None:
    laminate = WallLaminate([Ply(CFRP, 0.25e-3, 20.0), Ply(CFRP, 0.25e-3, 20.0)])
    k = asm_stiffness(polygon_tube(0.3, 48), {1: laminate})
    couplings = coupling_terms(k)
    names = {(row["i"], row["j"]) for row in couplings}
    assert ("N", "T") in names
    nt = next(row for row in couplings if row["i"] == "N" and row["j"] == "T")
    assert abs(nt["normalized"]) > 0.4
    # props.py stores EA, EI, GJ as scalars. It has no coupling slots.
    t = laminate.thickness
    abd = laminate.ABD()
    radius, n = 0.3, 48
    points = [
        np.array([
            [radius * np.cos(2 * np.pi * i / n), radius * np.sin(2 * np.pi * i / n)],
            [radius * np.cos(2 * np.pi * (i + 1) / n), radius * np.sin(2 * np.pi * (i + 1) / n)],
        ])
        for i in range(n)
    ]
    branches = [WallBranch(p, abd[0, 0] / t, abd[2, 2] / t, t, 1.0) for p in points]
    cells = [[(i, False) for i in range(n)]]
    props = thin_wall_properties(branches, cells)
    report = compare_asm_to_props(k, props, couplings=couplings)
    assert report["props_couplings"] == []
    assert report["asm_couplings"]


# --------------------------------------------------------------------------- recovery


def test_box_recovery_matches_beam_bending_stress() -> None:
    width, height, thickness = 0.4, 0.2, 3e-3
    analysis = analyse_thin_walled(box(width, height), {1: iso(thickness), 2: iso(thickness)})
    inertia = (
        2.0 * width * thickness * (height / 2.0) ** 2
        + 2.0 * thickness * height**3 / 12.0
        + 2.0 * width * thickness**3 / 12.0
    )
    moment = 1200.0
    forces = np.array([0.0, moment, 0.0, 0.0, 0.0, 0.0])
    regions = {1: "skin", 2: "web", 3: "cap", 4: "web"}
    recovered = recover_plies(
        analysis, forces, wall_samples(analysis, regions), station_m=1.2, points_per_ply=3)
    top = [
        row for row in recovered
        if row.locator.region == "cap" and row.locator.ply_index == 0
    ]
    assert top
    outer = max(top, key=lambda row: row.locator.through_thickness_m)
    expected = moment * (height / 2.0 + outer.locator.through_thickness_m) / inertia
    assert outer.stress_wall[0] == pytest.approx(expected, rel=0.05)
    assert {row.locator.region for row in recovered} == {"cap", "skin", "web"}


def test_onedfem_archive_forces_recover_plies(tmp_path) -> None:
    run = record_tracks(
        _run(), shell=None, beam=_beam(), hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True)
    path = run.dump(tmp_path / "beam-run.json")
    loaded = MatrixRun.load(path)
    assert loaded.result_levels is not None
    archive = ResultLevelsArchive.load(tmp_path / loaded.result_levels[f"1.1@V#{BEAM_SOLVER}"])
    station = float(archive.arrays["element_station_m"][1])
    forces = section_forces_at_station(archive, station)
    assert forces.shape == (6,)
    analysis = analyse_thin_walled(box(0.05, 0.02), {1: iso(0.002), 2: iso(0.002)})
    recovered = recover_plies(
        analysis, forces, wall_samples(analysis, {1: "skin", 2: "web", 3: "cap", 4: "web"}),
        station_m=station)
    assert recovered
    assert all(row.locator.station_m == pytest.approx(station) for row in recovered)
    assert all(row.stress_ply.shape == (3,) for row in recovered)


def test_strip_recovery_against_plate_ply_points() -> None:
    length, width, thickness, force = 0.4, 0.04, 0.002, 8.0
    _mesh, extractor = _cantilever_plate(length, width, thickness, force)
    archive = from_extractor(extractor, span_axis=0, solver="shell-fem", include_plies=True)
    gauss = extractor.gauss_points()
    station = float(np.median(gauss.xyz[:, 0]))
    forces = shell_forces_at_station(gauss, station, width, span_axis=0, station_tol=0.03)
    strip = MidlineGeometry({1: (0.0, 0.0), 2: (width, 0.0)}, [MidlineWall(1, 1, 2, 1)])
    analysis = analyse_thin_walled(strip, {1: iso(thickness)})
    recovered = recover_plies(
        analysis, forces, [(1, 0.5 * width, "skin")], station_m=station, points_per_ply=3)
    comparison = compare_ply_points(
        recovered, archive, station_tol=0.03, thickness_tol=2e-4)
    assert comparison["n_pairs"] >= 3
    assert comparison["n_unpaired"] == 0
    assert "skin" in comparison["by_region"]
    assert comparison["by_span"]
    skin = comparison["by_region"]["skin"]
    # Axial σ_xx: hoop-free beam vs CLPT plate (Poisson restraint in the shell).
    # Vector relative also carries σ_22, which the recovery releases.
    assert skin["max_relative_axial"] < 0.2
    assert skin["max_relative"] < 0.4
    assert comparison["catalogue_rotor"]["status"] == "absent"
    assert comparison["catalogue_rotor"]["cells"] is None


def test_catalogue_rotor_ply_point_cells_are_absent() -> None:
    assert PLY_POINT_ABSENT["status"] == "absent"
    assert PLY_POINT_ABSENT["cells"] is None
    assert MESH_SWEEP_ABSENT["status"] == "absent"
    assert PRODUCTION_INTEGRATOR.endswith("thin_wall_properties")


def test_published_sections_come_from_the_catalogue_folder(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    folder = tmp_path / "wind" / "demo" / "reference_results"
    folder.mkdir(parents=True)
    (tmp_path / "catalogue.yaml").write_text(
        "schema: 1\nblades:\n  demo: {folder: wind/demo}\n", encoding="utf-8")
    k6 = [[float(i == j) * (j + 1) for j in range(6)] for i in range(6)]
    (folder / "published_sections.json").write_text(
        json.dumps({"stations": [{"K6": k6, "EI_flap": 2.0e8}]}), encoding="utf-8")
    monkeypatch.setenv("PRIVATE_DATA_DIR", str(tmp_path))
    loaded = load_published("demo")
    assert loaded["status"] == "loaded"
    assert loaded["named"]["EI_flap"] == pytest.approx(2.0e8)
    assert load_published("other")["status"] == "absent"
    monkeypatch.setenv("PRIVATE_DATA_DIR", str(tmp_path / "missing"))
    assert "not present" in load_published("demo")["reason"]
    report = compare_asm_to_published(None, "demo")
    assert report["asm_vs_published"]["status"] == "absent"
