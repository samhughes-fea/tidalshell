"""Centrifugal / Coriolis are labelled 1d-fem variants. Default rotation terms stay none."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.model_options import ModelOptions
from tidalshell.results.added_mass import StripHeavePlates, plates_from_kernel
from tidalshell.results.limit_states import (
    FREQUENCY_GATE,
    BeamModel,
    HubAssembly,
    _beam_modes,
    record_tracks,
)
from tidalshell.results.matrix_run import STATUS_RUN, CaseRecord, MatrixRun
from tidalshell.results.rotation_terms import (
    eigen_settings,
    gyroscopic_in_blade,
    overlay_from_tracks,
    solves_variant,
    strip_heave_ready,
    uses_added_mass,
    uses_rotating_frame,
)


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
        rows = np.zeros((2, 9))
        rows[:, 0] = (0.0, length)
        rows[:, 5] = 10.0
        return rows

    profile = np.array([[0.0, 0.01], [0.0, -0.01]])
    return BeamModel(coordinates, section, material, profile, distributed)


def _case(speed: float) -> CaseRecord:
    load = {
        "inflow_m_s": 8.0, "density_kg_m3": 1.225, "rotor_speed_rad_s": speed,
        "pitch_deg": 0.0, "n_blades": 1, "z_m": [0.0, 0.5],
        "force_x_n_per_m": [0.0, 0.0], "force_y_n_per_m": [10.0, 10.0],
        "lift_n_per_m": [10.0, 10.0], "drag_n_per_m": [0.0, 0.0],
        "pitch_moment_nm_per_m": [0.0, 0.0],
    }
    return CaseRecord(
        "1.1@V", "1.1", "power production", "", 8.0, "V",
        speed, "rotor_speed_rated", 0.0, 0.0, STATUS_RUN, "", load)


def _run(speed: float = 40.0) -> MatrixRun:
    shape = {"z_m": [0.0, 0.5], "chord_m": [0.05, 0.05], "twist_deg": [0.0, 0.0],
             "aerofoil": ["plate", "plate"]}
    return MatrixRun(
        "strip", "wind", "toy", "toy.yaml", "rotor.yaml", 0.0, 0.0, 1.225, 1, 0.0,
        shape, {"label": "placeholder"}, (), (), (_case(speed),))


def test_default_rotation_terms_stay_none() -> None:
    options = ModelOptions()
    assert options.rotation_terms == "none"
    assert uses_rotating_frame(options) is False
    assert gyroscopic_in_blade(options) is False
    assert "rotation" not in eigen_settings(options, 40.0, (0.0, 0.0, 0.0))
    centrifugal = ModelOptions(rotation_terms="centrifugal")
    centrifugal.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        centrifugal.require_production()
    coriolis = ModelOptions(rotation_terms="centrifugal_coriolis")
    assert gyroscopic_in_blade(coriolis) is True
    settings = eigen_settings(coriolis, 40.0, (0.0, 0.0, 0.0))
    assert settings["rotation"]["gyroscopic"] is True
    assert settings["rotation"]["omega"] == 40.0
    still = eigen_settings(centrifugal, 0.0, (0.0, 0.0, 0.0))
    assert "rotation" not in still
    in_water = ModelOptions(rotation_terms="added_mass")
    in_water.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        in_water.require_production()
    assert FREQUENCY_GATE == 0.02
    assert strip_heave_ready()


def test_centrifugal_beam_modes_differ_from_still_air() -> None:
    beam = _beam()
    still = _beam_modes(beam)
    spinning = _beam_modes(beam, ModelOptions(rotation_terms="centrifugal"), omega=40.0)
    assert still["frequencies_hz"][0] > 0.0
    assert spinning["frequencies_hz"][0] > still["frequencies_hz"][0]
    assert spinning["rotation_terms"] == "centrifugal"
    assert spinning["gyroscopic"] is False
    assert spinning["rotor_speed_rad_s"] == 40.0
    with_coriolis = _beam_modes(
        beam, ModelOptions(rotation_terms="centrifugal_coriolis"), omega=40.0)
    assert with_coriolis["gyroscopic"] is True
    assert with_coriolis["frequencies_hz"][0] > 0.0


def test_record_tracks_stores_rotating_beside_still_air() -> None:
    options = ModelOptions(rotation_terms="centrifugal")
    run = record_tracks(
        _run(40.0), shell=None, beam=_beam(), hub=None, blade_length_m=0.5,
        published_hz=(("first", 1.0e6),), options=options)
    solved = run.case("1.1@V")
    still = solved.tracks["blade_vibration"]["beam"]["frequencies_hz"]
    rotating = solved.tracks["blade_vibration"]["beam_rotating"]["frequencies_hz"]
    assert rotating[0] != still[0]
    assert run.misses[0]["gate"] == FREQUENCY_GATE
    nearest = run.misses[0]["comparisons"][0]["nearest_hz"]
    assert any(abs(nearest - float(freq)) < 1e-8 for freq in still)
    overlay = overlay_from_tracks(run, "centrifugal")
    assert overlay["rotation_terms"]["none"]["first_beam_frequency_hz"] == pytest.approx(still[0])
    held = overlay["rotation_terms"]["centrifugal"]["first_beam_frequency_hz"]
    assert held == pytest.approx(rotating[0])
    assert "added_mass" not in overlay["rotation_terms"]
    default = record_tracks(_run(40.0), shell=None, beam=_beam(), hub=None, blade_length_m=0.5)
    vibration = default.case("1.1@V").tracks["blade_vibration"]
    assert "beam_rotating" not in vibration
    assert overlay_from_tracks(default, "none")["rotation_terms"]["none"]
    assert "centrifugal" not in overlay_from_tracks(default, "none")["rotation_terms"]


def test_rotating_modes_go_to_rotor_assembly() -> None:
    pytest.importorskip("rotor_dynamics")
    options = ModelOptions(rotation_terms="centrifugal")
    run = record_tracks(
        _run(40.0), shell=None, beam=_beam(),
        hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"), blade_length_m=0.5,
        options=options)
    solved = run.case("1.1@V")
    rotating = solved.tracks["blade_vibration"]["beam_rotating"]["frequencies_hz"]
    rotor = solved.tracks["rotor_vibration"]["beam"]
    assert rotor["blade_frequencies_hz"] == pytest.approx(rotating)
    assert rotor["frequencies_hz"] == pytest.approx(sorted(rotating))


def _plates(n_elem: int = 4, offset: float = 0.0) -> StripHeavePlates:
    z = (np.arange(n_elem) + 0.5) * 0.5 / n_elem
    return StripHeavePlates(
        rho_fluid=1025.0, z=z, chord=np.full(n_elem, 0.05),
        midchord=np.column_stack([np.zeros(n_elem), np.full(n_elem, offset)]),
        chord_direction=np.tile([0.0, 1.0], (n_elem, 1)), density_source="test")


def test_added_mass_rung_hands_the_plates_to_1d_fem_and_lowers_the_modes() -> None:
    in_water = ModelOptions(rotation_terms="added_mass")
    assert uses_added_mass(in_water) and uses_rotating_frame(in_water)
    assert gyroscopic_in_blade(in_water) is True
    assert solves_variant(in_water, 0.0) is True
    assert solves_variant(ModelOptions(rotation_terms="centrifugal"), 0.0) is False
    with pytest.raises(ValueError, match="strip_heave plates"):
        eigen_settings(in_water, 0.0, (0.0, 0.0, 0.0))
    plates = _plates()
    still_water = eigen_settings(in_water, 0.0, (0.0, 0.0, 0.0), plates.settings())
    assert "rotation" not in still_water
    assert still_water["added_mass"]["model"] == "strip_heave"
    assert np.asarray(still_water["added_mass"]["midchord"]).shape == (4, 2)
    spinning = eigen_settings(in_water, 40.0, (0.0, 0.0, 0.0), plates.settings())
    assert spinning["rotation"]["gyroscopic"] is True
    beam = _beam()
    still = _beam_modes(beam)
    assert "strip_heave plates" in str(_beam_modes(beam, in_water, omega=0.0))
    beam.added_mass = plates
    wet = _beam_modes(beam, in_water, omega=0.0)
    assert wet["rotation_terms"] == "added_mass"
    assert wet["added_mass"]["model"] == "strip_heave"
    assert wet["added_mass"]["added_mass_per_length_kg_m"][0] == pytest.approx(
        1025.0 * np.pi * 0.05**2 / 4)
    # M_a is positive semi-definite: no frequency rises (Courant-Fischer), the heave mode falls.
    # Each run is solved to about 1e-8 relative only: 1d-fem's eigen BCs are a 1e36 penalty
    # on K, and dense eigh on that pencil splits this beam's doubled still-air pair
    # (I_y = I_z) by 1.0e-8 relative on CI (35.66936063 and 35.66936099 Hz). So "no rise"
    # holds to that precision; 1e-6 relative keeps two decades above it.
    wet_hz = np.asarray(wet["frequencies_hz"])
    still_hz = np.asarray(still["frequencies_hz"])
    assert np.all(wet_hz <= still_hz * (1.0 + 1.0e-6))
    assert wet["frequencies_hz"][0] < still["frequencies_hz"][0]


def test_added_mass_rung_is_solved_parked_and_overlaid() -> None:
    beam = _beam()
    beam.added_mass = _plates()
    options = ModelOptions(rotation_terms="added_mass")
    run = record_tracks(
        _run(0.0), shell=None, beam=beam, hub=None, blade_length_m=0.5,
        published_hz=(("first", 1.0e6),), options=options)
    vibration = run.case("1.1@V").tracks["blade_vibration"]
    wet = vibration["beam_rotating"]["frequencies_hz"]
    assert wet[0] < vibration["beam"]["frequencies_hz"][0]
    overlay = overlay_from_tracks(run, "added_mass")
    held = overlay["rotation_terms"]["added_mass"]["first_beam_frequency_hz"]
    assert held == pytest.approx(wet[0])


def test_plates_from_the_kernel_sit_at_the_mid_chord_in_b() -> None:
    from implicit_geometry_kernel import Airfoil, BladeGeometry, Station

    foil = Airfoil.naca4("0018")
    stations = [Station(0.0, 1.0, foil, twist=10.0, pitch_axis=0.3),
                Station(4.0, 0.5, foil, twist=0.0, pitch_axis=0.3)]
    kernel = BladeGeometry(stations, "2D-F-LC-0R", 0.003, spar_cap_thickness=0.008,
                           shear_web_thickness=0.004, web_positions=(0.2, 0.55),
                           pitch_axis=0.3)
    plates = plates_from_kernel(kernel, [0.0, 2.0, 4.0], 1025.0, "test")
    assert plates.chord == pytest.approx([1.0, 0.75, 0.5])
    # The mid-chord is 0.2 c behind the pitch axis along the chord.
    distance = np.linalg.norm(plates.midchord, axis=1)
    assert distance == pytest.approx(0.2 * plates.chord)
    assert np.einsum("ij,ij->i", plates.midchord, plates.chord_direction) == pytest.approx(
        0.2 * plates.chord)
    # Untwisted at the tip: the chord runs along Y_B (edgewise towards the trailing edge).
    assert plates.chord_direction[-1] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert abs(plates.chord_direction[0, 0]) == pytest.approx(np.sin(np.radians(10.0)))


def test_beam_sections_meet_the_kernel_blade_in_metres() -> None:
    """RM1's deck lays Bir's 8.85 m stations at their metres on a 9.0 m blade and
    pads the last 0.15 m; the windIO loft is Bir's 8.85 m blade."""
    from types import SimpleNamespace

    from tidalshell.results.reference_rotors import _kernel_z

    kernel = SimpleNamespace(stations=[SimpleNamespace(z=0.0), SimpleNamespace(z=8.85)])
    nodes = np.array([0.0, 4.5, 8.85, 9.0])
    z = _kernel_z(kernel, np.array([0.0, 4.5, 8.7, 8.925]), nodes)
    # Metres, not span fraction: 4.5 m stays 4.5 m; the padded element takes the tip.
    assert z == pytest.approx([0.0, 4.5, 8.7, 8.85])


def test_beam_past_the_kernel_tip_by_more_than_one_element_is_an_error() -> None:
    from types import SimpleNamespace

    from tidalshell.results.reference_rotors import _kernel_z

    kernel = SimpleNamespace(stations=[SimpleNamespace(z=0.0), SimpleNamespace(z=8.85)])
    with pytest.raises(ValueError, match="differ in length"):
        _kernel_z(kernel, np.array([4.0, 8.95]), np.array([0.0, 8.9, 9.0]))
