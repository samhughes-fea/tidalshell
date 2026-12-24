"""Timoshenko + ASM 6x6 is a labelled variant. The 2% gate stays 0.02."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from anisotropic_section_model.thin_walled import (
    MidlineGeometry,
    MidlineWall,
    WallLaminate,
)

from tidalshell.model_options import (
    BEAM_ELEMENT,
    TIMOSHENKO_ELEMENT,
    ModelOptions,
)
from tidalshell.results.beam_6x6 import (
    analysis_from_thin_walled,
    beam_from_analyses,
    blade_mass_kg,
    element_name,
    fidelity_rungs,
    pretwist_rates,
    station_table,
    takes_pretwist,
    with_geometry,
)
from tidalshell.results.limit_states import FREQUENCY_GATE, _beam_modes, _elements
from tidalshell.results.matrix_run import STATUS_RUN, CaseRecord

E, NU = 70e9, 0.3


def iso(thickness: float) -> WallLaminate:
    return WallLaminate.isotropic(E, NU, thickness, rho=1600.0)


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


def _case() -> CaseRecord:
    load = {
        "inflow_m_s": 8.0, "density_kg_m3": 1.225, "rotor_speed_rad_s": 1.2,
        "pitch_deg": 0.0, "n_blades": 1, "z_m": [0.0, 0.5],
        "force_x_n_per_m": [0.0, 0.0], "force_y_n_per_m": [10.0, 10.0],
        "lift_n_per_m": [10.0, 10.0], "drag_n_per_m": [0.0, 0.0],
        "pitch_moment_nm_per_m": [0.0, 0.0],
    }
    return CaseRecord(
        "1.1@V", "1.1", "power production", "", 8.0, "V",
        1.2, "rotor_speed_rated", 0.0, 0.0, STATUS_RUN, "", load)


def test_timoshenko_6x6_is_a_labelled_variant_not_the_default() -> None:
    options = ModelOptions(beam_theory="timoshenko", section_source="coupled_6x6")
    options.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        options.require_production()
    assert ModelOptions().beam_theory == "euler_bernoulli"
    assert ModelOptions().section_source == "elastodyn_scalars"
    assert element_name(options) == TIMOSHENKO_ELEMENT
    assert element_name(ModelOptions()) == BEAM_ELEMENT
    assert FREQUENCY_GATE == 0.02


def test_box_timoshenko_6x6_replaces_e_and_j_t_stand_in() -> None:
    n_elem = 4
    length = 0.5
    coordinates = np.array([[i * length / n_elem, 0.0, 0.0] for i in range(n_elem + 1)])
    analysis, _thin = analysis_from_thin_walled(box(0.05, 0.02), {1: iso(2e-3), 2: iso(1e-3)})
    rates = np.full(n_elem, 0.3)
    analyses = tuple(with_geometry(analysis) for _ in rates)

    def distributed(case: CaseRecord) -> np.ndarray:
        rows = np.zeros((2, 9))
        rows[:, 0] = (0.0, length)
        rows[:, 5] = 20.0 if case.id.startswith("1.1") else 10.0
        return rows

    profile = np.array([[0.0, 0.01], [0.0, -0.01]])
    beam = beam_from_analyses(
        coordinates, analyses, distributed, profile, pretwist_rate=rates)
    assert beam.element_type == TIMOSHENKO_ELEMENT
    assert beam.section_analyses is not None
    assert len(beam.section_analyses) == n_elem
    named = station_table(analyses, (0.5 * (coordinates[:-1, 0] + coordinates[1:, 0])).tolist())
    assert named[0]["named"]["EI_flap"] > 0.0
    assert named[0]["named"]["GJ"] > 0.0
    assert named[0]["mass_per_length"] > 0.0
    assert blade_mass_kg(analyses, coordinates) == pytest.approx(
        named[0]["mass_per_length"] * length, rel=1e-6)
    built = _elements(beam, distributed(_case()))
    try:
        assert "section_analysis_per_element" in built["element_dictionary"]
        assert np.asarray(built["stiffness"][0], dtype=float).shape == (12, 12)
    finally:
        shutil.rmtree(built["temp"], ignore_errors=True)
    beam.material["E"][:] = 1.0
    modes = _beam_modes(beam)
    frequencies = modes["frequencies_hz"]
    assert frequencies and frequencies[0] > 1.0
    overlay = fidelity_rungs(
        beam_theory="timoshenko", section_source="coupled_6x6",
        first_beam_frequency_hz=float(frequencies[0]),
        blade_mass_kg=blade_mass_kg(analyses, coordinates),
        flapwise_ei_nm2=named[0]["named"]["EI_flap"])
    held = overlay["rungs"]["beam_theory"]["timoshenko"]["first_beam_frequency_hz"]
    assert held == frequencies[0]
    assert "euler_bernoulli" not in overlay["rungs"]["beam_theory"]
    assert overlay["published"] == {}


def test_station_table_reads_the_contract_3_section_in_frame_b() -> None:
    from anisotropic_section_model import SECTION_API_VERSION

    from tidalshell.results.section_recovery import named_from_asm, named_from_section

    assert SECTION_API_VERSION[0] == 3
    # wider than deep: flapwise (about the chord) is the smaller bending stiffness
    analysis, thin = analysis_from_thin_walled(box(0.05, 0.02), {1: iso(2e-3), 2: iso(1e-3)})
    assert analysis.frame == "B"
    named = named_from_section(analysis)
    assert named == pytest.approx(named_from_asm(thin.stiffness), rel=1e-12)
    assert named["EI_flap"] < named["EI_edge"]
    row = station_table([analysis], [0.25])[0]
    assert set(row) >= {"X_m", "Y_m"} and "y_m" not in row
    assert row["X_m"] == analysis.mass["X_m"] and row["Y_m"] == analysis.mass["Y_m"]
    with pytest.raises(ValueError, match="frame B"):
        named_from_section(type("Old", (), {"frame": "engine", "stiffness": thin.stiffness})())


def _twisted_blade(twist_sense: str):
    from implicit_geometry_kernel import Airfoil, BladeGeometry, Station

    foil = Airfoil.naca4("0018")
    stations = [Station(0.0, 1.0, foil, twist=12.0, pitch_axis=0.3),
                Station(2.0, 0.8, foil, twist=4.0, pitch_axis=0.3),
                Station(4.0, 0.5, foil, twist=0.0, pitch_axis=0.3)]
    return BladeGeometry(stations, "2D-F-LC-0R", 0.003, spar_cap_thickness=0.008,
                         shear_web_thickness=0.004, web_positions=(0.2, 0.55),
                         pitch_axis=0.3, twist_sense=twist_sense, trailing_edge="pinch")


@pytest.mark.parametrize("twist_sense", ["nose_down", "nose_up"])
def test_pretwist_rate_is_the_turn_of_the_kernel_chord_about_beam_x(twist_sense: str) -> None:
    from implicit_geometry_kernel.mesh import chord_directions

    from tidalshell.geometry.blade import placed_twist_rad

    blade = _twisted_blade(twist_sense)
    z = np.linspace(0.0, 4.0, 9)
    coordinates = np.column_stack([z, np.zeros_like(z), np.zeros_like(z)])
    rates = pretwist_rates(coordinates, placed_twist_rad(blade, z))
    # The kernel's placed chord, Cartesian (x to TE, y to suction). 1d-fem's beam axes are
    # (x, y, z) = (z, x, y), so the chord's angle about beam x is atan2(y, x).
    chord = chord_directions(blade, z)
    angle = np.unwrap(np.arctan2(chord[:, 1], chord[:, 0]))
    np.testing.assert_allclose(rates, np.diff(angle) / np.diff(z), rtol=1e-9, atol=1e-12)
    # windIO / AeroDyn twist theta (nose_down) falls from 12 to 4 deg over the first 2 m:
    # the section turns at +dtheta/dz about beam x, not -dtheta/dz.
    sign = 1.0 if twist_sense == "nose_down" else -1.0
    assert rates[0] == pytest.approx(sign * np.radians(-8.0) / 2.0, rel=1e-9)


def test_1d_fem_pretwists_the_assigned_section_once() -> None:
    from onedfem.sections import element_pretwist, to_element_section

    analysis, _thin = analysis_from_thin_walled(box(0.05, 0.02), {1: iso(2e-3), 2: iso(1e-3)})
    n_elem, length, rate = 2, 0.5, 0.3
    coordinates = np.array([[i * length / n_elem, 0.0, 0.0] for i in range(n_elem + 1)])
    analyses = tuple(with_geometry(analysis) for _ in range(n_elem))
    assert takes_pretwist(analyses[0], rate)

    def distributed(case: CaseRecord) -> np.ndarray:
        return np.zeros((0, 9))

    beam = beam_from_analyses(
        coordinates, analyses, distributed, np.array([[0.0, 0.01], [0.0, -0.01]]),
        pretwist_rate=np.full(n_elem, rate))
    built = _elements(beam, distributed(_case()))
    try:
        seen = np.asarray(built["elements"][0].section_analysis.stiffness, dtype=float)
    finally:
        shutil.rmtree(built["temp"], ignore_errors=True)
    once = element_pretwist(to_element_section(analysis), rate)
    twice = element_pretwist(to_element_section(analysis), 2.0 * rate)   # a second turn is refused
    np.testing.assert_allclose(seen, once.stiffness, rtol=1e-12, atol=0.0)
    assert not np.allclose(seen, twice.stiffness, rtol=1e-6, atol=0.0)
