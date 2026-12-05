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
    rates = pretwist_rates(coordinates, [12.0, 9.0, 6.0, 3.0, 0.0])
    analyses = tuple(
        with_geometry(analysis, pretwist_rate=float(rate)) for rate in rates)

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


def test_pretwist_matches_1d_fem_element_pretwist() -> None:
    from onedfem.sections import element_pretwist, to_element_section

    analysis, _thin = analysis_from_thin_walled(box(0.05, 0.02), {1: iso(2e-3), 2: iso(1e-3)})
    rate = 0.3
    ours = to_element_section(with_geometry(analysis, pretwist_rate=rate))
    theirs = element_pretwist(to_element_section(analysis), rate)
    np.testing.assert_allclose(ours.stiffness, theirs.stiffness, rtol=1e-12, atol=0.0)
