"""Blade-page solid_2d Fidelity rows come from a dump-held ASM comparison only."""

from __future__ import annotations

from pathlib import Path

from test_limit_state_reports import _dump

from tidalshell.model_options import ModelOptions
from tidalshell.results.limit_state_reports import write_limit_state_reports
from tidalshell.results.matrix_run import MatrixRun
from tidalshell.results.solid_section import (
    overlay_from_comparison,
    published_from_comparison,
)


def _station(*, published_ei: object = "absent") -> dict[str, object]:
    return {
        "role": "root",
        "z": 0.0,
        "has_caps": False,
        "terms": {
            "EI_flap": {
                "name": "EI_flap",
                "solid": 2.6e8,
                "thin_walled": 2.5e8,
                "difference_from_thin_walled": 1.0e7,
                "relative_to_thin_walled": 0.04,
                "published": published_ei,
                "difference_from_published": "absent",
                "relative_to_published": "absent",
            },
            "mass": {
                "name": "mass",
                "solid": 12.0,
                "thin_walled": 11.0,
                "difference_from_thin_walled": 1.0,
                "relative_to_thin_walled": 0.09,
                "published": "absent",
                "difference_from_published": "absent",
                "relative_to_published": "absent",
            },
        },
        "solid_stiffness": [[0.0] * 6 for _ in range(6)],
        "thin_walled_stiffness": [[0.0] * 6 for _ in range(6)],
        "relative_frobenius_to_thin_walled": 0.01,
        "published_stiffness": "absent",
        "relative_frobenius_to_published": "absent",
        "vabs": "absent",
        "becas": "absent",
    }


def test_overlay_maps_solid_ei_and_does_not_invent_published_6x6() -> None:
    overlay = overlay_from_comparison([_station(), {"role": "cap", "terms": {}}])
    solid = overlay["section_source"]["solid_2d"]
    assert solid["flapwise_ei_nm2"] == 2.6e8
    assert "blade_mass_kg" not in solid
    assert published_from_comparison([_station()]) == {}
    held = published_from_comparison([_station(published_ei=2.43e8)])
    assert held["flapwise_ei_nm2"] == 2.43e8
    assert overlay_from_comparison(None) == {}
    with_mass = overlay_from_comparison({"flapwise_ei_nm2": 1.0, "blade_mass_kg": 730.0})
    assert with_mass["section_source"]["solid_2d"]["blade_mass_kg"] == 730.0


def test_blade_page_fills_stored_solid_2d_and_leaves_the_rest_absent(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["mass_kg"] = 730.0
    run.blade_definition["flap_ei_nm2"] = 2.43e8
    run.blade_definition["solid_2d"] = [_station()]
    run.blade_definition["fidelity"] = {
        "rungs": {
            "section_source": {
                "elastodyn_scalars": {
                    "blade_mass_kg": 730.0, "flapwise_ei_nm2": 2.43e8,
                },
                **overlay_from_comparison([_station()])["section_source"],
            },
        },
        "published": {},
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-solid.json"), tmp_path / "docs", tmp_path / "media")
    blade = written["blade"].read_text(encoding="utf-8")
    assert "| elastodyn_scalars (default) | 2.43e+8 | 0 | absent |" in blade
    assert "| solid_2d | 2.6e+8 | 1.7e+7 | absent |" in blade
    assert "| coupled_6x6 | absent | absent | absent |" in blade
    assert "| elastodyn_scalars (default) | 730 | 0 | absent |" in blade
    assert "| solid_2d | absent | absent | absent |" in blade
    assert ModelOptions().section_source == "elastodyn_scalars"


def test_stability_fills_stored_rotation_rows_and_leaves_added_mass_absent(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["fidelity"] = {
        "rungs": {
            "rotation_terms": {
                "none": {"first_beam_frequency_hz": 2.72},
                "centrifugal": {"first_beam_frequency_hz": 3.1},
                "centrifugal_coriolis": {"first_beam_frequency_hz": 3.0},
            },
        },
        "published": {},
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-rotation.json"), tmp_path / "docs", tmp_path / "media")
    stability = written["stability"].read_text(encoding="utf-8")
    assert "| none (default) | 2.72 | 0 | absent |" in stability
    assert "| centrifugal | 3.1 | 0.38 | absent |" in stability
    assert "| centrifugal_coriolis | 3 | 0.28 | absent |" in stability
    assert "| added_mass | absent | absent | absent |" in stability
    assert ModelOptions().rotation_terms == "none"
