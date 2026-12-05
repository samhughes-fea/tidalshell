"""Reports read a small matrix dump and do not invent an S-N life."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from tidalshell.model_options import ModelOptions
from tidalshell.results.limit_state_reports import write_limit_state_reports
from tidalshell.results.matrix_run import (
    STATUS_AWAITING_SITE,
    STATUS_RUN,
    STATUS_UNRESOLVED,
    TRACKS,
    CaseRecord,
    MatrixRun,
)
from tidalshell.results.result_levels import BEAM_SOLVER, GROUPS, SCHEMA, ResultLevelsArchive

_PAGES = ("blade", "deflection", "strength", "stability", "fatigue", "executive")
_SOLVE_HEADINGS = (
    "## Solve quality and detail",
    "### Consistency ladder",
    "### Through-stack critical ply",
    "### Shell against beam at the ply point",
    "### Energy by region and mode",
)
_COMMERCIAL_HEADINGS = (
    "## Commercial comparison",
    "### Mode shape MAC",
    "### Span deflection profile",
    "### MYSTRAN ply-mid stress",
    "### Published distributed data",
)

_STATIONS = [0.0, 2.0, 6.5]
_REASON_SITE = "U_10 is a site parameter"
_REASON_BEM = "blade-element momentum did not converge at z = 2.35"
_LIFE = "no S-N exponent or ultimate stress was supplied; life in years is not computed"


def test_reports_keep_the_series_and_leave_life_unset(tmp_path: Path) -> None:
    dump = _dump(tmp_path / "matrix-run.json")
    docs = tmp_path / "docs"
    media = tmp_path / "media"
    written = write_limit_state_reports(dump, docs, media)
    assert set(written) == {
        "blade", "deflection", "strength", "stability", "fatigue", "executive",
    }
    for name in ("deflection", "strength", "stability", "fatigue"):
        path = written[name]
        text = path.read_text(encoding="utf-8")
        assert "6.5" in text
        assert _REASON_SITE in text
        assert _REASON_BEM in text
        assert "awaiting_site" in text
        assert "unresolved" in text
        assert "life_years is unset" in text
        assert "cycles_n is unset" in text
        assert _LIFE in text
        assert not re.search(r"life_years is [0-9]", text)
        assert not re.search(r"cycles_n is [0-9]", text)
        assert "1.2@U_out" in text and "2.1@U_out" in text
        if name == "deflection":
            assert "0.2" in text
        if name == "strength":
            assert "12.5" in text
            assert "element 17" in text
            assert "Hashin matches the fibre index" in text
        if name == "stability":
            assert "0.4" in text
            assert "GBT section modes were not solved" in text
            assert "nothing to compare" in text
        if name == "fatigue":
            assert "3.5" in text
        assert "Gravity, hydrostatic pressure and centrifugal load stay placeholders" in text
        assert "smaller published bending stiffness" in text
        assert "## Model" in text
        assert "## Fidelity" in text
        assert "absent" in text
    blade = written["blade"].read_text(encoding="utf-8")
    assert "0.8" in blade and "12.9" in blade and "9.0" in blade and "20" in blade
    assert "gelcoat" in blade and "skin" in blade
    assert "MPa" not in blade and "force" not in blade
    assert "Deflection limit" not in blade
    strength = written["strength"].read_text(encoding="utf-8")
    assert "ElastoDyn beam against the laminate shell" in strength
    executive = written["executive"].read_text(encoding="utf-8")
    assert "1.2@U_out" in executive
    assert "element 17" in executive
    assert "life_years is unset" in executive
    assert "GBT section modes were not solved" in executive
    for name in _PAGES:
        text = written[name].read_text(encoding="utf-8")
        for heading in _SOLVE_HEADINGS:
            assert heading in text
        quality = text.split("## Solve quality and detail", 1)[1]
        assert "absent" in quality
        assert "locator absent" in quality
        assert "The structural solve was not repeated" in quality
        assert "Model and Fidelity rungs are not added" in quality
    for name in ("deflection", "strength", "stability"):
        text = written[name].read_text(encoding="utf-8")
        for heading in _COMMERCIAL_HEADINGS:
            assert heading in text
        commercial = text.split("## Commercial comparison", 1)[1]
        assert "absent" in commercial
        assert "span, not tip only" in commercial
        assert "no stored CalculiX .frd" in commercial
    executive = written["executive"].read_text(encoding="utf-8")
    assert "Mode shape MAC" in executive
    assert "span, not tip only" in executive
    others = "\n".join(
        written[name].read_text(encoding="utf-8")
        for name in ("blade", "deflection", "strength", "stability", "fatigue"))
    for number in re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", executive):
        assert number in others
    assert "## Model" in blade and "## Fidelity" in blade
    assert "## Model" in executive and "## Fidelity" in executive
    assert "Deflection limit" not in blade


def test_pages_render_recorded_model_and_absent_rungs(tmp_path: Path) -> None:
    dump = _dump(tmp_path / "matrix-run.json")
    written = write_limit_state_reports(dump, tmp_path / "docs", tmp_path / "media")
    absent_row = "| {rung} | absent | absent | absent |"
    for name in ("blade", "deflection", "strength", "stability", "fatigue"):
        text = written[name].read_text(encoding="utf-8")
        assert "## Model" in text
        assert "## Fidelity" in text
        assert "euler_bernoulli" in text
        assert "fsdt" in text
        assert "elastodyn_scalars" in text
        if "## Solve quality" in text:
            assert "Solve quality" in text
    blade = written["blade"].read_text(encoding="utf-8")
    assert absent_row.format(rung="thin_wall") in blade
    assert absent_row.format(rung="coupled_6x6") in blade
    assert "Deflection limit" not in blade
    assert "MPa" not in blade and "force" not in blade
    deflection = written["deflection"].read_text(encoding="utf-8")
    assert absent_row.format(rung="timoshenko") in deflection
    assert absent_row.format(rung="clpt") in deflection
    assert "| fsdt (default) | 0.201 | 0 | absent |" in deflection
    strength = written["strength"].read_text(encoding="utf-8")
    assert absent_row.format(rung="layerwise") in strength
    assert "| fsdt (default) | 1.25 | 0 | absent |" in strength
    stability = written["stability"].read_text(encoding="utf-8")
    assert absent_row.format(rung="centrifugal") in stability
    assert "| euler_bernoulli (default) | 2.72 | 0 | absent |" in stability
    fatigue = written["fatigue"].read_text(encoding="utf-8")
    assert absent_row.format(rung="warping") in fatigue
    assert "| fsdt (default) | 3.5 | 0 | absent |" in fatigue
    executive = written["executive"].read_text(encoding="utf-8")
    assert "## Model" in executive
    assert "## Fidelity" in executive
    assert "| beam_theory | timoshenko | absent |" in executive
    assert "| shell_kinematics | clpt | absent |" in executive
    assert "| loss_model | prandtl | absent |" in executive
    source = (
        Path(__file__).resolve().parents[1] / "src" / "results" / "limit_state_reports.py"
    ).read_text(encoding="utf-8")
    assert "record_tracks(" not in source
    assert "record_reference(" not in source


def test_performance_page_has_model_and_fidelity(tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    run.stage_reports = ({
        "package": "shell_fem",
        "stage": "shell_static",
        "depth": 0,
        "seconds": 1.0,
        "cpu_seconds": 0.9,
        "measures": {"free_dof": 10},
        "error": None,
        "started": 0.0,
    },)
    run.run_header = {
        "python": "3.12.3",
        "cpu_count": None,
        "revisions": {"1d-fem": "d3f6c4f", "shell-fem": "abc111"},
        "model": ModelOptions().record(),
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-tree.json"), tmp_path / "docs", tmp_path / "media")
    text = written["performance"].read_text(encoding="utf-8")
    assert "## Model" in text
    assert "## Fidelity" in text
    assert "| prandtl | absent | absent | absent |" in text
    assert "| prandtl_buhl | absent | absent | absent |" in text
    assert "d3f6c4f" in text
    assert "Rung used" in text
    lowered = text.lower()
    assert "hz" not in lowered
    assert "partial" not in lowered
    assert "s-n" not in lowered
    for name in ("blade", "deflection", "executive"):
        page = written[name].read_text(encoding="utf-8")
        assert "## Model" in page
        assert "d3f6c4f" in page
        assert "abc111" in page


def test_fidelity_uses_stored_published_frequency_when_held(tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    run.misses = ({"track": "blade_vibration", "published_hz": 2.70},)
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-published.json"), tmp_path / "docs", tmp_path / "media")
    stability = written["stability"].read_text(encoding="utf-8")
    assert "| euler_bernoulli (default) | 2.72 | 0 | 0.02 |" in stability
    assert "| fsdt (default) | 9.08 | 0 | absent |" in stability


def test_fidelity_fills_stored_6x6_rows_and_leaves_unpublished_absent(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["mass_kg"] = 730.0
    run.blade_definition["flap_ei_nm2"] = 2.43e8
    run.blade_definition["fidelity"] = {
        "rungs": {
            "beam_theory": {
                "euler_bernoulli": {
                    "peak_beam_deflection_m": 0.10198039, "first_beam_frequency_hz": 2.72,
                },
                "timoshenko": {
                    "peak_beam_deflection_m": 0.11, "first_beam_frequency_hz": 2.5,
                },
            },
            "section_source": {
                "elastodyn_scalars": {
                    "blade_mass_kg": 730.0, "flapwise_ei_nm2": 2.43e8,
                },
                "coupled_6x6": {
                    "blade_mass_kg": 800.0, "flapwise_ei_nm2": 2.5e8,
                },
            },
        },
        "published": {
            "flapwise_ei_nm2": 2.43e8,
            "first_beam_frequency_hz": 0.87,
        },
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-6x6.json"), tmp_path / "docs", tmp_path / "media")
    blade = written["blade"].read_text(encoding="utf-8")
    assert "| elastodyn_scalars (default) | 730 | 0 | absent |" in blade
    assert "| coupled_6x6 | 800 | 70.0 | absent |" in blade
    assert "| elastodyn_scalars (default) | 2.43e+8 | 0 | 0 |" in blade
    assert "| coupled_6x6 | 2.5e+8 | 7e+6 | 7e+6 |" in blade
    assert "| thin_wall | absent | absent | absent |" in blade
    deflection = written["deflection"].read_text(encoding="utf-8")
    assert "| euler_bernoulli (default) | 0.102 | 0 | absent |" in deflection
    assert "| timoshenko | 0.11 | 0.00802 | absent |" in deflection
    stability = written["stability"].read_text(encoding="utf-8")
    assert "| euler_bernoulli (default) | 2.72 | 0 | 1.85 |" in stability
    assert "| timoshenko | 2.5 | -0.22 | 1.63 |" in stability
    assert "| warping | absent | absent | absent |" in stability


def test_fidelity_fills_stored_zigzag_hashin_and_leaves_unpublished_absent(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["fidelity"] = {
        "rungs": {
            "shell_kinematics": {
                "fsdt": {"peak_hashin": 1.25},
                "condensed_refined_zigzag": {"peak_hashin": 1.1},
            },
        },
        "published": {},
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-zigzag.json"), tmp_path / "docs", tmp_path / "media")
    strength = written["strength"].read_text(encoding="utf-8")
    assert "| fsdt (default) | 1.25 | 0 | absent |" in strength
    assert "| condensed_refined_zigzag | 1.1 | -0.15 | absent |" in strength
    assert "| layerwise | absent | absent | absent |" in strength
    assert "| clpt | absent | absent | absent |" in strength


def test_dump_keeps_lists_longer_than_64(tmp_path: Path) -> None:
    n = 70
    stations = [i * 0.1 for i in range(n)]
    flap = [0.01 * i for i in range(n)]
    shell = {
        "stations_m": stations,
        "translation_m": [[0.0, value, 0.0] for value in flap],
        "rotation_rad": [[0.0, 0.0, 0.0] for _ in stations],
        "twist_rad": [0.001 * i for i in range(n)],
        "blade_length_m": 9.0, "limit_m": 0.9,
        "peak_translation_m": flap[-1],
        "miss": False, "mesh_retuned": False, "partial_safety_factors": None,
        "axis": 2,
    }
    beam = {
        "stations_m": stations,
        "translation_m": [[0.0, 0.0, value * 0.5] for value in flap],
        "rotation_rad": [[0.001 * i, 0.0, 0.0] for i in range(n)],
        "twist_rad": None,
        "blade_length_m": 9.0, "limit_m": 0.9,
        "peak_translation_m": flap[-1] * 0.5,
        "miss": False, "mesh_retuned": False, "partial_safety_factors": None,
    }
    envelope = {
        "stations_m": stations,
        "shell_min": [-1.0e6] * n,
        "shell_max": [1.0e6 * (i + 1) for i in range(n)],
        "beam_min": [-2.0e6] * n,
        "beam_max": [2.0e6 * (i + 1) for i in range(n)],
        "peak_abs_difference": 2.0e6 * n,
        "partial_safety_factors": None,
    }
    modes = [i / (n - 1) for i in range(n)]
    history = [{"case_id": f"c{i}", "peak_stress_pa": 1.0e6 * (i + 1)} for i in range(n)]
    shape = {"z_m": [1.0, 7.5], "chord_m": [1.0, 0.4], "twist_deg": [0.0, 0.0],
             "aerofoil": ["root", "tip"]}
    case = _case("1.2@U_out", STATUS_RUN, 3.0, "")
    run = MatrixRun(
        "rotor", "tidal", "dnv", "template.yaml", "rotor.yaml", 0.0, 0.0, 1025.0, 2, 1.0,
        shape, {}, (), (), (case,))
    run.write_track(case.id, "shell_deflection", shell)
    run.write_track(case.id, "beam_deflection", beam)
    run.write_track(case.id, "outer_ply_clpt_stress", {
        "partial_safety_factors": None, "mesh_retuned": False,
    })
    run.write_track(case.id, "outer_ply_clpt_strain", {"partial_safety_factors": None})
    run.write_track(case.id, "extreme_fibre_beam_stress", {
        "comparison": envelope, "partial_safety_factors": None,
    })
    run.write_track(case.id, "extreme_fibre_beam_strain", {"partial_safety_factors": None})
    run.write_track(case.id, "buckling", {
        "shell": {"load_factors": [13.7], "modes": modes, "partial_safety_factors": None},
        "beam": {"load_factors": [94.2], "modes": modes, "partial_safety_factors": None},
        "partial_safety_factors": None, "mesh_retuned": False,
    })
    run.write_track(case.id, "blade_vibration", {
        "shell": {"frequencies_hz": [9.08], "partial_safety_factors": None},
        "beam": {"frequencies_hz": [2.72], "partial_safety_factors": None},
        "partial_safety_factors": None, "mesh_retuned": False,
    })
    run.write_track(case.id, "rotor_vibration", {
        "shell": {"frequencies_hz": [9.08, 9.08], "n_blades": 2,
                  "partial_safety_factors": None},
        "beam": {"frequencies_hz": [2.72, 2.72], "n_blades": 2,
                 "partial_safety_factors": None},
        "partial_safety_factors": None, "mesh_retuned": False,
    })
    run.fatigue = {
        "aim_years": 20.0, "partial_safety_factors": None,
        "shell": {"history": history, "peak_stress_pa": history[-1]["peak_stress_pa"],
                  "cycles_n": None, "life_years": None, "reason": _LIFE},
        "beam": {"history": history, "peak_stress_pa": history[-1]["peak_stress_pa"],
                 "cycles_n": None, "life_years": None, "reason": _LIFE},
    }
    path = run.dump(tmp_path / "matrix-run.json")
    loaded = MatrixRun.load(path)
    kept = loaded.case(case.id).tracks
    assert len(kept["shell_deflection"]["stations_m"]) == n
    assert len(kept["shell_deflection"]["translation_m"]) == n
    assert len(kept["shell_deflection"]["rotation_rad"]) == n
    assert len(kept["shell_deflection"]["twist_rad"]) == n
    assert len(kept["extreme_fibre_beam_stress"]["comparison"]["stations_m"]) == n
    assert len(kept["buckling"]["shell"]["modes"]) == n
    assert len(loaded.fatigue["shell"]["history"]) == n
    written = write_limit_state_reports(path, tmp_path / "docs", tmp_path / "media")
    deflection = written["deflection"].read_text(encoding="utf-8")
    assert "6.9" in deflection
    assert "0.69" in deflection
    assert "cannot be drawn until an uncut dump exists" not in deflection


def test_solve_quality_cites_stored_archives_and_locators(tmp_path: Path) -> None:
    dump = _dump(tmp_path / "matrix-run.json")
    run = MatrixRun.load(dump)
    shell = _stub_archive(
        solver="shell-fem",
        energy_maps=_energy_maps(),
        ply_point_comparison=_ply_points(),
    )
    beam = _stub_archive(solver=BEAM_SOLVER, consistency=_ladder())
    run.attach_result_levels("1.2@U_out", shell)
    run.attach_result_levels("1.2@U_out", beam, solver=BEAM_SOLVER)
    dump = run.dump(tmp_path / "with-levels.json")
    written = write_limit_state_reports(dump, tmp_path / "docs", tmp_path / "media")
    beam_key = f"1.2@U_out#{BEAM_SOLVER}"
    for name in _PAGES:
        text = written[name].read_text(encoding="utf-8")
        for heading in _SOLVE_HEADINGS:
            assert heading in text
        quality = text.split("## Solve quality and detail", 1)[1]
        assert "gauss_integrates_to_element" in quality
        assert "2e-12" in quality
        assert beam_key in quality
        assert "through_stack" in quality
        assert "outer_face" in quality
        assert "station 0.25 m" in quality
        assert "region skin" in quality
        assert "element 2" in quality
        assert "ply 0" in quality
        assert "through-thickness 0.001 m" in quality
        assert "0.042" in quality
        assert "membrane" in quality
        assert "1.5" in quality
        assert "modal shell" in quality
        assert "`with-levels-result-levels/" in quality
        assert "locator absent" in quality
        assert "no stored catalogue-rotor mesh-size dumps" in quality
        assert "The structural solve was not repeated" in quality
    executive = written["executive"].read_text(encoding="utf-8")
    others = "\n".join(
        written[name].read_text(encoding="utf-8")
        for name in ("blade", "deflection", "strength", "stability", "fatigue"))
    for number in re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", executive):
        assert number in others


def _stub_archive(**extra: object) -> ResultLevelsArchive:
    arrays = {}
    for group in GROUPS:
        arrays[f"{group}_station_m"] = np.zeros(0, dtype=float)
        arrays[f"{group}_region"] = np.zeros(0, dtype="U64")
        arrays[f"{group}_element_id"] = np.zeros(0, dtype=np.int64)
        arrays[f"{group}_gauss_index"] = np.zeros(0, dtype=np.int64)
        arrays[f"{group}_ply_index"] = np.zeros(0, dtype=np.int64)
        arrays[f"{group}_through_thickness_m"] = np.zeros(0, dtype=float)
    index = {"schema": SCHEMA, "groups": list(GROUPS), **extra}
    return ResultLevelsArchive(index, arrays)


def _ladder() -> dict[str, object]:
    return {
        "gate": False,
        "pin_includes_pr71": True,
        "onedfem_pin": "48c96eb3ac6eac03a6b3b8fb46081ba1b4d21787",
        "mesh_sweep": {
            "status": "absent",
            "reason": "no stored catalogue-rotor mesh-size dumps with result-levels archives",
            "mesh_sizes": None,
        },
        "checks": {
            "gauss_integrates_to_element": {
                "absent": False, "max_abs": 1.0e-9, "relative": 2.0e-12,
            },
            "element_sums_to_total": {
                "absent": False, "left": 1.5, "right": 1.5, "relative": 0.0,
            },
            "total_equals_half_work": {
                "absent": True, "reason": "a compared scalar is missing",
            },
            "reactions_balance_applied": {"absent": False, "relative": 3.0e-8},
            "nodal_recovers_gauss": {
                "absent": True,
                "reason": "gauss or recovered nodal field is missing",
            },
        },
    }


def _energy_maps() -> dict[str, object]:
    return {
        "static": {
            "status": "loaded",
            "parts": ["membrane", "bending"],
            "by_region": {"skin": {"membrane": 1.5, "bending": 0.5, "n": 4}},
            "by_span": [{"station_m": 0.25, "n": 4, "skin": {"membrane": 1.5, "bending": 0.5}}],
        },
        "modal": {
            "shell": {
                "status": "loaded", "solver": "shell-fem", "n_modes": 1,
                "modes": [{
                    "mode": 0, "frequency_hz": 9.08, "energy": 2.0,
                    "by_region": {"skin": {"energy": 2.0, "fraction": 1.0}},
                }],
            },
            "beam": {
                "status": "absent",
                "reason": "per-element modal strain energy was not supplied",
            },
        },
        "strength": {
            "status": "loaded",
            "source": "stress_material",
            "through_stack": {
                "station_m": 0.25, "region": "skin", "element_id": 2, "ply_index": 0,
                "through_thickness_m": 0.001, "source": "stress_material",
                "index": None, "stress_magnitude_pa": 1.2e6,
                "partial_safety_factors": None,
            },
            "outer_face": {
                "station_m": 0.25, "region": "skin", "element_id": 2, "ply_index": 0,
                "through_thickness_m": 0.0025, "source": "stress_material",
                "index": None, "stress_magnitude_pa": 1.1e6,
                "partial_safety_factors": None,
            },
            "same_ply": True,
            "partial_safety_factors": None,
        },
        "catalogue_static": {
            "status": "absent", "reason": "no stored catalogue-rotor result-levels archive",
            "cells": None,
        },
    }


def _ply_points() -> dict[str, object]:
    return {
        "n_recovered": 2,
        "n_pairs": 1,
        "n_unpaired": 1,
        "pairs": [{
            "station_m": 0.25, "region": "skin", "ply_index": 0,
            "through_thickness_m": 0.001, "relative": 0.042,
        }],
        "catalogue_rotor": {
            "status": "absent",
            "reason": "no stored catalogue-rotor shell+beam pair with ply-level archives",
            "cells": None,
        },
    }


def _dump(path: Path) -> Path:
    shape = {"z_m": [1.0, 7.5], "chord_m": [1.0, 0.4], "twist_deg": [0.0, 0.0],
             "aerofoil": ["root", "tip"]}
    heavy = _case("1.2@U_out", STATUS_RUN, 3.0, "")
    same = _case("2.1@U_out", STATUS_RUN, 3.0, "")
    light = _case("6.1@U_in", STATUS_RUN, 0.5, "")
    site = _case("8.1@U_10", STATUS_AWAITING_SITE, None, _REASON_SITE)
    bem = _case("2.1@U_in", STATUS_UNRESOLVED, None, _REASON_BEM)
    run = MatrixRun(
        "rotor", "tidal", "dnv", "template.yaml", "rotor.yaml", 0.0, 0.0, 1025.0, 2, 1.0,
        shape, {
            "label": "placeholder",
            "gravity": "existing placeholder site",
            "hydrostatic_pressure": "existing placeholder site",
            "centrifugal": "existing placeholder site",
        }, (), (), (heavy, same, light, site, bem))
    for case, scale in ((heavy, 1.0), (same, 1.0), (light, 0.1)):
        _fill(run, case.id, scale)
    run.fatigue = {
        "aim_years": 20.0,
        "partial_safety_factors": None,
        "label": "partial safety factors are absent",
        "shell_model": (
            "kernel production mesh of the published laminate "
            "(element edge 0.05 m, 16652 shell elements); "
            "caps and skin are one element with PCOMP Z0"),
        "beam_model": {
            "adjustments_applied": {"AdjFlSt": 1.0e-6, "AdjEdSt": 1.0e-6},
            "modulus_pa": 70.0e9,
            "modulus_role": "E only splits the published EI; it is not a sized laminate",
            "torsion": (
                "GJ is not in the blade file; "
                "J_t uses the smaller published bending stiffness"),
            "partial_safety_factors": None,
        },
        "shell": _life([
            {"case_id": "1.2@U_out", "peak_stress_pa": 3.5e6},
            {"case_id": "2.1@U_out", "peak_stress_pa": 3.5e6},
            {"case_id": "6.1@U_in", "peak_stress_pa": 0.2e6},
        ], 3.5e6),
        "beam": _life([
            {"case_id": "1.2@U_out", "peak_stress_pa": 8.0e6},
            {"case_id": "2.1@U_out", "peak_stress_pa": 8.0e6},
            {"case_id": "6.1@U_in", "peak_stress_pa": 0.4e6},
        ], 8.0e6),
    }
    run.timings = {"stage_errors": {"bem": _REASON_BEM}}
    run.blade_definition = {
        "n_blades": 2,
        "blade_length_m": 9.0,
        "rotor_diameter_m": 20.0,
        "stations_m": [0.0, 9.0],
        "chord_m": [0.8, 0.4],
        "twist_deg": [12.9, 0.0],
        "aerofoil": ["af1", "af9"],
        "profiles": [{"name": "NACA6_1000", "rthick": 1.0, "xy": [[1.0, 0.0], [0.0, 0.1]]}],
        "ply_book": [{
            "name": "gelcoat", "partition": "skin", "material": "gelcoat",
            "angle_deg": 0.0, "thickness_m": 0.001,
        }],
    }
    return run.dump(path)


def _life(history: list[dict[str, object]], peak: float) -> dict[str, object]:
    return {
        "history": history, "peak_stress_pa": peak, "cycles_n": None,
        "life_years": None, "aim_years": 20.0, "reason": _LIFE,
        "partial_safety_factors": None,
    }


def _case(case_id: str, status: str, inflow: float | None, reason: str) -> CaseRecord:
    load = None
    if status == STATUS_RUN:
        load = {"inflow_m_s": inflow, "z_m": [1.0]}
    return CaseRecord(
        case_id, case_id.split("@")[0], "power production", "", inflow, "U",
        1.204277, "rotor_speed_rated", 0.0, 0.0, status, reason, load)


def _fill(run: MatrixRun, case_id: str, scale: float) -> None:
    shell = {
        "stations_m": _STATIONS,
        "translation_m": [[0.0, 0.0, 0.0], [0.01 * scale, 0.05 * scale, 0.0],
                          [0.02 * scale, 0.2 * scale, 0.0]],
        "rotation_rad": [[0.0, 0.0, 0.0]] * 3,
        "twist_rad": [0.0, 0.001 * scale, 0.004 * scale],
        "blade_length_m": 9.0, "limit_m": 0.9,
        "peak_translation_m": 0.200998756 * scale,
        "miss": False, "mesh_retuned": False, "partial_safety_factors": None,
        "axis": 2,
    }
    beam = {
        "stations_m": [0.0, 1.0, 2.0, 4.0, 6.5],
        "translation_m": [[0.0, 0.0, 0.0], [0.0, 0.005 * scale, 0.02 * scale],
                          [0.0, 0.01 * scale, 0.04 * scale],
                          [0.0, 0.015 * scale, 0.07 * scale],
                          [0.0, 0.02 * scale, 0.1 * scale]],
        "rotation_rad": [[0.0, 0.0, 0.0], [0.0002 * scale, 0.0, 0.0],
                         [0.0005 * scale, 0.0, 0.0], [0.001 * scale, 0.0, 0.0],
                         [0.002 * scale, 0.0, 0.0]],
        "twist_rad": None,
        "blade_length_m": 9.0, "limit_m": 0.9,
        "peak_translation_m": 0.10198039 * scale,
        "miss": False, "mesh_retuned": False, "partial_safety_factors": None,
    }
    envelope = {
        "stations_m": _STATIONS,
        "shell_min": [-1.0e6 * scale, -2.0e6 * scale, -4.0e6 * scale],
        "shell_max": [1.0e6 * scale, 4.0e6 * scale, 12.5e6 * scale],
        "beam_min": [-2.0e6 * scale, -3.0e6 * scale, -5.0e6 * scale],
        "beam_max": [2.0e6 * scale, 6.0e6 * scale, 20.0e6 * scale],
        "peak_abs_difference": 7.5e6 * scale,
        "partial_safety_factors": None,
    }
    strain = {
        "stations_m": _STATIONS,
        "shell_min": [-0.001 * scale] * 3,
        "shell_max": [0.001 * scale, 0.002 * scale, 0.004 * scale],
        "beam_min": [-0.002 * scale] * 3,
        "beam_max": [0.002 * scale, 0.003 * scale, 0.006 * scale],
        "peak_abs_difference": 0.002 * scale,
        "partial_safety_factors": None,
    }
    index = 1.25 * scale
    ply = {
        "element_ids": [17], "face": ["bottom"], "ply_index": [2],
        "z_m": [6.5], "xyz_m": [[0.0, 0.0, 6.5]], "span_axis": 2,
        "stress_material_pa": [[12.5e6 * scale, 0.0, 0.0]],
        "partial_safety_factors": None, "mesh_retuned": False,
        "failure_indices": {
            "indices": {
                "hashin": index, "max_stress": 1.4 * scale,
                "fibre_failure": index, "inter_fibre_failure": 1.4 * scale,
                "tsai_wu": None, "tsai_hill": None,
            },
            "failing": [{
                "element": 17, "ply": 2, "face": "bottom",
                "criterion": "hashin", "index": index,
            }],
            "partial_safety_factors": None,
            "label": "partial safety factors are absent",
        },
    }
    hz = [2.72, 4.45, 7.52, 13.6, 15.7, 28.3]
    shell_hz = [9.08, 12.0, 24.7, 40.4, 45.5, 51.9]
    slots = {
        "shell_deflection": shell,
        "beam_deflection": beam,
        "outer_ply_clpt_stress": ply,
        "outer_ply_clpt_strain": {"element_ids": [17], "xyz_m": [[0.0, 0.0, 6.5]],
                                  "span_axis": 2, "partial_safety_factors": None},
        "extreme_fibre_beam_stress": {"comparison": envelope, "partial_safety_factors": None},
        "extreme_fibre_beam_strain": {"comparison": strain, "partial_safety_factors": None},
        "buckling": {
            "shell": {"load_factors": [13.7 / scale], "modes": [0.0, 0.4 * scale, 1.0],
                      "partial_safety_factors": None},
            "beam": {"load_factors": [94.2 / scale], "modes": [0.0, 0.2 * scale, 0.8],
                     "partial_safety_factors": None},
            "partial_safety_factors": None, "mesh_retuned": False,
        },
        "blade_vibration": {
            "shell": {"frequencies_hz": shell_hz, "modes": [[0.0, 1.0]],
                      "partial_safety_factors": None},
            "beam": {"frequencies_hz": hz, "modes": [[0.0, 1.0]],
                     "partial_safety_factors": None},
            "partial_safety_factors": None, "mesh_retuned": False,
        },
        "rotor_vibration": {
            "shell": {"frequencies_hz": shell_hz * 2, "blade_frequencies_hz": shell_hz,
                      "n_blades": 2, "partial_safety_factors": None},
            "beam": {"frequencies_hz": hz * 2, "blade_frequencies_hz": hz,
                     "n_blades": 2, "partial_safety_factors": None},
            "partial_safety_factors": None, "mesh_retuned": False,
        },
    }
    assert set(slots) == set(TRACKS)
    for name, value in slots.items():
        run.write_track(case_id, name, value)
