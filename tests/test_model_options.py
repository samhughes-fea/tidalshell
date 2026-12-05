"""Selectable model rungs default to today's production choices."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tidalshell.core.errors import ParameterError
from tidalshell.model_options import (
    BEAM_ELEMENT,
    DEFAULT_RUNGS,
    ROLE_DEFAULT,
    ROLE_VARIANT,
    RUNGS,
    STAGES,
    TIMOSHENKO_ELEMENT,
    ModelOptions,
    options_of,
    production_options,
)
from tidalshell.params import ModelParams, from_dict
from tidalshell.results.reference_rotors import record_reference
from tidalshell.results.run_header import collect_run_header
from tidalshell.solvers.shellfem import kinematics_model


def test_defaults_are_todays_production_rungs() -> None:
    options = ModelOptions()
    assert options.beam_theory == "euler_bernoulli"
    assert options.section_source == "elastodyn_scalars"
    assert options.shell_kinematics == "fsdt"
    assert options.loss_model == "none"
    assert options.rotation_terms == "none"
    assert production_options() == options
    assert options_of(None) == options
    assert options_of(ModelParams()) == options
    assert BEAM_ELEMENT == "LinearEulerBernoulliBeamElement3D"
    assert DEFAULT_RUNGS == {
        "beam_theory": "euler_bernoulli",
        "section_source": "elastodyn_scalars",
        "shell_kinematics": "fsdt",
        "loss_model": "none",
        "rotation_terms": "none",
    }


def test_record_marks_defaults_and_labels_a_higher_rung_as_variant() -> None:
    recorded = ModelOptions().record()
    assert tuple(recorded) == STAGES
    for stage in STAGES:
        assert recorded[stage]["selected"] == DEFAULT_RUNGS[stage]
        assert recorded[stage]["role"] == ROLE_DEFAULT
        assert recorded[stage]["held"] == list(RUNGS[stage])
        assert recorded[stage]["label"]
    variant = ModelOptions(beam_theory="timoshenko", shell_kinematics="condensed_refined_zigzag")
    block = variant.record()
    assert block["beam_theory"]["role"] == ROLE_VARIANT
    assert block["beam_theory"]["selected"] == "timoshenko"
    assert block["shell_kinematics"]["role"] == ROLE_VARIANT
    assert block["section_source"]["role"] == ROLE_DEFAULT
    assert variant.variant_stages() == ("beam_theory", "shell_kinematics")
    assert ModelOptions().variant_stages() == ()


def test_unknown_rung_is_rejected() -> None:
    with pytest.raises(ParameterError, match=r"options\.beam_theory"):
        ModelOptions(beam_theory="geometrically_exact")
    with pytest.raises(ParameterError, match="unknown keys"):
        from_dict(ModelParams, {"options": {"spam": "fsdt"}})


def test_a_labelled_variant_is_refused_until_promoted() -> None:
    ModelOptions().require_production()
    variant = ModelOptions(loss_model="prandtl_buhl")
    with pytest.raises(ValueError, match="labelled variant"):
        variant.require_production()
    assert variant.require_stage("loss_model") == "prandtl_buhl"
    ModelOptions(rotation_terms="centrifugal").require_stage("rotation_terms")
    assert ModelOptions(rotation_terms="added_mass").require_stage(
        "rotation_terms") == "added_mass"
    assert variant.require_stage("beam_theory") == "euler_bernoulli"


def test_params_json_keeps_defaults_and_roundtrips_a_variant(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    ModelParams().to_json(path)
    loaded = ModelParams.from_json(path)
    assert loaded.options == ModelOptions()
    omitted = from_dict(ModelParams, {"name": "tidal_12m"})
    assert omitted.options == ModelOptions()
    chosen = replace(ModelParams(), options=ModelOptions(section_source="coupled_6x6"))
    chosen.to_json(path)
    restored = ModelParams.from_json(path)
    assert restored.options.section_source == "coupled_6x6"
    assert restored.options.record()["section_source"]["role"] == ROLE_VARIANT
    assert ModelParams().options.section_source == "elastodyn_scalars"


def test_header_records_the_model_block_and_does_not_promote_a_variant() -> None:
    default = collect_run_header({})
    assert default["model"] == ModelOptions().record()
    variant = ModelOptions(rotation_terms="centrifugal_coriolis")
    header = collect_run_header({}, variant)
    assert header["model"]["rotation_terms"]["selected"] == "centrifugal_coriolis"
    assert header["model"]["rotation_terms"]["role"] == ROLE_VARIANT
    assert header["model"]["beam_theory"]["role"] == ROLE_DEFAULT
    assert ModelOptions().rotation_terms == "none"


_ROTOR = {"n_blades": 2, "density": 1025.0}


def test_catalogue_and_matrix_paths_refuse_unimplemented_variants(tmp_path: Path) -> None:
    implemented = ModelOptions(beam_theory="timoshenko", section_source="coupled_6x6")
    implemented.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        implemented.require_production()
    assert TIMOSHENKO_ELEMENT == "LinearTimoshenkoBeamElement3D"
    with pytest.raises(ValueError, match="beam_theory='warping'"):
        record_reference(tmp_path, "rotor", _ROTOR, ModelOptions(beam_theory="warping"))
    zigzag = ModelOptions(shell_kinematics="condensed_refined_zigzag")
    zigzag.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        zigzag.require_production()
    with pytest.raises(ValueError, match="shell_kinematics='layerwise'"):
        record_reference(tmp_path, "rotor", _ROTOR, ModelOptions(shell_kinematics="layerwise"))
    prandtl = ModelOptions(loss_model="prandtl")
    prandtl.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        prandtl.require_production()
    assert ModelOptions().loss_model == "none"
    spinning = ModelOptions(rotation_terms="centrifugal_coriolis")
    spinning.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        spinning.require_production()
    assert ModelOptions().rotation_terms == "none"
    in_water = ModelOptions(rotation_terms="added_mass")
    in_water.require_implemented()
    with pytest.raises(ValueError, match="labelled variant"):
        in_water.require_production()


def test_example_params_load_todays_defaults() -> None:
    root = Path(__file__).resolve().parents[1]
    loaded = ModelParams.from_json(root / "examples" / "tidal_12m.json")
    assert loaded.options == ModelOptions()
    zigzag = kinematics_model(ModelOptions(shell_kinematics="condensed_refined_zigzag"))
    assert type(zigzag).__name__ == "RefinedZigZagModel"
    assert zigzag.condensed is True
    assert type(kinematics_model(ModelOptions())).__name__ == "FSDTModel"
    with pytest.raises(ValueError, match="shell_kinematics='layerwise'"):
        kinematics_model(ModelOptions(shell_kinematics="layerwise"))
