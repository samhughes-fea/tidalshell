"""Parameter schema, JSON round trip, hashing and layup validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tidalshell.core.errors import ParameterError
from tidalshell.factories import library_from_params
from tidalshell.model_options import ModelOptions
from tidalshell.params import LayupSpec, ModelParams, PlyGroupSpec, from_dict, json_schema


def test_json_round_trip(tmp_path: Path) -> None:
    p = ModelParams()
    f = tmp_path / "p.json"
    p.to_json(f)
    q = ModelParams.from_json(f)
    assert q == p
    assert q.topology_hash() == p.topology_hash()


def test_partial_dict_uses_defaults_and_rejects_unknown_keys() -> None:
    q = from_dict(ModelParams, {"blade": {"span": 10.0, "chord": 0.8}})
    assert q.blade.span == 10.0
    assert q.blade.chord.values == (0.8,)
    assert q.structure == ModelParams().structure
    with pytest.raises(ParameterError):
        from_dict(ModelParams, {"blade": {"spam": 1}})


def test_hash_split() -> None:
    p = ModelParams()
    mesh_change = replace(p, mesh=replace(p.mesh, chord_element_size=0.01))
    assert mesh_change.topology_hash() != p.topology_hash()
    mat_change = replace(p, materials=(*p.materials[:-1], replace(p.materials[-1], rho=1.0)))
    assert mat_change.topology_hash() == p.topology_hash()
    assert mat_change.property_hash() != p.property_hash()
    # "fit" places ply stops as nodes: a different mesh
    fit = replace(p, structure=replace(p.structure, fill="fit"))
    assert fit.topology_hash() != p.topology_hash()
    options_change = replace(p, options=ModelOptions(beam_theory="timoshenko"))
    assert options_change.topology_hash() == p.topology_hash()
    assert options_change.property_hash() == p.property_hash()


def test_schema_covers_tree() -> None:
    s = json_schema()
    assert s["type"] == "object"
    assert {"blade", "structure", "materials", "layups", "mesh", "aero", "options"} <= set(
        s["properties"])
    assert s["properties"]["options"]["properties"]["beam_theory"]["enum"][0] == "euler_bernoulli"


def test_layup_without_plies_somewhere_is_rejected() -> None:
    p = ModelParams()
    bad = LayupSpec("skin", (PlyGroupSpec("triax_glass", 0.001, 0.0, 2, 0.0, 6.0),))
    lay = tuple(bad if s.name == "skin" else s for s in p.layups)
    with pytest.raises(ParameterError, match="no plies"):
        library_from_params(replace(p, layups=lay))


def test_cyclic_layup_base_is_rejected() -> None:
    p = ModelParams()
    a = LayupSpec("a", (PlyGroupSpec("biax_glass", 0.001),), base="b")
    b = LayupSpec("b", (PlyGroupSpec("biax_glass", 0.001),), base="a")
    with pytest.raises(ParameterError, match="cyclic"):
        library_from_params(replace(p, layups=(*p.layups, a, b)))
