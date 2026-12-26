"""The feature table of a parametric blade: ids, laminates, refused parameters."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tidalshell.blade import blade_features
from tidalshell.core.errors import ParameterError
from tidalshell.core.types import FeatureClass
from tidalshell.params import ModelParams, StringerParams

SPAN = 12.0


def test_members_are_listed_skin_first_and_bonds_and_core_last() -> None:
    s = ModelParams().structure
    s = replace(s, stringers=(StringerParams(),), core=replace(s.core, enabled=True))
    table = blade_features(s, SPAN)
    webs = [w.name for w in s.webs]
    assert [f.name for f in table] == [
        "skin", *(c.name for c in s.caps), *webs, s.stringers[0].name,
        *(r.name for r in s.ribs), "te_bond", *(f"{w}_bond" for w in webs), "core"]
    assert [f.id for f in table] == list(range(len(table)))
    assert table.by_name("skin").layup == s.skin_layup
    assert table.by_name("core").layup == s.core.material
    assert table[0].feature_class is FeatureClass.SKIN


def test_disabled_bonds_leave_no_entry() -> None:
    s = ModelParams().structure
    table = blade_features(replace(s, bond=replace(s.bond, enabled=False)), SPAN)
    assert not [f for f in table if f.feature_class is FeatureClass.BONDLINE]


def test_members_outside_the_blade_are_refused() -> None:
    s = ModelParams().structure
    with pytest.raises(ParameterError, match="z_start < z_end"):
        blade_features(replace(s, webs=(replace(s.webs[0], z_start=5.0, z_end=4.0),)), SPAN)
    with pytest.raises(ParameterError, match="outside the span"):
        blade_features(replace(s, ribs=(replace(s.ribs[0], z=SPAN + 1.0),)), SPAN)
    with pytest.raises(ParameterError, match="suction"):
        blade_features(replace(s, caps=(replace(s.caps[0], side="top"),)), SPAN)
    with pytest.raises(ParameterError, match="duplicate"):
        blade_features(replace(s, webs=(s.webs[0], s.webs[0])), SPAN)
