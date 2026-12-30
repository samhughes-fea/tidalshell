"""A module that moved is still found at its old path, with the same objects."""

import importlib
import pickle

import pytest

from tidalshell.core import ModelOptions

MOVED = [
    ("tidalshell.loads.cards", "tidalshell.cards.load_cards"),
    ("tidalshell.model_options", "tidalshell.core.model_options"),
    ("tidalshell.stage_log", "tidalshell.core.stage_log"),
]


@pytest.mark.parametrize(("old", "new"), MOVED)
def test_the_old_path_gives_the_same_objects(old: str, new: str) -> None:
    before, after = importlib.import_module(old), importlib.import_module(new)
    own = {name for name, value in vars(after).items()
           if not name.startswith("_") and getattr(value, "__module__", None) == new}
    assert own <= set(before.__all__)
    for name in before.__all__:
        assert getattr(before, name) is getattr(after, name)


def test_a_pickle_that_names_the_old_module_loads() -> None:
    options = ModelOptions(loss_model="prandtl")
    saved = pickle.dumps(options, protocol=0)
    old = saved.replace(b"tidalshell.core.model_options", b"tidalshell.model_options")
    assert old != saved
    assert pickle.loads(old) == options


def test_node_masses_keeps_its_old_path() -> None:
    from tidalshell import export, mesh
    from tidalshell.export import bdf

    assert mesh.node_masses is export.node_masses is bdf.node_masses
