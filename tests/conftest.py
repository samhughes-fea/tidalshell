from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tidalshell.app import BladeModel, create_builder
from tidalshell.blade import BladeDag, BladeDagAssembler
from tidalshell.factories import geometry_from_params, library_from_params
from tidalshell.params import ModelParams

_BUNDLED_XFOIL = Path(__file__).resolve().parents[1] / "tools" / "xfoil" / "xfoil.exe"
if "XFOIL_PATH" not in os.environ and _BUNDLED_XFOIL.exists():
    os.environ["XFOIL_PATH"] = str(_BUNDLED_XFOIL)


SLOW = frozenset(
    line.strip()
    for line in Path(__file__).with_name("slow_tests.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
)
"""Node ids, without parameters, of the tests marked ``slow`` (tests/slow_tests.txt)."""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark the slow tests, and keep the tests that share a mesh on one worker.

    CI runs ``--dist loadgroup`` (.github/standard.yml): the tests of one group go to one
    worker, which builds the default blade's ``model``, or a file's own fixtures, once
    instead of once per worker. Any other slow test may go to any worker.
    """
    for item in items:
        slow = item.nodeid.split("[")[0] in SLOW
        if slow:
            item.add_marker(pytest.mark.slow)
        fixtures = item._fixtureinfo.name2fixturedefs.get("model", ())
        if fixtures and fixtures[-1].scope == "session":
            item.add_marker(pytest.mark.xdist_group("model"))
        elif not slow:
            item.add_marker(pytest.mark.xdist_group(item.path.name))


def small_params() -> ModelParams:
    """Default blade with a coarse mesh (and a coarse chordal tolerance: the default 0.2 mm
    makes ~10^6 elements) so the full pipeline runs in seconds."""
    p = ModelParams()
    return replace(p, mesh=replace(p.mesh, chord_element_size=0.04, span_element_size=0.25,
                                   field_resolution=0.004, chordal_tolerance=0.002))


@pytest.fixture(scope="session")
def params() -> ModelParams:
    return small_params()


@pytest.fixture(scope="session")
def dag(params: ModelParams) -> BladeDag:
    return BladeDagAssembler().assemble(geometry_from_params(params.blade),
                                        library_from_params(params), params.structure)


@pytest.fixture(scope="session")
def model(params: ModelParams) -> BladeModel:
    """The kernel production mesh. ``kernel_mesh=False`` is the comparison remesh."""
    return create_builder(workers=1).build(params)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
