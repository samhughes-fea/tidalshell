"""Liskov contract suites: every concrete subclass of each extension point is substitutable.

Subclasses are discovered at run time, so a new card/polar provider
is covered automatically (a missing factory below fails the suite loudly).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np
import pytest

import tidalshell.aero.polars as polars_mod
import tidalshell.export.bdf as bdf_mod
from tidalshell.app import BladeModel
from tidalshell.core.interfaces import PolarProvider
from tidalshell.export.bdf import CardBuilder, ExportModel


def concrete_subclasses(base: type, *modules: object) -> list[type]:
    found = []
    for mod in modules:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, base) and obj is not base and not inspect.isabstract(obj) \
                    and obj.__module__ == mod.__name__:  # type: ignore[attr-defined]
                found.append(obj)
    return sorted(set(found), key=lambda c: c.__name__)


# ----------------------------------------------------------------------------- card builders
CARD_CLASSES = concrete_subclasses(CardBuilder, bdf_mod)


@pytest.mark.parametrize("cls", CARD_CLASSES, ids=lambda c: c.__name__)
def test_card_builder_contract(cls: type, model: BladeModel) -> None:
    em = ExportModel(model.mesh, model.properties, model.hub_center)
    lines = list(cls().lines(em))  # optional families (e.g. RBE3) may legitimately be empty
    assert all(isinstance(line, str) for line in lines)
    assert all(len(line) <= 80 for line in lines), "fixed-format lines exceed 80 columns"
    assert all(line.isascii() for line in lines)


# ----------------------------------------------------------------------------- polar providers
POLAR_FACTORIES: dict[str, Callable[[], PolarProvider]] = {
    "StationPolarSet": lambda: polars_mod.StationPolarSet(
        [2.0, 8.0], [polars_mod.Polar(np.radians([-180.0, 0.0, 180.0]), np.array([0, 0.3, 0]),
                                      np.array([0.02, 0.01, 0.02]))] * 2),
    "AnalyticPolarProvider": lambda: polars_mod.AnalyticPolarProvider(cd0=0.01),
}
POLAR_CLASSES = concrete_subclasses(PolarProvider, polars_mod)


def test_every_polar_provider_has_a_factory() -> None:
    assert {c.__name__ for c in POLAR_CLASSES} <= set(POLAR_FACTORIES)


@pytest.mark.parametrize("name", sorted(POLAR_FACTORIES))
def test_polar_provider_contract(name: str) -> None:
    p = POLAR_FACTORIES[name]()
    alpha = np.radians(np.linspace(-20, 20, 41))
    cl, cd = p.coefficients(alpha, np.full(41, 5.0))
    assert cl.shape == cd.shape == (41,)
    assert np.isfinite(cl).all() and np.all(cd >= 0)

