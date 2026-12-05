"""Liskov contract suites: every concrete subclass of each extension point is substitutable.

Subclasses are discovered at run time, so a new leaf/combinator/builder/card/polar provider
is covered automatically (a missing factory below fails the suite loudly).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import tidalshell.aero.polars as polars_mod
import tidalshell.blade.structure as features_mod
import tidalshell.export.bdf as bdf_mod
import tidalshell.kernel.leaves as leaves_mod
import tidalshell.kernel.nodes as nodes_mod
from tidalshell.app import BladeModel
from tidalshell.blade import BladeBuildContext, BladeDag
from tidalshell.core.interfaces import PolarProvider
from tidalshell.core.laws import ConstantLaw
from tidalshell.core.types import FieldSample, FloatArray
from tidalshell.export.bdf import CardBuilder, ExportModel
from tidalshell.kernel.base import SDFNode
from tidalshell.kernel.leaves import BoxSDF, HalfSpaceSDF, PolygonSDF
from tidalshell.kernel.paths import IdentityPath
from tidalshell.structure import FeatureBuilder, FeatureTable


def concrete_subclasses(base: type, *modules: object) -> list[type]:
    found = []
    for mod in modules:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, base) and obj is not base and not inspect.isabstract(obj) \
                    and obj.__module__ == mod.__name__:  # type: ignore[attr-defined]
                found.append(obj)
    return sorted(set(found), key=lambda c: c.__name__)


# ----------------------------------------------------------------------------- SDF nodes
_A = BoxSDF((0.0, 0.0), (0.5, 0.3), meta=1)
_B = BoxSDF((0.4, 0.1), (0.3, 0.3), meta=2)
_SQUARE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


class _Provider:
    def section_polygon(self, z: float) -> FloatArray:
        return _SQUARE * (1.0 + 0.1 * z)


SDF_FACTORIES: dict[str, Callable[[], SDFNode]] = {
    "PolygonSDF": lambda: PolygonSDF(_SQUARE, 3),
    "LoftedPolygonSDF": lambda: leaves_mod.LoftedPolygonSDF(_Provider(), 3),
    "OffsetSDF": lambda: leaves_mod.OffsetSDF(_A, ConstantLaw(0.1)),
    "BoxSDF": lambda: BoxSDF((0.0, 0.0), (0.5, 0.2), 0.3, 4),
    "HalfSpaceSDF": lambda: HalfSpaceSDF(0.1, 0.7, 5),
    "SlabSDF": lambda: leaves_mod.SlabSDF(0.1, 0.05, 0.2, 6),
    "SpanwiseSlabSDF": lambda: leaves_mod.SpanwiseSlabSDF(0.5, 0.1, 7),
    "CapsuleSDF": lambda: leaves_mod.CapsuleSDF(0.0, 0.0, 1.0, 0.5, 0.1, 8),
    "SweptProfileSDF": lambda: leaves_mod.SweptProfileSDF(IdentityPath(), 0.0, 0.0, 0.4, 0.2, 9),
    "MinNode": lambda: nodes_mod.MinNode(_A, _B),
    "MaxNode": lambda: nodes_mod.MaxNode(_A, _B),
    "ComplementNode": lambda: nodes_mod.ComplementNode(_A),
    "AbsNode": lambda: nodes_mod.AbsNode(_A),
    "TagNode": lambda: nodes_mod.TagNode(_A, 11),
    "SubNode": lambda: nodes_mod.SubNode(_A, _B),
    "SMinNode": lambda: nodes_mod.SMinNode(_A, _B, 0.1),
    "SMaxNode": lambda: nodes_mod.SMaxNode(_A, _B, 0.1),
    "OffsetNode": lambda: nodes_mod.OffsetNode(_A, 0.05),
    "SweepNode": lambda: nodes_mod.SweepNode(_A, IdentityPath()),
    "PriorityUnionNode": lambda: nodes_mod.PriorityUnionNode([_A, _B], [1, 2]),
    "TrimNode": lambda: nodes_mod.TrimNode(_A, _B),
    "MidSurfaceNode": lambda: nodes_mod.MidSurfaceNode(_A, nodes_mod.OffsetNode(_A, -0.05)),
    # thickness field varying with z: 0.02 + 0.01 z
    "FieldOffsetNode": lambda: nodes_mod.FieldOffsetNode(_A, lambda p: 0.02 + 0.01 * p[:, 2], 0.5),
}
SDF_CLASSES = concrete_subclasses(SDFNode, leaves_mod, nodes_mod)


def test_every_sdf_class_has_a_contract_factory() -> None:
    missing = {c.__name__ for c in SDF_CLASSES} - set(SDF_FACTORIES)
    assert not missing, f"add contract factories for {sorted(missing)}"


@pytest.mark.parametrize("name", sorted(SDF_FACTORIES))
def test_sdf_contract(name: str) -> None:
    node = SDF_FACTORIES[name]()
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-2, 2, (400, 2)), rng.uniform(0, 2, 400)])
    s = node.evaluate(pts)
    assert isinstance(s, FieldSample)
    assert s.phi.shape == (400,) and s.meta.shape == (400,)
    assert s.meta.dtype == np.int32 and s.phi.dtype == np.float64
    assert np.isfinite(s.phi).all()
    again = node.evaluate(pts.copy())
    np.testing.assert_array_equal(again.phi, s.phi)  # pure
    np.testing.assert_array_equal(again.meta, s.meta)
    # 1-Lipschitz in the section plane (the narrow band relies on it)
    q = pts.copy()
    q[:, :2] += rng.normal(scale=1e-3, size=(400, 2))
    dphi = np.abs(node.evaluate(q).phi - s.phi)
    assert np.all(dphi <= np.linalg.norm(q - pts, axis=1) * (1 + 1e-9) + 1e-12)
    # empty batches are valid input
    assert node.evaluate(np.zeros((0, 3))).phi.shape == (0,)


# ----------------------------------------------------------------------------- feature builders
FEATURE_CLASSES = concrete_subclasses(FeatureBuilder, features_mod)


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=lambda c: c.__name__)
def test_feature_builder_contract(cls: type, dag: BladeDag, params) -> None:  # type: ignore[no-untyped-def]
    structure = replace(params.structure, core=replace(params.structure.core, enabled=True))
    from tidalshell.factories import library_from_params
    ctx = BladeBuildContext(dag.geometry, dag.oml, library_from_params(params), FeatureTable(),
                            structure.ramp_ratio, structure)
    prior: list[object] = []
    # builders that join earlier features get the default prior contributions
    for b in (features_mod.SkinBuilder(), features_mod.SparCapBuilder(),
              features_mod.WebBuilder()):
        if not isinstance(b, cls):
            prior.extend(b.build(ctx, prior))  # type: ignore[arg-type]
    n_before = len(ctx.table)
    out = cls().build(ctx, prior)
    assert isinstance(out, list)
    ids = {c.spec.id for c in out}
    assert ids <= set(range(n_before, len(ctx.table)))  # registers its own specs only
    pts = np.column_stack([np.zeros(5), np.zeros(5), np.linspace(0.5, 11.5, 5)])
    for c in out:
        for field in ("band", "region", "mid", "tagger_field"):
            node = getattr(c, field, None)
            if node is not None:
                s = node.evaluate(pts)
                assert s.phi.shape == (5,) and s.meta.dtype == np.int32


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

