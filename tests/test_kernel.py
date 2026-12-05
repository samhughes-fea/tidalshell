"""BVH, leaves and combinators: exactness, metadata propagation and the OML clip."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.core.laws import ConstantLaw, TableLaw
from tidalshell.kernel.bvh import SegmentBVH
from tidalshell.kernel.leaves import (
    BoxSDF,
    CapsuleSDF,
    HalfSpaceSDF,
    LoftedPolygonSDF,
    PolygonSDF,
    SlabSDF,
    SweptProfileSDF,
)
from tidalshell.kernel.nodes import (
    MaxNode,
    MidSurfaceNode,
    MinNode,
    PriorityUnionNode,
    SMinNode,
    SubNode,
    TrimNode,
)
from tidalshell.kernel.paths import LawPath


def star(n: int = 9, r0: float = 1.0, r1: float = 0.45) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    r = np.where(np.arange(2 * n) % 2 == 0, r0, r1)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def pts3(xy: np.ndarray, z: float = 0.0) -> np.ndarray:
    return np.column_stack([xy, np.full(len(xy), z)])


def test_bvh_matches_brute_force_on_nonconvex_polygon(rng: np.random.Generator) -> None:
    bvh = SegmentBVH(star())
    p = rng.uniform(-1.5, 1.5, (4000, 2))
    np.testing.assert_allclose(bvh.signed_distance(p), bvh.brute_force_signed_distance(p),
                               atol=1e-12)


def test_bvh_orientation_independent() -> None:
    poly = star()
    p = np.array([[0.0, 0.0], [2.0, 0.0]])
    a = SegmentBVH(poly).signed_distance(p)
    b = SegmentBVH(poly[::-1]).signed_distance(p)
    np.testing.assert_allclose(a, b)
    assert a[0] < 0 < a[1]


def test_polygon_sdf_circle_exactness(rng: np.random.Generator) -> None:
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    sdf = PolygonSDF(np.column_stack([np.cos(t), np.sin(t)]))
    p = rng.uniform(-2, 2, (2000, 2))
    exact = np.linalg.norm(p, axis=1) - 1.0
    np.testing.assert_allclose(sdf.evaluate(pts3(p)).phi, exact, atol=2e-6)


class _CountingSections:
    def __init__(self) -> None:
        self.built = 0

    def section_polygon(self, z: float) -> np.ndarray:
        self.built += 1
        return star(r0=1.0 + 0.01 * z)


def test_repeated_sweep_wider_than_the_section_cache_keeps_what_fits() -> None:
    """Ten planes, a cache of four, the same batch twice (a ray march): the second pass
    rebuilds only the six that do not fit, and the distances are unchanged."""
    sections = _CountingSections()
    sdf = LoftedPolygonSDF(sections, cache_size=4)
    p = np.column_stack([np.full(10, 0.2), np.zeros(10), np.arange(10.0)])
    first = sdf.evaluate(p).phi
    assert sections.built == 10
    sections.built = 0
    np.testing.assert_array_equal(sdf.evaluate(p).phi, first)
    assert sections.built == 6


@pytest.mark.parametrize("node", [
    BoxSDF((0.1, -0.2), (0.5, 0.3), 0.4),
    CapsuleSDF(-0.3, 0.0, 0.4, 0.2, 0.1),
    SlabSDF(0.2, 0.05, 0.3),
    HalfSpaceSDF(0.1, 1.0),
])
def test_leaf_gradient_is_unit(node: object, rng: np.random.Generator) -> None:
    p = rng.uniform(-1, 1, (500, 2))
    h = 1e-6
    f = node.evaluate  # type: ignore[attr-defined]
    ex, ey = np.array([h, 0.0]), np.array([0.0, h])
    gx = (f(pts3(p + ex)).phi - f(pts3(p - ex)).phi) / (2 * h)
    gy = (f(pts3(p + ey)).phi - f(pts3(p - ey)).phi) / (2 * h)
    g = np.hypot(gx, gy)
    # exact SDFs: |grad| = 1 almost everywhere (box interiors can have 1 at medial axis)
    assert np.median(np.abs(g - 1.0)) < 1e-6


def test_box_sdf_exact_values() -> None:
    box = BoxSDF((0.0, 0.0), (1.0, 0.5))
    p = pts3(np.array([[2.0, 0.0], [0.0, 0.0], [2.0, 1.5], [0.5, 0.25]]))
    np.testing.assert_allclose(box.evaluate(p).phi, [1.0, -0.5, np.sqrt(2.0), -0.25])


def test_swept_profile_follows_path_and_laws() -> None:
    path = LawPath(ConstantLaw(0.0), ConstantLaw(0.0), TableLaw([0, 10], [0.0, np.pi / 2],
                                                                "linear"))
    prof = SweptProfileSDF(path, 1.0, 0.0, 0.2, TableLaw([0, 10], [0.2, 0.4], "linear"))
    # at z=10 the frame is rotated by 90 deg: local (1, 0) is global (0, 1)
    p = np.array([[0.0, 1.0, 10.0], [1.0, 0.0, 10.0]])
    phi = prof.evaluate(p).phi
    assert phi[0] == pytest.approx(-0.1)
    assert phi[1] > 0.5


def test_combinator_metadata() -> None:
    a = BoxSDF((0.0, 0.0), (1.0, 1.0), meta=1)
    b = BoxSDF((1.0, 0.0), (1.0, 1.0), meta=2)
    p = pts3(np.array([[-0.5, 0.0], [0.5, 0.0], [1.5, 0.0], [5.0, 0.0]]))
    assert MinNode(a, b).evaluate(p).meta.tolist() == [1, 1, 2, 2]
    pu = PriorityUnionNode([a, b], [10, 20]).evaluate(p)
    assert pu.meta.tolist() == [1, 2, 2, 2]  # overlap -> higher priority, outside -> nearest
    clip = BoxSDF((0.0, 0.0), (0.6, 5.0), meta=9)
    tr = TrimNode(b, clip).evaluate(p)
    assert set(tr.meta.tolist()) == {2}  # clip never overwrites structural metadata
    mx = MaxNode(a, clip, meta_from=0).evaluate(p)
    assert set(mx.meta.tolist()) == {1}
    sub = SubNode(a, b).evaluate(p)
    assert sub.phi[0] < 0 < sub.phi[1]


def test_smin_is_below_min_and_blends() -> None:
    a = HalfSpaceSDF(0.0, 0.0, meta=1)
    b = HalfSpaceSDF(0.0, np.pi / 2, meta=2)
    p = pts3(np.array([[0.05, 0.05], [3.0, -1.0]]))
    s = SMinNode(a, b, 0.2).evaluate(p)
    m = MinNode(a, b).evaluate(p)
    assert np.all(s.phi <= m.phi + 1e-15)
    assert s.phi[0] < m.phi[0]
    assert s.phi[1] == pytest.approx(m.phi[1])


def test_mid_surface_halfway_and_thickness() -> None:
    outer = BoxSDF((0.0, 0.0), (1.0, 1.0))
    cavity = BoxSDF((0.0, 0.0), (0.9, 0.9))
    mid = MidSurfaceNode(outer, cavity)
    p = pts3(np.array([[0.95, 0.0], [0.0, 0.95]]))
    np.testing.assert_allclose(mid.evaluate(p).phi, 0.0, atol=1e-15)
    np.testing.assert_allclose(mid.thickness(p), 0.1, atol=1e-12)


def test_blade_dag_clipped_to_oml(dag, rng: np.random.Generator) -> None:  # type: ignore[no-untyped-def]
    for z in (0.0, 1.2, 6.0, 11.9):
        poly = dag.geometry.section_polygon(z)
        lo, hi = poly.min(0) - 0.1, poly.max(0) + 0.1
        p = pts3(rng.uniform(lo, hi, (3000, 2)), z)
        blade = dag.structure.evaluate(p).phi
        oml = dag.oml.evaluate(p).phi
        assert np.all(blade >= oml - 1e-12), "structure leaks outside the OML"


def test_metadata_single_pass(dag) -> None:  # type: ignore[no-untyped-def]
    """Just under the suction OML: cap metadata inside the cap box, skin aft of it."""
    z = 6.0
    g = dag.geometry
    path = g.path()
    c, pa = g.chord.scalar(z), g.pitch_axis.scalar(z)

    def just_inside(fraction: float) -> np.ndarray:
        ys = np.linspace(0.0, 0.3 * c, 6000)
        x = np.full_like(ys, (fraction - pa) * c)
        pts = path.to_global(np.column_stack([x, ys, np.full_like(ys, z)]))
        k = int(np.nonzero(dag.oml.evaluate(pts).phi > 0)[0][0])
        return pts[k - 3:k - 2]  # a few tenths of a millimetre inside the OML

    assert dag.wall_meta.evaluate(just_inside(0.325)).meta[0] == dag.table.by_name("cap_ss").id
    assert dag.wall_meta.evaluate(just_inside(0.75)).meta[0] == dag.table.by_name("skin").id
