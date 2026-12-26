"""Polygon split for the deck writers (decision D6)."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.composite.materials import IsotropicMaterial, Ply
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.export.abaqus import AbaqusDeckWriter
from tidalshell.export.bdf import ExportModel, PropertyCards, ShellElementCards
from tidalshell.export.ccx import CcxDeckWriter
from tidalshell.export.fields import format_float
from tidalshell.export.polygons import cell_centre, split_polygons
from tidalshell.mesh.axes import MaterialAxes
from tidalshell.mesh.shell import ShellMesh

_STEEL = IsotropicMaterial("steel", 210e9, 0.3, 7800.0)


def _ring(n: int, r: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t), np.zeros(n)])


def _share_every_edge(poly: list[int], n_nodes: int) -> list[list[int]]:
    """A triangle on each edge, so every edge of ``poly`` is shared."""
    out = [poly]
    for i, (a, b) in enumerate(zip(poly, (*poly[1:], poly[0]), strict=True)):
        out.append([a, b, n_nodes + i])
    return out


def _nodes_of(poly: list[int], tips: int) -> np.ndarray:
    ring = _ring(len(poly))
    extra = np.zeros((tips, 3))
    extra[:, 0] = 3.0
    extra[:, 1] = np.arange(tips)
    return np.vstack([ring, extra])


def test_a_free_polygon_splits_only_into_quads() -> None:
    nodes = _ring(5)
    out, quads, parent = split_polygons(nodes, [(0, 1, 2, 3, 4)])
    assert quads.shape == (5, 4)
    assert np.all(quads[:, 3] >= 0)
    assert set(parent.tolist()) == {0}
    # one midpoint per edge plus the centroid, and no node on a shared edge (there is none)
    assert out.shape[0] == 5 + 5 + 1
    # the centroid is the first new node, then one midpoint per edge
    mids = 0.5 * (nodes + np.roll(nodes, -1, axis=0))
    assert np.allclose(out[6:11], mids)


def test_a_shared_odd_cell_gets_one_triangle_and_no_midpoint() -> None:
    poly = [0, 1, 2, 3, 4]
    nodes = _nodes_of(poly, 5)
    out, quads, parent = split_polygons(nodes, _share_every_edge(poly, 5))
    children = quads[parent == 0]
    assert (children[:, 3] < 0).sum() == 1
    assert (children[:, 3] >= 0).sum() == 2
    # the only new node is the centroid: nothing was inserted on a shared edge
    assert out.shape[0] == nodes.shape[0] + 1
    mids = 0.5 * (nodes[poly] + nodes[poly[1:] + poly[:1]])
    assert np.all(np.linalg.norm(out[-1] - mids, axis=1) > 1e-6)


def test_a_shared_even_cell_is_all_quads() -> None:
    poly = list(range(6))
    nodes = _nodes_of(poly, 6)
    out, quads, parent = split_polygons(nodes, _share_every_edge(poly, 6))
    children = quads[parent == 0]
    assert children.shape == (3, 4)
    assert np.all(children[:, 3] >= 0)
    assert out.shape[0] == nodes.shape[0] + 1


def test_a_node_on_a_straight_shared_edge_is_two_triangles() -> None:
    # 0-1-2 are collinear; pairing them into one quad puts the middle node on a side
    poly = [0, 1, 2, 3, 4, 5]
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                      [2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    _, quads, parent = split_polygons(nodes, _share_every_edge(poly, 6))
    children = [tuple(int(k) for k in row) for row in quads[parent == 0]]
    assert (0, 1, 6, -1) in children and (1, 2, 6, -1) in children
    assert not any(set(row[:3]) == {0, 1, 2} for row in children)


def test_quads_and_triangles_pass_through() -> None:
    nodes = _ring(4)
    _, quads, parent = split_polygons(nodes, [(0, 1, 2, 3), (0, 1, 2)])
    assert quads.tolist() == [[0, 1, 2, 3], [0, 1, 2, -1]]
    assert parent.tolist() == [0, 1]


def _tri_mesh() -> tuple[ShellMesh, ElementProperties, MaterialAxes]:
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    quads = np.array([[0, 1, 4, 3], [0, 1, 2, -1]], dtype=np.int32)
    n = 2
    mesh = ShellMesh(xyz, quads, np.zeros(n, np.int32), np.zeros(n, np.int32),
                     np.zeros(n, np.int32), np.full(n, -1, np.int8),
                     np.array([0.0, 1.0]), np.array([0, 1, 2], np.int32))
    ply = (Ply("steel", 0.004),)
    props = ElementProperties(
        np.ones(n, np.int32), np.zeros(n), np.full(n, 0.004), np.zeros(n),
        (ShellProperty(1, "skin", ply, True),), (MaterialCard(1, _STEEL),))
    z = np.tile([0.0, 0.0, 1.0], (n, 1))
    axes = MaterialAxes(z, np.tile([0.0, 1.0, 0.0], (n, 1)), np.zeros(n))
    return mesh, props, axes


def test_nastran_writes_the_triangle_and_an_offset_z0(tmp_path) -> None:  # type: ignore[no-untyped-def]
    mesh, props, _ = _tri_mesh()
    cap = ShellProperty(2, "cap_ss", (Ply("steel", 0.01), Ply("steel", 0.004)),
                        offset=0.01 / 0.014)
    props = ElementProperties(
        np.array([2, 1], np.int32), props.element_theta, props.element_thickness,
        props.element_areal_mass, (props.properties[0], cap), props.materials)
    model = ExportModel(mesh, props)
    elements = "\n".join(ShellElementCards().lines(model))
    cards = "\n".join(PropertyCards().lines(model))
    assert "CTRIA3" in elements and "CQUAD4" in elements
    z0 = -(0.5 + cap.offset) * cap.thickness
    assert format_float(z0) in cards


def test_abaqus_and_calculix_accept_triangles(tmp_path) -> None:  # type: ignore[no-untyped-def]
    mesh, props, axes = _tri_mesh()
    path = AbaqusDeckWriter().write(
        tmp_path / "tri.inp", mesh, props, axes, [], modal=False)
    text = path.read_text(encoding="utf-8")
    assert "*ELEMENT,TYPE=S3R,ELSET=EALL" in text
    assert "*ELEMENT,TYPE=S4R,ELSET=EALL" in text
    assert "*ELEMENT,TYPE=S8R" not in text
    pytest.importorskip("shell_fem")
    text = CcxDeckWriter().write(
        tmp_path / "ccx.inp", mesh, props, axes, [], modal=False).read_text(encoding="utf-8")
    assert "*ELEMENT, TYPE=S8R, ELSET=EALL" in text
    assert "*ELEMENT, TYPE=S6, ELSET=EALL" in text


# --------------------------------------------------------------------------- inside the cell
def _area_along(pts: np.ndarray, normal: np.ndarray) -> float:
    return float(0.5 * np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0) @ normal)


def _cell_normal(poly: np.ndarray) -> np.ndarray:
    area = 0.5 * np.cross(poly, np.roll(poly, -1, axis=0)).sum(axis=0)
    return np.asarray(area / np.linalg.norm(area))


def _assert_tiles(out: np.ndarray, quads: np.ndarray, parent: np.ndarray, cell: int,
                  poly: np.ndarray) -> None:
    """The children of ``cell`` wind as the cell does and their areas sum to its own:
    with every child positive, a child outside the cell would add area."""
    normal = _cell_normal(poly)
    whole = _area_along(poly, normal)
    parts = [_area_along(out[[k for k in row if k >= 0]], normal) for row in quads[parent == cell]]
    assert min(parts) > 0.0
    assert sum(parts) == pytest.approx(whole, rel=1e-12)


def _hexagon_with_a_reflex_corner() -> np.ndarray:
    # a rib cell whose boundary dents in at node 1 (as next to a web on the kernel mesh)
    return np.array([[0.0, 0.0, 0.0], [1.0, 0.35, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
                     [1.0, 1.2, 0.0], [0.0, 1.0, 0.0]])


def test_a_reflex_corner_is_split_through_the_corner_not_across_it() -> None:
    """The quad (0, 1, 2, centre) is concave at the reflex node 1. Its other diagonal,
    0-2, cuts the triangle (0, 1, 2), which lies outside the cell, over its neighbour."""
    poly = list(range(6))
    corners = _hexagon_with_a_reflex_corner()
    nodes = np.vstack([corners, [[1.0, -1.0, 0.0], [2.5, -0.5, 0.0], [2.5, 1.5, 0.0],
                                 [1.0, 2.0, 0.0], [-0.5, 1.5, 0.0], [-0.5, -0.5, 0.0]]])
    out, quads, parent = split_polygons(nodes, _share_every_edge(poly, 6))
    children = [frozenset(int(k) for k in row if k >= 0) for row in quads[parent == 0]]
    centre = nodes.shape[0]
    assert {0, 1, centre} in children and {1, 2, centre} in children
    assert {0, 1, 2} not in children
    _assert_tiles(out, quads, parent, 0, corners)


def test_a_free_cell_with_a_reflex_corner_stays_inside() -> None:
    corners = _hexagon_with_a_reflex_corner()
    out, quads, parent = split_polygons(corners, [tuple(range(6))])
    _assert_tiles(out, quads, parent, 0, corners)


def test_the_centre_moves_where_the_vertex_mean_does_not_see_every_edge() -> None:
    # an L whose vertex mean lies in the corner the thin arm's inner edge faces away from
    corners = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 0.4, 0.0], [0.4, 0.4, 0.0],
                        [0.4, 6.0, 0.0], [0.0, 6.0, 0.0]])
    mean = corners.mean(axis=0)
    assert mean[0] > 0.4 and mean[1] > 0.4  # outside the L
    centre = cell_centre(corners)
    assert 0.0 < centre[0] < 0.4 and 0.0 < centre[1] < 0.4
    poly = list(range(6))
    out, quads, parent = split_polygons(np.vstack([corners, np.full((6, 3), 9.0)]),
                                        _share_every_edge(poly, 6))
    np.testing.assert_allclose(out[12], centre)
    _assert_tiles(out, quads, parent, 0, corners)


def test_a_cell_no_point_sees_whole_raises() -> None:
    # an S: the inner edges of its two bays face opposite ways
    corners = np.array([[0, 0, 0], [3, 0, 0], [3, 1, 0], [1, 1, 0], [1, 2, 0], [3, 2, 0],
                        [3, 5, 0], [2, 5, 0], [2, 3, 0], [0, 3, 0]], dtype=np.float64)
    with pytest.raises(ValueError, match="star-shaped"):
        split_polygons(corners, [tuple(range(10))])


def test_a_concave_input_quad_is_split_through_its_reflex_corner() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.6, 0.6, 0.0], [0.0, 2.0, 0.0]])
    out, quads, parent = split_polygons(nodes, [(0, 1, 2, 3)])
    assert quads.tolist() == [[2, 3, 0, -1], [0, 1, 2, -1]]
    _assert_tiles(out, quads, parent, 0, nodes)


def test_a_quad_that_crosses_itself_raises() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="crosses itself"):
        split_polygons(nodes, [(0, 1, 2, 3)])


def test_every_rib_and_tip_cell_of_the_kernel_mesh_passes_through_as_one_triangle() -> None:
    """Kernel 0.9.3 on fills rib and tip cells with triangles itself, so the default
    blade's mesh has no polygon left to split: each cell is its own one child."""
    from tidalshell.geometry import KernelShellGeometry, kernel_blade_from_params
    from tidalshell.params import ModelParams

    part = KernelShellGeometry(kernel_blade_from_params(ModelParams())).shell_mesh(
        element_size=0.05)
    _out, quads, parent = split_polygons(part.nodes, part.elements)
    cells = [e for e, s in enumerate(part.surface) if s in ("rib", "tip_closure")]
    assert len(cells) > 100
    assert all(len(part.elements[e]) == 3 for e in cells)
    for e in cells:
        assert np.count_nonzero(parent == e) == 1
        row = quads[int(np.nonzero(parent == e)[0][0])]
        assert row[3] == -1 and sorted(row[:3].tolist()) == sorted(part.elements[e])
