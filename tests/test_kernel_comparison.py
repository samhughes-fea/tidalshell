"""T4: Gmsh remeshes the kernel geometry; the kernel mesh stays the default."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tidalshell.app import create_builder
from tidalshell.factories import library_from_params
from tidalshell.geometry import kernel_blade_from_params
from tidalshell.geometry.comparison import _boundary_cycle, comparison_shell_mesh
from tidalshell.params import ModelParams

H = 1.0


def _coarse() -> ModelParams:
    mesh = replace(ModelParams().mesh, chord_element_size=H, span_element_size=H)
    return replace(ModelParams(), mesh=mesh)


def test_the_default_path_is_still_the_kernel_mesh() -> None:
    builder = create_builder()
    assert builder.kernel_mesh is True
    params = _coarse()
    model = create_builder(workers=1).build(params)
    part = comparison_shell_mesh(kernel_blade_from_params(params, model.library), element_size=H)
    # same stations (forced stations included), a different discretisation
    assert np.allclose(model.mesh.stations, part.stations)
    assert model.mesh.n_elements != len(part.elements)
    assert model.networks == []


def test_the_comparison_mesh_follows_the_kernel_geometry() -> None:
    params = _coarse()
    blade = kernel_blade_from_params(params, library_from_params(params))
    part = comparison_shell_mesh(blade, element_size=H)
    assert {"skin", "web", "rib", "tip_closure"} <= set(part.surface)
    stations = np.asarray(part.stations)
    assert np.any(np.isclose(stations, 0.8)) and np.any(np.isclose(stations, 6.0))
    assert np.any(np.isclose(stations, params.blade.span))
    # a mesh station near mid-span (defining stations are no longer all mesh stations)
    z_mid = float(stations[np.argmin(np.abs(stations - 4.0))])
    graph = blade.section_at(z_mid).shell_graph()
    for edge in graph.partition_edges():
        dist = np.linalg.norm(part.nodes - np.asarray(edge.point, dtype=np.float64), axis=1).min()
        assert dist < 1e-6
    assert any("spar_cap" in name for name in part.partition)
    model = create_builder(workers=1, kernel_mesh=False).build(params)
    assert model.networks == []
    caps = [p for p in model.properties.properties if p.feature.startswith("cap_")]
    assert caps and all(p.offset > 0.0 for p in caps)
    assert model.mesh.tags["tip_elements"].size > 0
    assert model.mesh.tags["rib_elements"].size > 0


def test_the_rib_boundary_is_the_wall_edge_cycle() -> None:
    """A node a fraction of a micrometre off the wall edge is not the boundary."""
    ring = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    nodes = np.vstack([ring, ring + np.array([1e-7, 0.0, 0.0])])
    edges = {(0, 1), (1, 2), (2, 3), (0, 3)}
    loop = _boundary_cycle(nodes, edges, 1.0, ring)
    assert loop is not None and set(loop) == {0, 1, 2, 3}
