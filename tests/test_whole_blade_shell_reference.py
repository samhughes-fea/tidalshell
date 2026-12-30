"""benchmarks/beam_vs_shell/whole_blade/shell_reference.py: curved edges, nodes on the laminates'
mid-planes and each laminate's own shear correction, on round tubes and on the synthetic blade of
test_beam_vs_shell_whole_blade.py."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmarks.beam_vs_shell.whole_blade import compare, run, shell, shell_reference
from benchmarks.beam_vs_shell.whole_blade.shell_reference import ShellOptions
from tests.test_beam_vs_shell_whole_blade import blade, model  # noqa: F401  (fixtures)

RADIUS, WALL = 0.5, 0.02


def _tube(around: int = 48) -> Any:
    """A round tube of quads, its nodes on the outer face and the laminate offset inwards."""
    pytest.importorskip("shell_fem")
    from laminate_constitutive_model import FSDTModel, Laminate, create_default_library
    from shell_fem import FEAMesh

    glass = create_default_library().get("E-glass/epoxy")
    laminate = Laminate.from_angles(glass, [0.0, 90.0, 0.0], WALL / 3, offset=-WALL / 2)
    mesh = FEAMesh()
    turn = 2 * np.pi * np.arange(around) / around
    for k in range(3):
        for j, a in enumerate(turn):
            mesh.add_node(1 + k * around + j, (RADIUS * np.cos(a), RADIUS * np.sin(a), 0.1 * k))
    for k in range(2):
        for j in range(around):
            a, b = 1 + k * around + j, 1 + k * around + (j + 1) % around
            mesh.add_element(1 + k * around + j, [a, b, b + around, a + around], laminate,
                             FSDTModel(), material_axis=(0.0, 0.0, 1.0))
    return mesh


def test_the_plain_shell_keeps_its_name_and_settings():
    for order, name in ((1, "shell"), (2, "shell_quadratic")):
        plain = ShellOptions(order)
        assert plain.label == name and plain.record() == {"element_order": order}
    every = ShellOptions(2, curved=True, mid_plane=True, shear="laminate")
    assert every.label == "shell_quadratic+curved+mid-plane+laminate-shear"
    assert every.record() == {"element_order": 2, "curved_edges": True,
                              "nodes": "laminate mid-planes", "shear_factor": "laminate"}
    with pytest.raises(ValueError, match="quadratic"):
        ShellOptions(1, curved=True)
    with pytest.raises(ValueError, match="shear"):
        ShellOptions(shear="own")


def test_a_tubes_nodes_move_to_the_middle_of_its_wall():
    """Half the wall inwards at every node, less the little that a flat facet's normal differs."""
    mesh = _tube()
    moves, report = shell_reference.mid_plane_moves(mesh)
    for i in mesh.node_ids:
        x = mesh.node_coordinates(i)[:2]
        np.testing.assert_allclose(moves[i], -x / RADIUS * WALL / 2, rtol=0.01, atol=1e-6)
    assert report["nodes_kept"] == 0 and report["offset_left"] < 0.01
    moved = shell_reference._rebuilt(mesh, moves, "5/6")
    for before, after in zip(mesh.elements, moved.elements, strict=True):
        assert type(after) is type(before)
        assert abs(after.laminate.offset) < 0.01 * WALL
        # the material did not move: the wall's middle, in space, is where it was
        middle = [np.asarray(e.centroid) + e.laminate.offset * np.asarray(e.frame[2])
                  for e in (before, after)]
        np.testing.assert_allclose(*middle, atol=1e-4 * RADIUS)


def test_a_node_stays_where_its_move_would_spoil_an_element():
    """A sharp wedge thinner than its walls: the nodes at its tip cannot move to mid-wall."""
    pytest.importorskip("shell_fem")
    from laminate_constitutive_model import FSDTModel, Laminate, create_default_library
    from shell_fem import FEAMesh

    glass = create_default_library().get("E-glass/epoxy")
    laminate = Laminate.from_angles(glass, [0.0], 0.02, offset=-0.01)
    mesh, at = FEAMesh(), [(0.0, 0.05), (0.96, 0.002), (0.965, 0.0), (0.96, -0.002), (0.0, -0.05)]
    for k in range(2):
        for j, (x, y) in enumerate(at):
            mesh.add_node(1 + 5 * k + j, (x, y, 0.1 * k))
    for j in range(4):
        mesh.add_element(j + 1, [1 + j, 6 + j, 7 + j, 2 + j], laminate, FSDTModel(),
                         material_axis=(0.0, 0.0, 1.0))
    moves, report = shell_reference.mid_plane_moves(mesh)
    assert not moves[3].any() and report["nodes_kept"] >= 2
    assert abs(np.linalg.norm(moves[1]) - 0.01) < 1e-3


def _box_with_a_web(high: int) -> tuple[Any, list[int]]:
    """A box beam's skins, thick and drawn on their outer faces, joined by a thin web of ``high``
    elements on its own middle; and the web's nodes at both ends, foot to foot."""
    pytest.importorskip("shell_fem")
    from laminate_constitutive_model import FSDTModel, Laminate, create_default_library
    from shell_fem import FEAMesh

    glass = create_default_library().get("E-glass/epoxy")
    skin = Laminate.from_angles(glass, [0.0, 0.0], 0.02, offset=0.02)
    web = Laminate.from_angles(glass, [0.0], 0.005)
    mesh, across = FEAMesh(), [-0.2, 0.0, 0.2]
    at = [(y, 0.1) for y in across] + [(y, -0.1) for y in across]
    at += [(0.0, 0.1 - 0.2 * k / high) for k in range(1, high)]
    n = len(at)
    for k in range(2):
        for j, (y, z) in enumerate(at):
            mesh.add_node(1 + n * k + j, (y, z, 0.1 * k))
    chain = [1, *range(6, n), 4]
    walls = [(0, 1, skin), (1, 2, skin), (4, 3, skin), (5, 4, skin)]
    walls += [(a, b, web) for a, b in pairwise(chain)]
    for number, (a, b, laminate) in enumerate(walls, start=1):
        mesh.add_element(number, [1 + a, 1 + b, 1 + n + b, 1 + n + a], laminate, FSDTModel(),
                         material_axis=(0.0, 0.0, 1.0))
    return mesh, [[1 + n * k + j for j in chain] for k in range(2)]


@pytest.mark.parametrize("high", [4, 10, 25])
def test_a_webs_nodes_follow_its_feet_on_any_mesh(high):
    """The feet move 20 mm to the skins' middles, more than half of a small element's height: every
    node of the web gives way in proportion, so no foot is left on the outer face."""
    mesh, ends = _box_with_a_web(high)
    own = {i for end in ends for i in end[1:-1]}
    moves, report = shell_reference.mid_plane_moves(mesh, own)
    web = ends[0]
    height = np.array([mesh.node_coordinates(i)[1] for i in web])
    signs = {np.sign(moves[web[0]][1]), np.sign(moves[web[-1]][1])}
    assert signs == {-1.0, 1.0}
    np.testing.assert_allclose([moves[i][1] for i in web], -0.2 * height, atol=1e-12)
    np.testing.assert_allclose([moves[i][0] for i in web], 0.0, atol=1e-12)
    assert report["nodes_kept"] == 0 and report["offset_left"] < 1e-9


def test_only_webs_follow_their_feet(model):  # noqa: F811
    """This blade's skin panels are drawn on their middles, as its webs are. They stay: only a
    web's own nodes follow its feet."""
    own = shell_reference.web_nodes(model.shell)
    moves, _ = shell_reference.mid_plane_moves(model.mesh, own)
    skins = {i for e in model.mesh.elements for i in e.node_ids if abs(e.laminate.offset) > 1e-9}
    moved = {i for i, move in moves.items() if move.any()}
    assert skins & moved and moved <= own | skins


def test_the_shear_option_changes_the_kinematics_alone():
    mesh = _tube()
    still = {i: np.zeros(2) for i in mesh.node_ids}
    got = shell_reference._rebuilt(mesh, still, "laminate")
    assert {e.kinematics.shear_correction for e in got.elements} == {"equilibrium"}
    assert {e.kinematics.shear_correction for e in mesh.elements} == {5 / 6}
    assert all(a.laminate is b.laminate for a, b in zip(mesh.elements, got.elements, strict=True))


def test_the_smallest_scaled_jacobian():
    square = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                       (0.5, 0, 0), (1, 0.5, 0), (0.5, 1, 0), (0, 0.5, 0)], dtype=float)
    quad, triangle = tuple(range(8)), (0, 1, 3, 4, 8, 7)
    nodes = np.vstack([square, [(0.5, 0.5, 0.0)]])
    np.testing.assert_allclose(
        shell_reference.scaled_jacobians(nodes, [quad, triangle]), 1.0)
    nodes[4, 0] = 0.95  # the bottom edge doubles back on itself
    assert shell_reference.scaled_jacobians(nodes, [quad])[0] < 0.0
    middle = np.array([(0.5, 0, 0), (1, 0.5, 0), (0.5, 1, 0), (0, 0.5, 0), (0.5, 0.5, 0)])
    assert shell_reference._unfold(nodes, [quad], middle, 4) == {0}
    np.testing.assert_allclose(nodes[4], (0.5, 0.0, 0.0))


def test_curved_edges_lie_on_the_blade_and_a_stray_node_is_put_back(
        model, blade, monkeypatch):  # noqa: F811
    import implicit_geometry_kernel.mesh as kernel

    curved = kernel.quadratic_shell_mesh(model.shell, blade.geometry)
    middle, report = shell_reference.curved_middles(model, blade)
    assert report == {"edges_put_back": 0, "elements_straight": 0}
    first = curved.n_linear
    for k, (a, b) in enumerate(curved.mid_edge):
        np.testing.assert_array_equal(middle[min(a, b) + 1, max(a, b) + 1],
                                      curved.nodes[first + k])
    a, b = curved.mid_edge[0]
    nodes = np.array(curved.nodes)
    nodes[first] += 10.0
    monkeypatch.setattr(kernel, "quadratic_shell_mesh",
                        lambda mesh, geo: replace(curved, nodes=nodes))
    middle, report = shell_reference.curved_middles(model, blade)
    assert report["edges_put_back"] == 1
    np.testing.assert_allclose(middle[min(a, b) + 1, max(a, b) + 1], (nodes[a] + nodes[b]) / 2)


def test_every_option_together_on_a_whole_blade(model, blade, tmp_path):  # noqa: F811
    """Monolithic walls of 12 mm: the options change little here, and in the known direction. The
    offset skin on straight edges is a little too soft in torsion, so the twist falls."""
    assert shell_reference.refine(model, blade, ShellOptions(2)) is model
    plain = shell.solve(model, 4, 2)
    options = ShellOptions(2, curved=True, mid_plane=True, shear="laminate")
    refined = shell_reference.refine(model, blade, options)
    got = shell.solve(refined, 4, 2)
    assert float(got["drilling_factor"]) == float(plain["drilling_factor"]) == 1e-3
    assert got["nodes_kept"] == 0 and got["offset_left"] < 0.2 and "nodes_kept" not in plain
    moved = np.linalg.norm(got["nodes"] - plain["nodes"], axis=1)
    assert 0.0 < moved.max() < 1.5 * 0.006 + 1e-9
    assert 0.998 < got["mass"] / plain["mass"] < 1.0
    twist = compare.deflection_ratios(plain, got, "mZ", (0.95,))[0]
    assert 0.96 < twist < 1.0
    for case in ("gX", "gY", "qX", "qY"):
        assert compare.deflection_ratios(plain, got, case, (0.95,))[0] == pytest.approx(1, abs=0.02)
    shell.write_vtu(refined, got, tmp_path / "refined.vtu")


def test_a_result_names_tidalshells_commit_but_its_file_does_not(tmp_path, monkeypatch):
    def solve(path: Path) -> dict[str, np.ndarray]:
        return {"mass": np.array(1.0)}

    monkeypatch.setattr(run, "tidalshell_commit", lambda: "abc")
    first = run.stored(tmp_path, "shell", {"a": 1}, solve)
    assert str(compare.load(first)["tidalshell_commit"]) == "abc"
    monkeypatch.setattr(run, "tidalshell_commit", lambda: "def")
    assert run.stored(tmp_path, "shell", {"a": 1}, solve) == first
    assert str(compare.load(first)["tidalshell_commit"]) == "abc"  # what it was solved with


def test_a_run_prints_what_the_options_left_as_it_was(
        model, blade, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(run, "revisions", lambda _: {})
    monkeypatch.setattr(run, "tidalshell_commit", lambda: "abc")
    monkeypatch.setattr(shell, "build", lambda *_: model)
    monkeypatch.setattr(shell, "solve", lambda model, *_: {
        name: np.array(value) for name, value in model.report.items()})
    monkeypatch.setattr(shell, "write_vtu", lambda *_: None)
    run.run_blade(blade, tmp_path, (), shells=(ShellOptions(), ShellOptions(mid_plane=True)))
    lines = [line for line in capsys.readouterr().out.splitlines() if "nodes_kept" in line]
    assert len(lines) == 1 and "nodes_kept 0, offset_left 0." in lines[0]


def test_curved_edges_are_refused_without_quadratic_elements(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["any.yaml", "--out", str(tmp_path), "--curved-edges"])
    assert "--shell-order 2" in capsys.readouterr().err
