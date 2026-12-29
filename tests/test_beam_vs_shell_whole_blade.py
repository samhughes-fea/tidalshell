"""benchmarks/beam_vs_shell/whole_blade: beams against a shell of a whole windIO blade, on a
synthetic one (the box-spar blade of test_windio_kernel_reader.py, tapered, with thicker walls).

With that blade's 2.8 mm skin the nose and the tail turn against the box under a torque, so the
section has no one twist to compare with a beam's; 8 mm walls keep their shape."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from benchmarks.beam_vs_shell.whole_blade import beam, checks, compare, run, shell
from benchmarks.beam_vs_shell.whole_blade.blade import (
    CASES,
    LINE_CASES,
    LINE_LOAD,
    Blade,
    windio_file,
)
from tests.test_windio_kernel_reader import _doc

LENGTH = 10.0
OPTIONS = [beam.BeamOptions(junctions, distortion, elements=10, walls_around=40)
           for junctions in (False, True) for distortion in (False, True)]


@pytest.fixture(scope="module")
def blade(tmp_path_factory: pytest.TempPathFactory) -> Blade:
    doc = _doc()
    outer = doc["components"]["blade"]["outer_shape"]  # type: ignore[index]
    outer["chord"]["values"] = [1.5, 0.9]
    outer["section_offset_y"]["values"] = [0.75, 0.45]
    for layer in doc["components"]["blade"]["structure"]["layers"]:  # type: ignore[index]
        if "skin" in layer["name"]:
            layer["thickness"]["values"] = [0.008, 0.008]
    path = tmp_path_factory.mktemp("whole_blade") / "synthetic.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return Blade.find(path)


@pytest.fixture(scope="module")
def model(blade: Blade) -> shell.ShellModel:
    pytest.importorskip("shell_fem")
    return shell.build(blade, 0.5)


@pytest.fixture(scope="module")
def shell_results(model: shell.ShellModel) -> dict[str, np.ndarray]:
    return shell.solve(model, 4)


def _stored(path: Path, results: dict[str, np.ndarray], **settings: object) -> Path:
    np.savez(path, settings=np.array(json.dumps({"windio_sha256": "a", **settings})), **results)
    return path


def test_a_blade_is_a_file_or_a_catalogue_key(tmp_path, monkeypatch):
    path = tmp_path / "some.yaml"
    path.write_text("{}", encoding="utf-8")
    assert windio_file(path) == ("some", path.resolve())
    (tmp_path / "catalogue.yaml").write_text(yaml.safe_dump({"blades": {
        "one": {"folder": "one", "inputs": [{"format": "other", "file": "x"},
                                            {"format": "windio", "file": "one.yaml"}]},
        "none": {"folder": "none", "inputs": []}}}), encoding="utf-8")
    monkeypatch.setenv("PRIVATE_DATA_DIR", str(tmp_path))
    assert windio_file("one") == ("one", (tmp_path / "one" / "one.yaml").resolve())
    with pytest.raises(ValueError, match="no windIO file"):
        windio_file("none")
    with pytest.raises(KeyError, match="neither"):
        windio_file("two")


def test_results_are_refused_inside_the_repository():
    with pytest.raises(ValueError, match="outside"):
        run.main(["any.yaml", "--out", str(Path(run.__file__).parent / "out")])


def test_a_stored_result_is_reused_until_a_setting_changes(tmp_path):
    calls = []

    def solve(path: Path) -> dict[str, np.ndarray]:
        calls.append(path)
        return {"mass": np.array(1.0)}

    first = run.stored(tmp_path, "beam", {"elements": 40}, solve)
    assert run.stored(tmp_path, "beam", {"elements": 40}, solve) == first and len(calls) == 1
    assert compare.load(first)["settings"] == {"elements": 40}
    assert run.stored(tmp_path, "beam", {"elements": 20}, solve) != first and len(calls) == 2
    run.stored(tmp_path, "beam", {"elements": 40}, solve, fresh=True)
    assert len(calls) == 3
    changed = {"packages": {"1d-fem": "abc" + run.CHANGED}}
    run.stored(tmp_path, "beam", changed, solve)
    run.stored(tmp_path, "beam", changed, solve)
    assert len(calls) == 5
    assert sorted(tmp_path.glob("*.partial.npz")) == []


@pytest.mark.parametrize("refusal", [NotImplementedError, ValueError, RuntimeError])
def test_every_combination_is_run_and_a_refused_beam_is_named(
        tmp_path, monkeypatch, capsys, refusal):
    """A beam that a package refuses, or whose solve fails, does not lose the others."""
    path = tmp_path / "any.yaml"
    path.write_text("{}", encoding="utf-8")
    z = np.linspace(0.0, 1.0, 5)
    motion = np.outer(z, np.ones(6))
    results = {"z": z, "mass": np.array(2.0), "mass_centre_z": np.array(0.25),
               "frequencies_hz": np.array([1.0]),
               **{f"motion_{c}": motion for c in (*CASES, "mode_01")}}

    def beam_solve(blade: Blade, options: beam.BeamOptions, modes: int) -> dict[str, np.ndarray]:
        if options.junctions and options.distortion:
            raise refusal("no such section")
        return {**results, "mass": np.array(4.0)}

    monkeypatch.setattr(run, "revisions", lambda packages: dict.fromkeys(packages, "abc"))
    monkeypatch.setattr(run.shell, "solve", lambda model, modes, order: results)
    monkeypatch.setattr(run.shell, "write_vtu", lambda model, results, path: None)
    monkeypatch.setattr(run.beam, "solve", beam_solve)
    check = {checks.KEY: np.array(json.dumps({"treatment": "pinch", "table": []}))}
    monkeypatch.setattr(run.checks, "record", lambda blade, shell: check)
    monkeypatch.setattr(run.shell, "build", lambda blade, size: SimpleNamespace(shell=None))
    out = tmp_path / "out"
    command = [str(path), "--out", str(out), "--distortion", "both"]
    assert run.main(command) == 0
    assert run.main([*command, "--junctions", "both"]) == 1
    text = capsys.readouterr().out
    assert "beam junctions+distortion: not solved, no such section" in text
    assert text.index("trailing edge: 'pinch'") < text.index("solved in")  # before the first solve
    assert all(checks.recorded(compare.load(p)) == "pinch" for p in (out / "any").glob("*.npz"))
    assert "centre of mass from the root, m: shell 0.250, plain 0.250" in text
    assert "shell 2, plain 4, junctions 4, distortion 4" in text
    assert len(list((out / "any").glob("beam_*.npz"))) == 3
    assert len(list((out / "any").glob("shell_*.npz"))) == 1
    assert run.main([str(path), "--out", str(out), "--shell-order", "both"]) == 0
    assert "against the shell with quadratic elements" in capsys.readouterr().out
    orders = sorted(compare.load(p)["settings"]["element_order"]
                    for p in (out / "any").glob("shell_*.npz"))
    assert orders == [1, 2]


def test_a_change_to_tidalshells_own_code_makes_a_new_result(monkeypatch):
    """The blade reader is not one of the packages whose commits are recorded."""
    before = {model: run.source_digest(model) for model in ("shell", "beam")}
    assert run.source_digest("shell") == before["shell"] != before["beam"]
    read, changed = Path.read_bytes, ["layers.py"]
    monkeypatch.setattr(Path, "read_bytes",
                        lambda p: read(p) + (b"# changed" if p.name in changed else b""))
    assert all(run.source_digest(model) != was for model, was in before.items())
    changed[0] = "beam.py"  # a change to the beam leaves a stored shell as it is
    assert run.source_digest("shell") == before["shell"]
    assert run.source_digest("beam") != before["beam"]


def test_modes_are_paired_by_shape_and_other_blades_are_refused(tmp_path):
    z = np.linspace(0.0, 1.0, 21)

    def modes(*order: int) -> dict[str, np.ndarray]:
        out = {"z": z, "mass": np.array(1.0), "frequencies_hz": 1.0 + np.array(order, dtype=float)}
        for k, axis in enumerate(order):
            out[f"motion_mode_{k + 1:02d}"] = np.zeros((z.size, 6))
            out[f"motion_mode_{k + 1:02d}"][:, axis] = z**2
        return out | {f"motion_{c}": np.outer(z, np.ones(6)) for c in CASES}

    pairs = compare.mode_pairs(modes(0, 1), modes(1, 0, 2))
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (1, 0)]
    assert [m for *_, m in pairs] == pytest.approx([1.0, 1.0])
    a = _stored(tmp_path / "a.npz", modes(0, 1))
    b = _stored(tmp_path / "b.npz", modes(1, 0), junctions=True, distortion=False)
    alone = "modes with no shell mode of the same shape, Hz"
    assert f"junctions: {alone}: none" in compare.report(a, [b])
    extra = _stored(tmp_path / "extra.npz", modes(1, 0, 2), junctions=False, distortion=True)
    assert f"distortion: {alone}: 3.0000" in compare.report(a, [extra])
    c = _stored(tmp_path / "c.npz", modes(1, 0), windio_sha256="other")
    with pytest.raises(ValueError, match="another blade file"):
        compare.report(a, [c])
    closed = {way: {checks.KEY: np.array(json.dumps({"treatment": way, "table": []}))}
              for way in ("pinch", "medial")}
    d = _stored(tmp_path / "d.npz", modes(0, 1) | closed["pinch"])
    e = _stored(tmp_path / "e.npz", modes(1, 0) | closed["medial"], junctions=False,
                distortion=False)
    with pytest.raises(ValueError, match=r"'pinch'.*'medial'"):
        compare.report(d, [e])
    assert "plain" in compare.report(a, [e])  # a result from before the check is let through


def test_the_trailing_edge_check_of_a_pinched_blade(blade, model):
    """No closing member in either model, whatever the outline asks for."""
    check = checks.record(blade, model.shell)
    data = json.loads(str(check[checks.KEY]))
    assert data["treatment"] == "pinch" and [r["span"] for r in data["table"]] == list(checks.CUTS)
    assert all(r["section"] == r["shell"] == [] for r in data["table"])
    assert "none / none" in checks.text(check)
    unbuilt = checks.trailing_edge_table(blade, cuts=(0.5,))
    assert unbuilt[0]["shell"] is None


def test_the_trailing_edge_check_finds_the_closing_members():
    """A blunt blade whose closing wall gives way to a bond part way along."""
    from implicit_geometry_kernel import Airfoil, BladeGeometry, Station
    from implicit_geometry_kernel.mesh import column_shell_mesh

    foil = Airfoil.naca4("2436", closed_te=False)
    geometry = BladeGeometry(
        [Station(z, c, foil, pitch_axis=0.3) for z, c in ((0.0, 0.2), (0.15, 0.15), (0.3, 0.1))],
        "0A-LC-0R", 0.001, pitch_axis=0.3, n_airfoil_points=35, trailing_edge="medial",
        trailing_edge_ply_thickness=0.00025)
    skin = SimpleNamespace(
        geometry=geometry, length=0.3,
        layers_for=lambda: lambda cut: SimpleNamespace(
            layer_thicknesses=[(0.0006, 0.0004)] * len(cut.mid_surface().segments)))
    mesh = column_shell_mesh(geometry, h=0.02, zs=np.linspace(0.0, 0.3, 19), counts="span")
    table = checks.trailing_edge_table(skin, mesh, cuts=(0.1, 0.9))
    closing, bond = checks.MEMBERS
    assert [r["asks_for"] for r in table] == ["closing wall", "bond"]
    assert [r["shell"] for r in table] == [[closing], [bond]]
    # the sections a beam is built from are the kernel's skin and web mid-surfaces: neither member
    assert [r["section"] for r in table] == [[], []]
    assert "none / bond" in checks.text(checks.record(skin, mesh))
    assert checks.treatment(geometry) == "medial"


def test_a_section_moving_as_a_rigid_body_gives_its_motion_back():
    r = np.array([[1.0, 0.2], [-0.5, 0.4], [-0.8, -0.3], [0.6, -0.5]])
    ring = shell.Ring(0.0, np.arange(4), np.full(4, 0.25), r, np.zeros((4, 2)))
    t, w = np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3])  # kernel x, y, z
    u = t + np.cross(w, np.column_stack([r, np.zeros(4)]))
    # B is (y, x, z), a reflection: rotations change sign
    np.testing.assert_allclose(shell.section_motion(ring, u), [2, 1, 3, -0.2, -0.1, -0.3])


def test_the_shell_carries_the_line_loads_about_the_reference_axis(model):
    nodes, total = np.asarray(model.shell.nodes), LINE_LOAD * LENGTH / 2
    for name, component in LINE_CASES.items():
        load, moment = np.zeros(2), 0.0
        for ring, share in zip(model.rings, shell.station_shares(
                np.array([r.z for r in model.rings]), name, LENGTH), strict=True):
            f = shell.section_loads(ring, share)
            load += f.sum(axis=0)
            moment += float(np.sum(ring.r[:, 0] * f[:, 1] - ring.r[:, 1] * f[:, 0]))
        expected = {0: (0.0, total, 0.0), 1: (total, 0.0, 0.0), 5: (0.0, 0.0, -total)}[component]
        np.testing.assert_allclose((*load, moment), expected, atol=1e-8 * total)
    assert model.rings[-1].z == pytest.approx(nodes[:, 2].max())


def test_quadratic_elements_keep_the_mesh_and_soften_it_a_little(model, shell_results):
    """The same corner nodes, mass and loads; linear elements are the stiffer in bending."""
    got = shell.solve(model, 4, order=2)
    np.testing.assert_array_equal(got["nodes"], shell_results["nodes"])
    for name in ("mass", "mass_centre_z"):
        assert got[name] == pytest.approx(shell_results[name], rel=1e-12)
    assert np.isfinite(got["u_qX"]).all()
    ratio = got["frequencies_hz"][:2] / shell_results["frequencies_hz"][:2]
    assert np.all((ratio > 0.97) & (ratio < 1.0)), ratio
    for case in CASES:
        tip = compare.deflection_ratios(shell_results, got, case, (0.95,))[0]
        assert (0.97 if case == "mZ" else 1.0) < tip < 1.06, (case, tip)
    with pytest.raises(ValueError, match="order"):
        shell.solve(model, 4, order=3)


def test_the_shell_is_stored_as_arrays_and_as_a_mesh_file(model, shell_results, tmp_path):
    from implicit_geometry_kernel.mesh import read_vtu_arrays

    path = tmp_path / "shell.vtu"
    shell.write_vtu(model, shell_results, path)
    fields = read_vtu_arrays(path)
    for name in (*CASES, "mode_04"):
        got = np.asarray(fields[name]).reshape(-1, 3)
        np.testing.assert_allclose(got, np.nan_to_num(shell_results[f"u_{name}"]))


def test_beam_nodes_meet_the_web_ends_and_shorten_where_no_web_is():
    """Equal elements, a node at each web end, and beyond the webs no element longer than half
    the chord; a web end close to a node moves it, and a blade without webs keeps equal ones."""
    def chord(z: float) -> float:
        return 2.0 - 0.01 * z

    z = beam.span_nodes(0.0, 100.0, 10, np.array([0.0, 20.5, 93.0]), chord)
    assert {20.5, 93.0} <= set(z) and 20.0 not in z and 90.0 in z
    inboard, outboard = z[z <= 20.5], z[z >= 93.0]
    assert np.all(np.diff(inboard) <= 0.5 * chord(0.0) + 1e-9)
    assert np.all(np.diff(outboard) <= 0.5 * np.array([chord(a) for a in outboard[:-1]]) + 1e-9)
    between = z[(z >= 20.5) & (z <= 93.0)]
    assert np.allclose(np.diff(between)[1:-1], 10.0) and np.all(np.diff(z) > 0.0)
    assert np.allclose(beam.span_nodes(0.0, 100.0, 10, np.array([]), chord),
                       np.linspace(0.0, 100.0, 11))


def test_beam_nodes_meet_the_ply_drops_that_count():
    """A node at each ply drop that changes its wall by a tenth or more: drops close together
    share one, a node close by moves there, a web end stays, and a small drop adds nothing."""
    def chord(z: float) -> float:
        return 100.0

    webs = np.array([0.0, 100.0])
    plain = beam.span_nodes(0.0, 100.0, 10, webs, chord)
    drops = np.array([[34.0, 0.5], [35.0, 0.5], [50.5, 0.2], [77.0, 0.05], [100.0, 1.0]])
    z = beam.span_nodes(0.0, 100.0, 10, webs, chord, drops)

    def has(nodes: np.ndarray, at: float) -> bool:
        return bool(np.any(np.isclose(nodes, at)))

    assert has(z, 34.5) and not has(z, 34.0) and not has(z, 35.0)  # one node for the two
    assert has(z, 50.5) and not has(z, 50.0)                       # the node nearby moved
    assert not has(z, 77.0) and z.size == plain.size + 1 and np.all(np.diff(z) > 0.0)
    held = beam.span_nodes(0.0, 100.0, 10, np.array([0.0, 50.0, 100.0]), chord,
                           np.array([[50.5, 0.2]]))
    assert has(held, 50.0) and not has(held, 50.5)                 # a web end stands for it
    assert np.array_equal(beam.span_nodes(0.0, 100.0, 10, webs, chord, np.empty((0, 2))), plain)


def test_ply_drops_are_the_steps_of_a_layer_with_their_share_of_the_wall(blade):
    """A layer whose thickness table steps from three plies to two drops a third of its own
    stiffness there; on a wall that another layer shares, less; layers start and stop at their
    ends with the whole of what they carry."""
    from dataclasses import replace
    from types import SimpleNamespace

    from implicit_geometry_kernel.structure.laws import TableLaw

    extents = blade.layers.whole_plies.extents
    first = next(e for e in extents if e.z_range is not None)
    a, b = first.z_range
    middle = 0.5 * (a + b)
    stepped = replace(first, thickness=TableLaw(z=[a, middle, middle + 1e-9, b],
                                                 values=[0.003, 0.003, 0.002, 0.002]))
    other = replace(first, name=first.name + "#other", thickness=0.001)

    def drops(*layers):
        stub = SimpleNamespace(book=blade.book,
                               layers=SimpleNamespace(whole_plies=SimpleNamespace(extents=layers)))
        return {round(float(z), 6): float(share) for z, share in beam.ply_drops(stub)}

    alone = drops(stepped)
    assert alone[round(middle, 6)] == pytest.approx(1.0 / 3.0)
    assert alone[round(a, 6)] == pytest.approx(1.0) and alone[round(b, 6)] == pytest.approx(1.0)
    assert drops(stepped, other)[round(middle, 6)] == pytest.approx(0.25)
    assert set(drops(other)) == {round(a, 6), round(b, 6)}


@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: o.label)
def test_beams_follow_the_shell(blade, shell_results, options):
    """Mass and its centre, deflection and the first modes of each beam: one geometry, layup and
    loading."""
    pytest.importorskip("onedfem")
    got = beam.solve(blade, options, 4)
    twist = got["motion_mZ"][:, 5]
    assert np.allclose(got["turn_mZ"], twist, rtol=0.0 if not options.distortion else 0.05,
                       atol=1e-12 * np.abs(twist).max() if not options.distortion
                       else 0.05 * np.abs(twist).max())
    ratio = {"mass": float(got["mass"] / shell_results["mass"]),
             "mass centre": float(got["mass_centre_z"] / shell_results["mass_centre_z"])}
    for case in CASES:
        ratio[case] = float(compare.deflection_ratios(shell_results, got, case, (0.95,))[0])
    for i, j, _ in compare.mode_pairs(shell_results, got)[:2]:
        ratio[f"mode {i + 1}"] = got["frequencies_hz"][j] / shell_results["frequencies_hz"][i]
    assert all(abs(r - 1.0) < 0.025 for r in ratio.values()), ratio
