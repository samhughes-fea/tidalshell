"""One result record for one blade and one load case.

shell-fem, Nastran, MYSTRAN, CalculiX and Gmsh write it. The test builds the
rows from the same result objects those solvers already return. It does not
run a solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tidalshell.composite.properties import ElementProperties
from tidalshell.mesh.shell import ShellMesh
from tidalshell.results.record import (
    SOLVER_GMSH,
    SOLVER_SHELL_FEM,
    BladeResult,
    ResultRecord,
    StationSummary,
    from_calculix,
    from_gmsh,
    from_mystran,
    from_nastran,
    from_shell_fem,
    mesh_identity,
)
from tidalshell.solvers.runner import CcxResult, SolverError, SolverResult
from tidalshell.solvers.shellfem import ShellFemCase, ShellFemRun


@dataclass
class _Params:
    name: str = "tidal_12m"


class _FemMesh:
    def __init__(self, xyz: np.ndarray) -> None:
        self._xyz = {i + 1: xyz[i] for i in range(len(xyz))}

    def node_coordinates(self, nid: int) -> np.ndarray:
        return self._xyz[int(nid)]


class _Blade:
    def __init__(self, xyz: np.ndarray) -> None:
        self.mesh = _FemMesh(xyz)


class _Kernel:
    def __init__(self, xyz: np.ndarray, stations: tuple[float, ...]) -> None:
        self.nodes = xyz
        self.elements = ((0, 1, 2, 3), (4, 5, 6, 7))
        self.stations = stations


class _Model:
    def __init__(self, mesh: ShellMesh, kernel: object | None) -> None:
        self.params = _Params()
        self.mesh = mesh
        self.kernel_shell = kernel
        n = mesh.n_elements
        self.properties = ElementProperties(
            np.ones(n, dtype=np.int32), np.zeros(n), np.ones(n), np.full(n, 2.0), (), ())


class _Op2:
    def __init__(self, subcase: int, nid: np.ndarray, translation: np.ndarray) -> None:
        data = np.zeros((1, len(nid), 6))
        data[0, :, :3] = translation

        class _Table:
            node_gridtype = np.column_stack([nid, np.ones(len(nid))])
            pass

        table = _Table()
        table.data = data  # type: ignore[attr-defined]
        self.displacements = {subcase: table}


class _Deck:
    """A stand-in for :class:`SolverResult` with an F06 and, for the static deck, an OP2."""

    def __init__(self, f06: Path, op2: _Op2 | None = None) -> None:
        self.f06 = f06
        self._op2 = op2

    def eigenfrequencies(self) -> list[float]:
        return SolverResult.eigenfrequencies(self)  # type: ignore[arg-type]

    def read_op2(self) -> _Op2:
        if self._op2 is None:
            raise AssertionError("this deck is the modal run")
        return self._op2


def _mesh() -> ShellMesh:
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
    ])
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    zeros = np.zeros(2, dtype=np.int32)
    return ShellMesh(
        xyz, quads, zeros, zeros, zeros, np.zeros(2, dtype=np.int8),
        np.array([0.0, 1.0]), np.array([0, 1, 2, 3], dtype=np.int32))


def _f06(path: Path, *, n_modes: int = 5) -> Path:
    rows = ["GRID POINT WEIGHT GENERATOR",
            "        1.2500000E+02       0.0000000E+00  0.0000000E+00  1.0000000E+00",
            "",
            "      R E A L   E I G E N V A L U E S"]
    cycles = (1.25, 2.5, 3.75, 4.0, 9.0)
    for i in range(n_modes):
        rows.append(f"      {i + 1}         {i + 1}   1.0   1.0   {cycles[i]}")
    rows.append("")
    path.write_text("\n".join(rows) + "\n", encoding="ascii")
    return path


def _op2() -> _Op2:
    nid = np.array([1, 2, 5, 9, 100])
    translation = np.array([
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 0.0, -2.0],
        [8.0, 8.0, 8.0],
        [9.0, 9.0, 9.0],
    ])
    return _Op2(3, nid, translation)


def test_mesh_identity_follows_the_mesh() -> None:
    mesh = _mesh()
    assert mesh_identity(mesh) == mesh_identity(mesh)
    moved = np.array(mesh.xyz, copy=True)
    moved[0, 0] += 1.0e-6
    other = ShellMesh(
        moved, mesh.quads, mesh.feature, mesh.branch, mesh.station, mesh.upper,
        mesh.stations, mesh.root_nodes)
    assert mesh_identity(other) != mesh_identity(mesh)


def test_shell_fem_records_the_static_production_solve() -> None:
    mesh = _mesh()
    kernel = _Kernel(mesh.xyz[:8], (0.0, 1.0))
    model = _Model(mesh, kernel)
    disp = {
        1: np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        2: np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        5: np.array([0.0, 0.0, -2.0, 0.0, 0.0, 0.0]),
        9: np.array([8.0, 8.0, 8.0, 0.0, 0.0, 0.0]),
    }
    run = ShellFemRun(_Blade(mesh.xyz), (ShellFemCase("GRAVITY", 3, disp),))
    result = from_shell_fem(model, run, "GRAVITY")  # type: ignore[arg-type]
    assert result.solver == SOLVER_SHELL_FEM
    assert result.mesh_id == mesh_identity(kernel)
    assert result.mesh_id != mesh_identity(mesh)
    assert result.mass == pytest.approx(4.0)
    assert result.frequencies is None
    assert [(s.z, s.displacement) for s in result.stations] == [
        (0.0, (2.0, 0.0, 0.0)), (1.0, (0.0, 0.0, -2.0))]
    with pytest.raises(SolverError, match="one 'TIP'"):
        from_shell_fem(model, run, "TIP")  # type: ignore[arg-type]


def test_mystran_and_nastran_share_the_record(tmp_path: Path) -> None:
    mesh = _mesh()
    model = _Model(mesh, None)
    f06 = _f06(tmp_path / "model.f06")
    static = _Deck(f06, _op2())
    modal = _Deck(f06)
    mystran = from_mystran(model, static, modal, "GRAVITY", 3)  # type: ignore[arg-type]
    nastran = from_nastran(model, static, modal, "GRAVITY", 3)  # type: ignore[arg-type]
    assert mystran.solver == "mystran" and nastran.solver == "nastran"
    assert mystran.frequencies == (1.25, 2.5, 3.75, 4.0)
    assert mystran.mass == pytest.approx(125.0)
    assert mystran.mesh_id == mesh_identity(mesh)
    assert mystran.stations[0].displacement == (2.0, 0.0, 0.0)
    assert mystran.stations[1].displacement == (0.0, 0.0, -2.0)
    assert all(s.flap is None for s in mystran.stations)
    book = ResultRecord("tidal_12m", "GRAVITY")
    book.write(mystran)
    book.write(nastran)
    with pytest.raises(ValueError, match="already written"):
        book.write(mystran)
    with pytest.raises(ValueError, match="load case"):
        book.write(BladeResult(
            "tidal_12m", "OTHER", "calculix", mystran.mesh_id, 1.0,
            (1.0, 2.0, 3.0, 4.0), mystran.stations))


def test_compliance_rows_replace_the_displacement_summary(tmp_path: Path) -> None:
    model = _Model(_mesh(), None)
    f06 = _f06(tmp_path / "model.f06")
    modal = _Deck(f06)
    static = _Deck(f06)
    rows = ({"z": 1.5, "flap": 1.1, "edge": 0.8}, {"z": 3.0, "flap": 0.9, "edge": 1.4})
    result = from_mystran(model, static, modal, "TIP", 1, rows)  # type: ignore[arg-type]
    assert [(s.z, s.flap, s.edge) for s in result.stations] == [
        (1.5, 1.1, 0.8), (3.0, 0.9, 1.4)]
    assert all(s.displacement is None for s in result.stations)
    with pytest.raises(SolverError, match="first four"):
        from_nastran(model, static, _Deck(_f06(tmp_path / "short.f06", n_modes=3)),
                     "TIP", 1, rows)  # type: ignore[arg-type]


def test_calculix_writes_mass_frequencies_and_printed_motion(tmp_path: Path) -> None:
    mesh = _mesh()
    model = _Model(mesh, None)
    printed = tmp_path / "printed.dat"
    printed.write_text(
        "\n".join([
            " total mass for set EALL and time  0.1000000E+01",
            "",
            "1.2500000E+02",
            "displacements (vx,vy,vz)",
            "1 1.0 0.0 0.0",
            "2 3.0 0.0 0.0",
            "",
            "E I G E N V A L U E   O U T P U T",
            "1 1 1 1.25 1",
            "2 2 2 2.50 1",
            "3 3 3 3.75 1",
            "4 4 4 4.00 1",
            "5 5 5 9.00 1",
            "P A R T I C I P A T I O N",
        ]) + "\n", encoding="ascii")
    result = from_calculix(model, CcxResult(printed, 0, True, printed), "GRAVITY")  # type: ignore[arg-type]
    assert result.mass == pytest.approx(125.0)
    assert result.frequencies == (1.25, 2.5, 3.75, 4.0)
    assert result.stations == (StationSummary(0.0, displacement=(2.0, 0.0, 0.0)),)
    quiet = tmp_path / "quiet.dat"
    quiet.write_text(printed.read_text().replace(
        "displacements (vx,vy,vz)\n1 1.0 0.0 0.0\n2 3.0 0.0 0.0\n", ""), encoding="ascii")
    bare = from_calculix(model, CcxResult(quiet, 0, True, quiet), "GRAVITY")  # type: ignore[arg-type]
    assert bare.stations == ()
    assert bare.frequencies == result.frequencies


def test_gmsh_records_the_mesh_it_built() -> None:
    mesh = _mesh()
    comparison = _Model(mesh, None)
    result = from_gmsh(comparison, "GRAVITY")  # type: ignore[arg-type]
    assert result.solver == SOLVER_GMSH
    assert result.mesh_id == mesh_identity(mesh)
    assert result.mass == pytest.approx(4.0)
    assert result.frequencies is None and result.stations == ()
    with pytest.raises(SolverError, match="comparison remesh"):
        from_gmsh(_Model(mesh, _Kernel(mesh.xyz, (0.0, 1.0))), "GRAVITY")  # type: ignore[arg-type]


def test_one_blade_and_one_load_case_round_trip(tmp_path: Path) -> None:
    mesh = _mesh()
    model = _Model(mesh, _Kernel(mesh.xyz[:8], (0.0, 1.0)))
    run = ShellFemRun(_Blade(mesh.xyz), (ShellFemCase(
        "GRAVITY", 3, {1: np.zeros(6), 5: np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])}),))
    book = ResultRecord("tidal_12m", "GRAVITY")
    book.write(from_shell_fem(model, run, "GRAVITY"))  # type: ignore[arg-type]
    book.write(from_gmsh(_Model(mesh, None), "GRAVITY"))  # type: ignore[arg-type]
    assert book.production.solver == SOLVER_SHELL_FEM
    restored = ResultRecord.load(book.dump(tmp_path / "results.json"))
    assert restored.to_dict() == book.to_dict()
    assert tuple(restored.to_dict()["solvers"]) == ("shell-fem", "gmsh")  # type: ignore[index]


def test_the_record_refuses_another_solver_and_a_mixed_summary() -> None:
    motion = StationSummary(0.0, displacement=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="unknown solver"):
        BladeResult("tidal_12m", "GRAVITY", "abaqus", "abc", 1.0, None, (motion,))
    with pytest.raises(ValueError, match="either compliance or displacement"):
        StationSummary(0.0, flap=1.0, edge=1.0, displacement=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="static solve"):
        BladeResult("tidal_12m", "GRAVITY", "shell-fem", "abc", 1.0,
                    (1.0, 2.0, 3.0, 4.0), (motion,))


def test_a_solver_that_cannot_run_is_named_and_not_written(tmp_path: Path) -> None:
    book = ResultRecord("tidal_12m", "GRAVITY")
    book.skip("nastran", "Nastran executable not found")
    assert "nastran" not in book.entries
    assert book.not_run["nastran"] == "Nastran executable not found"
    restored = ResultRecord.load(book.dump(tmp_path / "results.json"))
    assert restored.not_run == book.not_run
    assert restored.to_dict()["not_run"] == {"nastran": "Nastran executable not found"}
    with pytest.raises(ValueError, match="not run"):
        book.skip("nastran", "again")
    with pytest.raises(ValueError, match="unknown solver"):
        book.skip("abaqus", "absent")


def test_results_do_not_pull_in_bem_or_another_beam() -> None:
    """Limit-state results may name sibling packages in the run header, but must
    not import bem (loads stay in ``tidalshell.loads``). Beam work uses onedfem.
    """
    import ast

    root = Path(__file__).resolve().parents[1]
    for path in (root / "src" / "results").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] != "bem", path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] != "bem", path.name
        text = path.read_text(encoding="utf-8")
        assert "cantilever_frequencies" not in text
