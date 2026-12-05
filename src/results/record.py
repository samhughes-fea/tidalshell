"""Shared blade result record.

One :class:`ResultRecord` is one blade and one load case. Each solver that ran
writes one :class:`BladeResult` into it. A solver that cannot be run is recorded
by name and reason and does not write a result. shell-fem writes the station
displacement of its static production solve. Nastran and MYSTRAN write the first
four frequencies from the modal deck and either the station displacement of one
subcase or the compliance rows :func:`scripts.solver_report.span_compliance`
already returns. CalculiX writes the same from its ``.dat``. Gmsh writes the
mesh it built and that mesh's mass; it does not solve.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..export.bdf import node_masses
from ..mesh.shell import ShellMesh
from ..solvers.runner import CcxResult, SolverError, SolverResult

if TYPE_CHECKING:
    from ..app import BladeModel
    from ..solvers.shellfem import ShellFemRun

SOLVER_SHELL_FEM = "shell-fem"
SOLVER_NASTRAN = "nastran"
SOLVER_MYSTRAN = "mystran"
SOLVER_CALCULIX = "calculix"
SOLVER_GMSH = "gmsh"

_SOLVERS = (
    SOLVER_SHELL_FEM, SOLVER_NASTRAN, SOLVER_MYSTRAN, SOLVER_CALCULIX, SOLVER_GMSH)
_MODAL = frozenset({SOLVER_NASTRAN, SOLVER_MYSTRAN, SOLVER_CALCULIX})
_N_FREQUENCIES = 4
_STATION_ATOL = 1e-6
_FLOAT = re.compile(r"^[+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[Ee][+-]?\d+)?$")


@dataclass(frozen=True, slots=True)
class StationSummary:
    """One station of the summary a solver already produced.

    A compliance row carries ``flap`` and ``edge`` (shell / beam). A
    displacement row carries the mean translation at that station. A row is
    one of those.
    """

    z: float
    flap: float | None = None
    edge: float | None = None
    displacement: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        compliance = self.flap is not None or self.edge is not None
        if compliance and (self.flap is None or self.edge is None):
            raise ValueError("a compliance station needs both flap and edge")
        if compliance == (self.displacement is not None):
            raise ValueError("a station summary is either compliance or displacement")

    def to_dict(self) -> dict[str, object]:
        if self.displacement is not None:
            return {"z": self.z, "displacement": list(self.displacement)}
        return {"z": self.z, "flap": self.flap, "edge": self.edge}

    @staticmethod
    def from_dict(doc: Mapping[str, Any]) -> StationSummary:
        raw = doc.get("displacement")
        displacement: tuple[float, float, float] | None = None
        if isinstance(raw, list):
            if len(raw) != 3:
                raise ValueError("a displacement station has three components")
            displacement = (float(raw[0]), float(raw[1]), float(raw[2]))
        flap = float(doc["flap"]) if "flap" in doc else None
        edge = float(doc["edge"]) if "edge" in doc else None
        return StationSummary(float(doc["z"]), flap, edge, displacement)


@dataclass(frozen=True, slots=True)
class BladeResult:
    """What one solver wrote for the record's blade and load case."""

    blade: str
    load_case: str
    solver: str
    mesh_id: str
    mass: float
    frequencies: tuple[float, float, float, float] | None
    stations: tuple[StationSummary, ...]

    def __post_init__(self) -> None:
        if self.solver not in _SOLVERS:
            raise ValueError(f"unknown solver {self.solver!r}")
        if not self.blade or not self.load_case or not self.mesh_id:
            raise ValueError("blade, load case and mesh identity are required")
        if self.mass < 0.0 or not np.isfinite(self.mass):
            raise ValueError("mass must be a finite, non-negative number")
        kinds = {s.displacement is not None for s in self.stations}
        if len(kinds) > 1:
            raise ValueError("a result's stations are all compliance or all displacement")
        if self.solver == SOLVER_GMSH:
            if self.frequencies is not None or self.stations:
                raise ValueError("Gmsh records the mesh and its mass")
            return
        if self.solver == SOLVER_SHELL_FEM:
            if self.frequencies is not None:
                raise ValueError("the production shell-fem call is the static solve")
            if not self.stations or False in kinds:
                raise ValueError("shell-fem records the station displacement")
            return
        if self.frequencies is None or len(self.frequencies) != _N_FREQUENCIES:
            raise ValueError("Nastran, MYSTRAN and CalculiX record the first four frequencies")
        if not self.stations and self.solver != SOLVER_CALCULIX:
            raise ValueError(f"{self.solver} records a station summary")

    def to_dict(self) -> dict[str, object]:
        return {
            "blade": self.blade,
            "load_case": self.load_case,
            "solver": self.solver,
            "mesh_id": self.mesh_id,
            "mass": self.mass,
            "frequencies": None if self.frequencies is None else list(self.frequencies),
            "stations": [s.to_dict() for s in self.stations],
        }

    @staticmethod
    def from_dict(doc: Mapping[str, Any]) -> BladeResult:
        raw = doc.get("frequencies")
        frequencies: tuple[float, float, float, float] | None
        if raw is None:
            frequencies = None
        else:
            if not isinstance(raw, list) or len(raw) != _N_FREQUENCIES:
                raise ValueError("frequencies are the first four, or absent")
            frequencies = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        rows = doc.get("stations", [])
        if not isinstance(rows, list):
            raise ValueError("stations must be a list")
        return BladeResult(
            str(doc["blade"]), str(doc["load_case"]), str(doc["solver"]),
            str(doc["mesh_id"]), float(doc["mass"]), frequencies,
            tuple(StationSummary.from_dict(row) for row in rows))


@dataclass
class ResultRecord:
    """The shared record: one blade, one load case, one entry per solver that ran."""

    blade: str
    load_case: str
    entries: dict[str, BladeResult] = field(default_factory=dict)
    not_run: dict[str, str] = field(default_factory=dict)

    def write(self, result: BladeResult) -> BladeResult:
        """Add one solver's result. A second blade, load case or solver is refused."""
        if result.blade != self.blade or result.load_case != self.load_case:
            raise ValueError(
                f"this record is blade {self.blade!r}, load case {self.load_case!r}")
        if result.solver in self.entries:
            raise ValueError(f"{result.solver} has already written this record")
        if result.solver in self.not_run:
            raise ValueError(f"{result.solver} is recorded as not run")
        self.entries[result.solver] = result
        return result

    def skip(self, solver: str, reason: str) -> None:
        """Record ``solver`` as not run. ``reason`` says why it was not started."""
        if solver not in _SOLVERS:
            raise ValueError(f"unknown solver {solver!r}")
        if not reason:
            raise ValueError("a solver that did not run needs a reason")
        if solver in self.entries:
            raise ValueError(f"{solver} has already written this record")
        if solver in self.not_run:
            raise ValueError(f"{solver} is already recorded as not run")
        self.not_run[solver] = reason

    def entry(self, solver: str) -> BladeResult:
        try:
            return self.entries[solver]
        except KeyError as exc:
            raise KeyError(f"{solver} has not written this record") from exc

    @property
    def production(self) -> BladeResult:
        """The shell-fem entry. shell-fem is the production solver."""
        return self.entry(SOLVER_SHELL_FEM)

    def to_dict(self) -> dict[str, object]:
        order = [name for name in _SOLVERS if name in self.entries]
        skipped = [name for name in _SOLVERS if name in self.not_run]
        return {
            "blade": self.blade,
            "load_case": self.load_case,
            "solvers": {name: self.entries[name].to_dict() for name in order},
            "not_run": {name: self.not_run[name] for name in skipped},
        }

    def dump(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @staticmethod
    def load(path: str | Path) -> ResultRecord:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        record = ResultRecord(str(doc["blade"]), str(doc["load_case"]))
        solvers = doc["solvers"]
        if not isinstance(solvers, dict):
            raise ValueError("solvers must be an object")
        for row in solvers.values():
            record.write(BladeResult.from_dict(row))
        skipped = doc.get("not_run", {})
        if not isinstance(skipped, dict):
            raise ValueError("not_run must be an object")
        for name, reason in skipped.items():
            record.skip(str(name), str(reason))
        return record


def mesh_identity(mesh: object) -> str:
    """Identity of a shell mesh: node coordinates, cells and stations.

    Accepts the deck :class:`~tidalshell.mesh.shell.ShellMesh` and the kernel
    or Gmsh partitioned mesh (``nodes``, ``elements``, ``stations``).
    """
    nodes, elements, stations = _mesh_parts(mesh)
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.round(nodes, 9)).tobytes())
    for element in elements:
        digest.update(np.asarray(element, dtype=np.int64).tobytes())
        digest.update(b"|")
    digest.update(np.ascontiguousarray(np.round(stations, 9)).tobytes())
    return digest.hexdigest()[:16]


def from_shell_fem(model: BladeModel, run: ShellFemRun, load_case: str) -> BladeResult:
    """The production static solve. Frequencies stay absent: this call is static."""
    shell = model.kernel_shell
    if shell is None:
        raise SolverError(
            "shell-fem records the kernel production mesh; the Gmsh comparison "
            "remesh is recorded as gmsh")
    matches = [case for case in run.cases if case.name == load_case]
    if len(matches) != 1:
        raise SolverError(f"shell-fem did not produce one {load_case!r} case")
    case = matches[0]
    stations = _shell_stations(shell, model.mesh)
    blade = run.blade

    def coordinates(nid: int) -> np.ndarray:
        return _shell_xyz(blade, nid)

    summary = _displacement_rows(stations, coordinates, case.displacements)
    if not summary:
        raise SolverError("shell-fem displacements do not lie on a mesh station")
    return BladeResult(
        model.params.name, load_case, SOLVER_SHELL_FEM, mesh_identity(shell),
        _model_mass(model), None, summary)


def from_nastran(model: BladeModel, static: SolverResult, modal: SolverResult,
                 load_case: str, subcase: int,
                 compliance: Sequence[Mapping[str, float]] | None = None) -> BladeResult:
    """Nastran's modal frequencies and one static subcase, or compliance rows."""
    return _from_modal_deck(SOLVER_NASTRAN, model, static, modal, load_case, subcase,
                            compliance)


def from_mystran(model: BladeModel, static: SolverResult, modal: SolverResult,
                 load_case: str, subcase: int,
                 compliance: Sequence[Mapping[str, float]] | None = None) -> BladeResult:
    """MYSTRAN's modal frequencies and one static subcase, or compliance rows."""
    return _from_modal_deck(SOLVER_MYSTRAN, model, static, modal, load_case, subcase,
                            compliance)


def from_calculix(model: BladeModel, result: CcxResult, load_case: str, *,
                  step: int = 0,
                  compliance: Sequence[Mapping[str, float]] | None = None) -> BladeResult:
    """CalculiX mass, the first four frequencies, and the printed station motion.

    ``step`` is the index in :meth:`CcxResult.displacements` (static steps, then
    modes). A deck that did not print nodal displacements records no station
    rows. ``compliance`` is the rows ``span_compliance_u`` already returns.
    """
    if compliance is not None:
        summary = _compliance_rows(compliance)
    else:
        blocks = result.displacements()
        if step < len(blocks) and blocks[step]:
            summary = _map_displacement(model.mesh, blocks[step])
            if not summary:
                raise SolverError("CalculiX displacements do not lie on a mesh station")
        else:
            summary = ()
    return BladeResult(
        model.params.name, load_case, SOLVER_CALCULIX, mesh_identity(model.mesh),
        result.total_mass(), _first_four(result.eigenfrequencies()), summary)


def from_gmsh(model: BladeModel, load_case: str) -> BladeResult:
    """The comparison or legacy Gmsh mesh and its mass. Gmsh does not solve."""
    if model.kernel_shell is not None:
        raise SolverError(
            "Gmsh records the comparison remesh; the kernel mesh belongs to shell-fem")
    return BladeResult(
        model.params.name, load_case, SOLVER_GMSH, mesh_identity(model.mesh),
        _model_mass(model), None, ())


def _from_modal_deck(solver: str, model: BladeModel, static: SolverResult,
                     modal: SolverResult, load_case: str, subcase: int,
                     compliance: Sequence[Mapping[str, float]] | None) -> BladeResult:
    if solver not in _MODAL or solver == SOLVER_CALCULIX:
        raise SolverError(f"{solver} is not a Nastran-family deck")
    if compliance is not None:
        summary = _compliance_rows(compliance)
    else:
        op2: Any = static.read_op2()  # type: ignore[no-untyped-call]
        xyz, translation = _op2_translations(op2, subcase, model.mesh.n_nodes, model.mesh)
        summary = _rows_from_arrays(model.mesh.stations, xyz, translation)
        if not summary:
            raise SolverError(f"{solver} displacements do not lie on a mesh station")
    return BladeResult(
        model.params.name, load_case, solver, mesh_identity(model.mesh),
        _f06_mass(static), _first_four(modal.eigenfrequencies()), summary)


def _model_mass(model: BladeModel) -> float:
    return float(node_masses(model.mesh, model.properties).sum())


def _first_four(freqs: Sequence[float]) -> tuple[float, float, float, float]:
    if len(freqs) < _N_FREQUENCIES:
        raise SolverError(
            f"the modal deck printed {len(freqs)} frequencies; the record keeps the first four")
    return (float(freqs[0]), float(freqs[1]), float(freqs[2]), float(freqs[3]))


def _f06_mass(result: SolverResult) -> float:
    """Grid-point weight mass. The decks already request it with ``PARAM,GRDPNT,0``."""
    if result.f06 is None:
        raise SolverError("the static deck has no F06, so it has no grid-point weight")
    text = result.f06.read_text(errors="replace")
    banner = text.find("GRID POINT WEIGHT")
    if banner < 0:
        raise SolverError("the F06 has no grid-point weight generator output")
    for line in text[banner:].splitlines():
        parts = line.split()
        if len(parts) == 4 and all(_FLOAT.match(p) for p in parts):
            return float(parts[0])
    raise SolverError("the grid-point weight table has no mass row")


def _compliance_rows(rows: Sequence[Mapping[str, float]]) -> tuple[StationSummary, ...]:
    summary = tuple(
        StationSummary(float(row["z"]), flap=float(row["flap"]), edge=float(row["edge"]))
        for row in rows)
    if not summary:
        raise SolverError("the compliance summary is empty")
    return summary


def _op2_translations(op2: object, subcase: int, n_nodes: int,
                      mesh: ShellMesh) -> tuple[np.ndarray, np.ndarray]:
    table = op2.displacements[subcase]  # type: ignore[attr-defined]
    nid = np.asarray(table.node_gridtype[:, 0], dtype=np.int64)
    valid = nid <= n_nodes
    data = np.asarray(table.data[0], dtype=np.float64)
    return mesh.xyz[nid[valid] - 1], data[valid, :3]


def _map_displacement(
        mesh: ShellMesh, block: Mapping[int, tuple[float, float, float]],
) -> tuple[StationSummary, ...]:
    ids = [nid for nid in block if 1 <= int(nid) <= mesh.n_nodes]
    if not ids:
        return ()
    nid = np.asarray(ids, dtype=np.int64)
    translation = np.asarray([block[int(i)] for i in nid], dtype=np.float64)
    return _rows_from_arrays(mesh.stations, mesh.xyz[nid - 1], translation)


def _rows_from_arrays(stations: np.ndarray, xyz: np.ndarray,
                      translation: np.ndarray) -> tuple[StationSummary, ...]:
    out: list[StationSummary] = []
    for z in np.asarray(stations, dtype=np.float64):
        sel = np.abs(xyz[:, 2] - float(z)) <= _STATION_ATOL
        if not np.any(sel):
            continue
        mean = translation[sel, :3].mean(axis=0)
        out.append(StationSummary(
            float(z), displacement=(float(mean[0]), float(mean[1]), float(mean[2]))))
    return tuple(out)


def _shell_stations(shell: object, mesh: ShellMesh) -> np.ndarray:
    raw = getattr(shell, "stations", ())
    stations = np.asarray(tuple(raw), dtype=np.float64)
    if stations.size == 0:
        return np.asarray(mesh.stations, dtype=np.float64)
    return stations


def _shell_xyz(blade: object, nid: int) -> np.ndarray:
    mesh = blade.mesh  # type: ignore[attr-defined]
    return np.asarray(mesh.node_coordinates(int(nid)), dtype=np.float64)


def _displacement_rows(stations: np.ndarray, xyz_of: Callable[[int], np.ndarray],
                       displacements: Mapping[int, np.ndarray]) -> tuple[StationSummary, ...]:
    out: list[StationSummary] = []
    for z in stations:
        rows = []
        for nid, value in displacements.items():
            point = xyz_of(int(nid))
            if abs(float(np.asarray(point)[2]) - float(z)) <= _STATION_ATOL:
                rows.append(np.asarray(value, dtype=np.float64)[:3])
        if not rows:
            continue
        mean = np.mean(np.stack(rows), axis=0)
        out.append(StationSummary(
            float(z), displacement=(float(mean[0]), float(mean[1]), float(mean[2]))))
    return tuple(out)


def _mesh_parts(mesh: object) -> tuple[np.ndarray, Any, np.ndarray]:
    if isinstance(mesh, ShellMesh):
        return (np.asarray(mesh.xyz, dtype=np.float64),
                np.asarray(mesh.quads),
                np.asarray(mesh.stations, dtype=np.float64))
    nodes = getattr(mesh, "nodes", None)
    elements = getattr(mesh, "elements", None)
    stations = getattr(mesh, "stations", None)
    if nodes is None or elements is None or stations is None:
        raise TypeError("mesh identity needs nodes, elements and stations")
    return (np.asarray(nodes, dtype=np.float64), elements,
            np.asarray(tuple(stations), dtype=np.float64))
