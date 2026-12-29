"""The shell model: shell-fem on the kernel's partition mesh, one laminate per element.

First-order shear elements, clamped at the root, the tip open (the beam has no tip closure
either). The mesh is solved with linear elements (order 1) or, on the same corner nodes with a
node at the middle of each edge, with quadratic ones (order 2): linear elements are too stiff
where a panel bends within a few elements.

Line loads act on each mesh station: a force is spread over the section's walls by their length,
and a shear flow round the outer loop (Bredt) brings its line of action to the reference axis; a
torque is that shear flow alone.

``shell_reference`` has options that take the model nearer to the blade: curved edges, nodes on the
laminates' mid-planes and each laminate's own shear correction. All are off by default.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .blade import CASES, GRAVITY, GRAVITY_CASES, Blade, line_load

#: element orders of :func:`solve`: linear, quadratic
ORDERS = (1, 2)
#: tolerance in ``z`` for a node to lie on a mesh station, m
ON_STATION = 1e-9


@dataclass(frozen=True)
class Ring:
    """One mesh station: its nodes, their share of the wall length, and the outer loop's edges."""

    z: float
    nodes: np.ndarray  # indices into the mesh's nodes
    weight: np.ndarray  # share of the station's wall length, sums to 1
    r: np.ndarray  # (n, 2) node positions from the reference axis, kernel (x, y)
    flow: np.ndarray  # (n, 2) nodal forces of a shear flow with a unit moment about +z


def rings(shell: Any, blade: Blade) -> list[Ring]:
    """The sections of the shell mesh at its stations, the root first."""
    nodes = np.asarray(shell.nodes, dtype=float)
    stations = np.asarray(shell.stations, dtype=float)
    k = np.clip(np.searchsorted(stations, nodes[:, 2]), 1, stations.size - 1)
    k -= np.abs(nodes[:, 2] - stations[k - 1]) < np.abs(nodes[:, 2] - stations[k])
    on = np.abs(nodes[:, 2] - stations[k]) <= ON_STATION * max(1.0, stations[-1])
    edges: list[dict[tuple[int, int], bool]] = [{} for _ in stations]
    for surface, conn in zip(shell.surface, shell.elements, strict=True):
        if surface not in ("skin", "web"):
            continue
        for a, b in zip(conn, (*conn[1:], conn[0]), strict=True):
            if on[a] and on[b] and k[a] == k[b]:
                edges[k[a]][min(a, b), max(a, b)] = surface == "skin"
    axis = blade.axis(stations)
    out = []
    for i, z in enumerate(stations):
        if not edges[i]:
            raise ValueError(f"the shell mesh has no section at its station z = {z:g} m")
        pairs = np.array(list(edges[i]))
        skin = np.array(list(edges[i].values()))
        ids = np.unique(pairs)
        at = np.searchsorted(ids, pairs)
        r = nodes[ids, :2] - axis[i]
        length = np.linalg.norm(r[at[:, 1]] - r[at[:, 0]], axis=1)
        weight = np.zeros(ids.size)
        np.add.at(weight, at, 0.5 * length[:, None])
        out.append(Ring(float(z), ids, weight / weight.sum(), r,
                        _unit_torque(r, _loop(at[skin], float(z)))))
    return out


def _loop(edges: np.ndarray, z: float) -> np.ndarray:
    """The skin's edges at one station, each turned to run the same way round the loop."""
    at: dict[int, list[int]] = {}
    for e, pair in enumerate(edges):
        for n in pair:
            at.setdefault(int(n), []).append(e)
    if any(len(v) != 2 for v in at.values()):
        raise ValueError(f"the skin is not one closed loop at z = {z:g} m")
    out, e, start = [], 0, int(edges[0][0])
    here = start
    while True:
        a, b = (int(n) for n in edges[e])
        there = b if a == here else a
        out.append((here, there))
        here = there
        if here == start:
            break
        e = next(f for f in at[here] if f != e)
    if len(out) != len(edges):
        raise ValueError(f"the skin is more than one loop at z = {z:g} m")
    return np.array(out)


def _unit_torque(r: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Nodal forces of the constant shear flow round ``loop`` with unit moment about +z."""
    step = r[loop[:, 1]] - r[loop[:, 0]]
    force = np.zeros_like(r)
    np.add.at(force, loop, 0.5 * step[:, None, :])
    return force / _moment(r, force)


def _moment(r: np.ndarray, force: np.ndarray) -> float:
    return float(np.sum(r[:, 0] * force[:, 1] - r[:, 1] * force[:, 0]))


def station_shares(z: np.ndarray, case: str, length: float) -> np.ndarray:
    """``(n, 6)`` the line load of ``case`` lumped on the stations ``z`` (linear between them)."""
    q = line_load(case, z, length)
    dz = np.diff(z)[:, None]
    out = np.zeros_like(q)
    out[:-1] += dz * (2 * q[:-1] + q[1:]) / 6
    out[1:] += dz * (q[:-1] + 2 * q[1:]) / 6
    return out


def section_loads(ring: Ring, load: np.ndarray) -> np.ndarray:
    """Nodal forces ``(n, 2)``, kernel ``(x, y)``, of a B load ``[FX, FY, ., ., ., MZ]`` at the
    reference axis. B is a reflection of the kernel's order: ``FX`` is along ``y``, ``FY`` along
    ``x`` and a moment about ``Z`` is one about ``-z``."""
    force = ring.weight[:, None] * np.array([load[1], load[0]])
    return force + (-load[5] - _moment(ring.r, force)) * ring.flow


def section_motion(ring: Ring, u: np.ndarray) -> np.ndarray:
    """The section's rigid motion at the reference axis in B: three translations, three rotations.

    The least-squares fit to the nodal translations ``u`` (kernel order), weighted by wall length.
    """
    x, y = ring.r.T
    zero, one = np.zeros_like(x), np.ones_like(x)
    # u + theta x r with r = (x, y, 0)
    rows = np.stack([
        np.stack([one, zero, zero, zero, zero, -y], 1),
        np.stack([zero, one, zero, zero, zero, x], 1),
        np.stack([zero, zero, one, y, -x, zero], 1)], 1)
    w = np.sqrt(ring.weight)[:, None]
    a = (rows * w[:, None]).reshape(-1, 6)
    m = np.linalg.lstsq(a, (np.asarray(u) * w).ravel(), rcond=None)[0]
    return np.array([m[1], m[0], m[2], -m[4], -m[3], -m[5]])


@dataclass(frozen=True)
class ShellModel:
    """A finished model: the kernel's mesh, shell-fem's model of it, its supports and load cases."""

    shell: Any
    blade: Any  # shell-fem's BladeMesh; node ``i`` of the kernel mesh is its node ``i + 1``
    held: Any
    cases: tuple[Any, ...]  # one LoadCase per name in CASES
    rings: tuple[Ring, ...]
    #: the mid-side node of an edge (its corners' ids, the lower first) where it is not halfway
    middle: Mapping[tuple[int, int], np.ndarray] = field(default_factory=dict)
    #: what ``shell_reference.refine`` had to leave as it was
    report: Mapping[str, float] = field(default_factory=dict)

    @property
    def mesh(self) -> Any:
        return self.blade.mesh


def build(blade: Blade, element_size: float) -> ShellModel:
    """The shell model of ``blade`` with the load cases of ``CASES``, ready to solve."""
    from laminate_constitutive_model import FSDTModel
    from shell_fem import BladeBuilder, BoundaryConditions

    shell = blade.layers.shell_mesh(blade.geometry, element_size)
    exclude = ("tip_closure",) if "tip_closure" in shell.surface else ()
    model = BladeBuilder.from_shell_mesh(shell, blade.geometry, exclude=exclude).build_layered(
        blade.book.laminate, FSDTModel())
    held = BoundaryConditions().clamp(model.nodes("root"))
    at = rings(shell, blade)
    return ShellModel(shell, model, held, load_cases(at, blade.length), tuple(at))


def load_cases(at: Sequence[Ring], length: float) -> tuple[Any, ...]:
    """shell-fem's load case of each name in ``CASES`` on the mesh stations ``at``."""
    from shell_fem import LoadCase

    z = np.array([ring.z for ring in at])
    cases = []
    for name in CASES:
        case = LoadCase(name)
        if name in GRAVITY_CASES:
            # B's X is the kernel's y, B's Y its x
            case.add_body_load((0.0, GRAVITY, 0.0) if name == "gX" else (GRAVITY, 0.0, 0.0))
        else:
            for ring, load in zip(at, station_shares(z, name, length), strict=True):
                for node, force in zip(ring.nodes, section_loads(ring, load), strict=True):
                    for dof, value in enumerate(force):
                        case.add_nodal_load(int(node) + 1, dof, float(value))
        cases.append(case)
    return tuple(cases)


def quadratic(model: ShellModel) -> tuple[Any, Any]:
    """shell-fem's mesh and supports of ``model`` with quadratic elements: the same corner nodes
    and laminates, and a node at the middle of each edge (the edges stay straight), or where
    ``model.middle`` puts it. The loads of ``model.cases`` act on corner nodes and hold for it as
    they are."""
    from shell_fem import BoundaryConditions, FEAMesh

    linear = model.mesh
    mesh, middle, new = FEAMesh(), {}, max(linear.node_ids) + 1
    for i in linear.node_ids:
        mesh.add_node(i, linear.node_coordinates(i))
    for e in linear.elements:
        corners, extra = list(e.node_ids), []
        for a, b in zip(corners, (*corners[1:], corners[0]), strict=True):
            edge = (min(a, b), max(a, b))
            if edge not in middle:
                halfway = (linear.node_coordinates(a) + linear.node_coordinates(b)) / 2
                mesh.add_node(new, model.middle.get(edge, halfway))
                middle[edge] = new
                new += 1
            extra.append(middle[edge])
        mesh.add_element(e.element_id, corners + extra, e.laminate, e.kinematics,
                         element_type="quad8_curved" if len(corners) == 4 else "tri6",
                         material_axis=e.frame[0])
    root = {i for i, _ in model.held.numeric_prescribed()}
    between = {n for (a, b), n in middle.items() if a in root and b in root}
    return mesh, BoundaryConditions().clamp(sorted(root | between))


def solve(model: ShellModel, modes: int, order: int = 1) -> dict[str, np.ndarray]:
    """The raw results: nodal displacements and mode shapes (kernel order), frequencies, mass and
    its centre along the span, and each station's motion in B. ``order`` 2 solves the mesh with
    quadratic elements (:func:`quadratic`); the results stay on the kernel mesh's nodes."""
    from shell_fem import StructuralGlobalSolver, vibration_modes

    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, not {order!r}")
    shell, at = model.shell, model.rings
    mesh, held = (model.mesh, model.held) if order == 1 else quadratic(model)
    solved = StructuralGlobalSolver().solve_many(mesh, held, list(model.cases))
    free = vibration_modes(mesh, held, modes)

    ids = np.array(mesh.node_ids)
    n = len(shell.nodes)

    def nodal(values: np.ndarray) -> np.ndarray:
        """Translations on the kernel mesh's nodes; NaN on nodes the model leaves out."""
        full = np.full((n, 3), np.nan)
        full[ids[ids <= n] - 1] = values[ids <= n]
        return full

    weight = np.array([e.area * e.laminate.areal_density() for e in model.mesh.elements])
    height = np.array([e.centroid[2] for e in model.mesh.elements])
    out: dict[str, np.ndarray] = {
        "z": np.array([ring.z for ring in at]),
        "nodes": np.asarray(shell.nodes, dtype=float),
        "frequencies_hz": np.asarray(free.frequencies_hz, dtype=float),
        "mass": np.array(weight.sum()),
        "mass_centre_z": np.array(weight @ height / weight.sum()),
        "drilling_factor": np.array(_drilling_factor(mesh)),
        **{name: np.array(value) for name, value in model.report.items()},
    }
    shapes = np.asarray(free.modes, dtype=float)
    fields = {name: nodal(np.array([s.node_displacement(int(i))[:3] for i in ids]))
              for name, s in zip(CASES, solved, strict=True)}
    fields |= {f"mode_{k + 1:02d}": nodal(_mode_translations(mesh, shapes, k))
               for k in range(shapes.shape[1])}
    for name, u in fields.items():
        out[f"u_{name}"] = u
        out[f"motion_{name}"] = np.array([section_motion(ring, u[ring.nodes]) for ring in at])
    return out


def _drilling_factor(mesh: Any) -> float:
    """shell-fem's stiffness against the rotation about the wall's normal, over its membrane one."""
    found = {float(e.drilling_factor) for e in mesh.elements}
    if len(found) != 1:
        raise ValueError(f"the elements have different drilling factors: {sorted(found)}")
    return found.pop()


def _mode_translations(mesh: Any, shapes: np.ndarray, k: int) -> np.ndarray:
    n = len(mesh.node_ids)
    return shapes[:, k].reshape(n, -1)[:, :3]


def write_vtu(model: ShellModel, results: dict[str, np.ndarray], path: Path) -> None:
    """The mesh with its layup and every static and modal displacement field, for ParaView."""
    from implicit_geometry_kernel.mesh import write_vtu as write

    write(model.shell, path)
    fields = ['<PointData>']
    for name, values in results.items():
        if name.startswith("u_"):
            data = np.nan_to_num(values).astype("<f8").tobytes()
            text = base64.b64encode(np.uint64(len(data)).tobytes() + data).decode("ascii")
            fields.append(f'<DataArray type="Float64" Name="{name[2:]}" NumberOfComponents="3" '
                          f'format="binary">{text}</DataArray>')
    # the kernel writes cell fields only; its layout puts the points' fields before them
    mesh = path.read_text(encoding="ascii")
    if mesh.count("<CellData>") != 1:
        raise ValueError(f"{path.name} is not laid out as the kernel's write_vtu does")
    text = "\n".join([*fields, "</PointData>", "<CellData>"])
    path.write_text(mesh.replace("<CellData>", text), encoding="ascii")
