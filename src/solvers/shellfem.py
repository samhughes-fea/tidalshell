"""Production solver for the kernel mesh: shell-fem, on that mesh and its PCOMP.

The assignment is the one ``properties_from_kernel`` already wrote. Plies stay
bottom to top. A cap's ``offset`` stays ``eccentricity / thickness``. shell-fem
places the laminate mid-plane at ``-offset * thickness`` and writes the same
Nastran ``Z0``. Nastran, MYSTRAN, CalculiX and Gmsh are not used here; they
remain the benchmark set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..composite.materials import IsotropicMaterial, Material, OrthotropicMaterial
from ..composite.properties import ShellProperty
from ..core.interfaces import LoadCaseSource
from ..loads.cards import (
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
)
from ..model_options import ModelOptions, options_of
from .runner import SolverError

if TYPE_CHECKING:
    from ..app import BladeModel


@dataclass
class _Loads:
    nodal: dict[tuple[int, int], float] = field(default_factory=dict)
    pressure: dict[int, float] = field(default_factory=dict)

    def add(self, other: _Loads) -> None:
        for key, value in other.nodal.items():
            self.nodal[key] = self.nodal.get(key, 0.0) + value
        for eid, value in other.pressure.items():
            self.pressure[eid] = self.pressure.get(eid, 0.0) + value


@dataclass(frozen=True)
class ShellFemCase:
    """One static case solved by shell-fem. Displacements are global, shell-fem node ids."""

    name: str
    load_set: int
    displacements: dict[int, np.ndarray]

    def translation(self, node_ids: Sequence[int]) -> np.ndarray:
        """Mean translational displacement of ``node_ids``."""
        rows = [self.displacements[int(n)][:3] for n in node_ids]
        return np.mean(np.stack(rows), axis=0)


@dataclass(frozen=True)
class ShellFemRun:
    """The production static solution. ``blade`` is the shell-fem model of the kernel mesh."""

    blade: object
    cases: tuple[ShellFemCase, ...]


def kinematics_model(options: ModelOptions | None = None) -> object:
    """The shell-fem kinematics for ``options``. Default is FSDT with shear factor 5/6.

    Condensed refined zigzag is a labelled 6-DOF variant. It is not promoted.
    """
    chosen = options if options is not None else ModelOptions()
    rung = chosen.require_stage("shell_kinematics")
    from shell_fem import FSDTModel, RefinedZigZagModel

    if rung == "condensed_refined_zigzag":
        return RefinedZigZagModel(condensed=True)
    return FSDTModel()


class ShellFemRunner:
    """Calls shell-fem on the kernel production mesh and the model's PCOMP assignment."""

    def solve(self, model: BladeModel,
              loads: Sequence[LoadCaseSource] | None = None) -> ShellFemRun:
        shell = model.kernel_shell
        parent = model.kernel_parent
        if shell is None or parent is None:
            raise SolverError(
                "shell-fem solves the kernel production mesh; the Gmsh comparison remesh "
                "stays on Nastran, MYSTRAN and CalculiX")
        try:
            from laminate_constitutive_model.laminate_mechanics import Ply as ShellPly
            from shell_fem import (
                BladeBuilder,
                BoundaryConditions,
                LoadCase,
                PcompAssignment,
                solve_kernel_pcomp,
            )
        except ImportError as exc:
            raise SolverError(
                "shell-fem is not installed (pip install -e the shell-fem checkout; "
                "it is not on PyPI)") from exc

        by_pid = {p.pid: p for p in model.properties.properties}
        parent_i = np.asarray(parent, dtype=np.int64)
        n = len(shell.elements)  # type: ignore[attr-defined]
        chosen: dict[int, ShellProperty] = {}
        areal = np.zeros(n)
        axes = np.zeros((n, 3))
        for child, src in enumerate(parent_i):
            prop = by_pid[int(model.properties.element_pid[child])]
            previous = chosen.get(int(src))
            if previous is None:
                chosen[int(src)] = prop
                areal[int(src)] = float(model.properties.element_areal_mass[child])
            elif (previous.plies != prop.plies or previous.offset != prop.offset
                  or previous.nsm != prop.nsm):
                raise SolverError(f"kernel element {int(src)} carries more than one PCOMP")
            axes[int(src)] += model.axes.x1[child]
        if len(chosen) != n:
            raise SolverError("the PCOMP assignment does not cover every kernel element")
        norm = np.linalg.norm(axes, axis=1)
        axes /= np.maximum(norm, 1e-300)[:, None]
        axes[norm == 0.0] = (0.0, 0.0, 1.0)

        cards: dict[str, Any] = {}

        def card_of(name: str) -> Any:
            found = cards.get(name)
            if found is None:
                found = _material_card(model.library.material(name))
                cards[name] = found
            return found

        assignments = []
        for i in range(n):
            prop = chosen[i]
            plies = tuple(ShellPly(card_of(p.material), p.thickness, p.angle) for p in prop.plies)
            assignments.append(PcompAssignment(plies, prop.offset, prop.feature))

        kinematics = kinematics_model(options_of(model.params))
        preview = BladeBuilder.from_shell_mesh(shell).build_pcomp(
            assignments, kinematics, material_axes=axes)
        sources = model_loads(model) if loads is None else loads
        built = _case_loads(model, preview, sources, parent_i, areal)
        bcs = BoundaryConditions().clamp(preview.nodes("root"))
        cases = [LoadCase(name) for name, _set, _loads in built]
        for case, (_name, _set, part) in zip(cases, built, strict=True):
            for (node, dof), value in part.nodal.items():
                case.add_nodal_load(node, dof, value)
            for eid, pressure in part.pressure.items():
                case.add_pressure(pressure, [eid])
        blade, results = solve_kernel_pcomp(
            shell, assignments, bcs, cases, kinematics, material_axes=axes)
        solved = tuple(
            ShellFemCase(name, load_set, result.displacements)
            for (name, load_set, _part), result in zip(built, results, strict=True))
        return ShellFemRun(blade, solved)


def model_loads(model: BladeModel) -> list[LoadCaseSource]:
    """The deck's default static sources, imported lazily to avoid an import cycle."""
    from ..app import default_loads

    return default_loads(model)


def _case_loads(model: BladeModel, blade: object, loads: Sequence[LoadCaseSource],
                parent: np.ndarray, areal: np.ndarray) -> list[tuple[str, int, _Loads]]:
    direct: dict[int, _Loads] = {}
    sequence: list[tuple[str, int]] = []
    for src in loads:
        sub = src.subcases()[0]
        sequence.append((sub.label, sub.load_set))
        if isinstance(src, CombinedLoad):
            continue
        direct[sub.load_set] = _source_loads(model, blade, src, parent, areal)
    combined: dict[int, _Loads] = {}
    for src in loads:
        if not isinstance(src, CombinedLoad):
            continue
        acc = _Loads()
        for sid in src.sets:
            part = direct.get(sid)
            if part is None:
                raise SolverError(f"combined load references load set {sid}, which is not present")
            acc.add(part)
        combined[src.subcases()[0].load_set] = acc
    out: list[tuple[str, int, _Loads]] = []
    for name, sid in sequence:
        part = combined.get(sid, direct.get(sid))
        if part is None:
            raise SolverError(f"load set {sid} ({name}) has no shell-fem equivalent")
        out.append((name, sid, part))
    if not out:
        raise SolverError("shell-fem was given no load cases")
    return out


def _source_loads(model: BladeModel, blade: object, src: LoadCaseSource, parent: np.ndarray,
                  areal: np.ndarray) -> _Loads:
    from shell_fem import DOF

    part = _Loads()
    mesh = blade.mesh  # type: ignore[attr-defined]
    if isinstance(src, GravityLoad):
        accel = float(src.g) * np.asarray(src.direction, dtype=np.float64)

        def gravity(_element: object, a: np.ndarray = accel) -> np.ndarray:
            return a

        _lump_acceleration(part, mesh, blade, areal, gravity)
        return part
    if isinstance(src, CentrifugalLoad):
        _lump_centrifugal(part, mesh, blade, areal, model, src)
        return part
    if isinstance(src, PressureLoad):
        _apply_pressure(part, blade, parent, model, src)
        return part
    if isinstance(src, NodalForceLoad):
        n_kernel = len(model.kernel_shell.nodes)  # type: ignore[attr-defined]
        for node, force in zip(np.asarray(src.nodes), np.asarray(src.forces), strict=True):
            index = int(node)
            if index >= n_kernel:
                raise SolverError(
                    "a nodal force lands on a node the deck added while splitting a polygon; "
                    "shell-fem fans those polygons itself")
            for dof, component in zip((DOF.UX, DOF.UY, DOF.UZ), force, strict=True):
                if component != 0.0:
                    part.nodal[(index + 1, int(dof))] = float(component)
        return part
    raise SolverError(f"shell-fem has no static equivalent of {type(src).__name__}")


def _lump_acceleration(part: _Loads, mesh: object, blade: object, areal: np.ndarray,
                       acceleration: Callable[[object], np.ndarray]) -> None:
    from shell_fem import DOF

    source = blade.source_elements  # type: ignore[attr-defined]
    for src, eids in enumerate(source):
        for eid in eids:
            element = mesh.element(eid)  # type: ignore[attr-defined]
            accel = np.asarray(acceleration(element), dtype=np.float64)
            force = float(areal[src]) * float(element.area) * accel
            share = force / len(element.node_ids)
            for node in element.node_ids:
                for dof, component in zip((DOF.UX, DOF.UY, DOF.UZ), share, strict=True):
                    key = (int(node), int(dof))
                    part.nodal[key] = part.nodal.get(key, 0.0) + float(component)


def _lump_centrifugal(part: _Loads, mesh: object, blade: object, areal: np.ndarray,
                      model: BladeModel, src: CentrifugalLoad) -> None:
    hub = np.asarray(model.hub_center, dtype=np.float64)
    axis = np.asarray(src.axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    omega2 = float(src.omega_effective) ** 2

    def acceleration(element: object, hub: np.ndarray = hub, axis: np.ndarray = axis,
                     omega2: float = omega2) -> np.ndarray:
        rel = np.asarray(element.centroid, dtype=np.float64) - hub  # type: ignore[attr-defined]
        return omega2 * (rel - float(rel @ axis) * axis)

    _lump_acceleration(part, mesh, blade, areal, acceleration)


def _apply_pressure(part: _Loads, blade: object, parent: np.ndarray, model: BladeModel,
                    src: PressureLoad) -> None:
    areas = model.mesh.areas()
    gauge = np.zeros(int(parent.max()) + 1)
    weight = np.zeros_like(gauge)
    for eid, value in zip(np.asarray(src.element_ids), np.asarray(src.gauge_pressure), strict=True):
        child = int(eid) - 1
        src_i = int(parent[child])
        area = float(areas[child])
        gauge[src_i] += float(value) * area
        weight[src_i] += area
    present = weight > 0.0
    gauge[present] /= weight[present]
    for kernel, eids in enumerate(blade.source_elements):  # type: ignore[attr-defined]
        if kernel >= len(gauge) or not present[kernel]:
            continue
        # deck pressure is positive compressive; shell-fem pressure follows +normal (outward)
        for eid in eids:
            part.pressure[int(eid)] = part.pressure.get(int(eid), 0.0) - float(gauge[kernel])


def _material_card(material: Material) -> Any:
    from laminate_constitutive_model.laminate_materials import MaterialCard
    from laminate_constitutive_model.laminate_materials_3d import (
        ElasticProperties3D,
        StrengthProperties3D,
    )

    def allow(value: float) -> float:
        # the native solver does not use allowables; a missing one is a unit placeholder
        return float(value) if value > 0.0 else 1.0

    # A shell ply is in plane stress: its law reads no through-thickness Poisson's ratio.
    # Leaving them at 0 keeps that law and stays positive definite in 3D for an in-plane
    # ratio of 0.5 and above.
    if isinstance(material, IsotropicMaterial):
        elastic = ElasticProperties3D(
            material.e, material.e, material.e, material.nu, 0.0, 0.0,
            material.g, material.g, material.g)
        strength = StrengthProperties3D(1.0, 1.0, 1.0, 1.0, 1.0)
    elif isinstance(material, OrthotropicMaterial):
        g13 = material.g1z if material.g1z else material.g12
        g23 = material.g2z if material.g2z else material.g12
        elastic = ElasticProperties3D(
            material.e1, material.e2, material.e2, material.nu12, 0.0, 0.0,
            material.g12, g23, g13)
        strength = StrengthProperties3D(
            allow(material.xt), allow(material.xc), allow(material.yt),
            allow(material.yc), allow(material.s))
    else:
        raise SolverError(f"{material.name} is not a structural ply material")
    return MaterialCard(material.name, elastic, strength, density=material.rho)
