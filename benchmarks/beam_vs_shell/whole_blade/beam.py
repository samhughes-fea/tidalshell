"""The beam model: 1d-fem elements on anisotropic-section-model's thin-walled sections.

One section per element, cut at its middle, with one laminate per wall segment
(``blade_beam_job``). Two options, each on or off:

- **junctions**: walls end at the faces of the walls they meet, so overlapping material counts
  once (the section model's ``junctions="faces"``). Off, they run to the mid-line points.
- **distortion**: GBT elements whose sections change shape along them (1d-fem's
  ``taper="shape"``), so that a change of shape bends the walls. Off, Timoshenko elements
  whose sections keep the shape of their cut.

``blade_beam_job`` writes the job files; the sections are analysed once, and 1d-fem's static
and eigen runners then solve every load case on them.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .blade import CASES, GRAVITY, GRAVITY_CASES, Blade, line_load

TIMOSHENKO, GBT = "LinearTimoshenkoBeamElement3D", "LinearGBTBeamElement3D"
#: span samples of each line load
LOAD_SAMPLES = 161
#: Largest difference between a wall segment's layers and its laminate, as a fraction. A segment
#: that a layer's edge crosses carries a share of the layer.
THICKNESS_TOL = 0.05


@dataclass(frozen=True)
class BeamOptions:
    """A beam model. ``gbt_modes`` and ``walls_around`` (the number of straight walls each outline
    is drawn with) are read with ``distortion`` only."""

    junctions: bool = False
    distortion: bool = False
    elements: int = 40
    gbt_modes: int = 8
    walls_around: int = 60

    @property
    def label(self) -> str:
        on = [name for name in ("junctions", "distortion") if getattr(self, name)]
        return "+".join(on) or "plain"

    def record(self) -> dict[str, Any]:
        """The settings that this model reads."""
        out = asdict(self)
        if not self.distortion:
            del out["gbt_modes"], out["walls_around"]
        return out


def write_job(blade: Blade, options: BeamOptions, folder: Path) -> Any:
    """The 1d-fem job of ``blade`` in ``folder``, without loads (``BladeBeamJob``)."""
    from onedfem.interfaces.blade.blade_beam_job import blade_beam_job

    kind: dict[str, Any] = dict(element_type=TIMOSHENKO, taper=False)
    if options.distortion:
        kind = dict(element_type=GBT, taper="shape", gbt_modes=options.gbt_modes,
                    walls_around=options.walls_around)
    if options.junctions:
        kind["junctions"] = "faces"
    return blade_beam_job(str(folder), blade.geometry, {}, options.elements,
                          laminate_for=blade.book.laminate, layers_for=blade.layers_for(),
                          thickness_tol=THICKNESS_TOL, **kind)


def solve(blade: Blade, options: BeamOptions, modes: int) -> dict[str, np.ndarray]:
    """Raw results of one beam: the nodes' motion in B under each case and in each mode, every
    nodal unknown, the frequencies, the mass and its centre along the span, and each element's
    6 x 6 matrices."""
    with tempfile.TemporaryDirectory() as tmp, _quiet_logs():
        job = write_job(blade, options, Path(tmp) / "job")
        return _solve_job(job, blade.length, modes, Path(tmp) / "results")


def _solve_job(job: Any, length: float, modes: int, work: Path) -> dict[str, np.ndarray]:
    from onedfem.interfaces.blade.blade_beam_job import b_to_job
    from onedfem.pre_processing.section_job import attach_section_analyses
    from onedfem.simulation_runner.eigen.eigen_simulation import EigenSimulationRunner
    from onedfem.simulation_runner.static.linear_static_simulation import (
        LinearStaticSimulationRunner,
    )

    for sub in ("element_stiffness_matrices", "element_force_vectors", "primary_results",
                "secondary_results", "logs", "maps", "diagnostics"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    model = _read_job(Path(job.job_dir), work)
    model.elements = attach_section_analyses(job.job_dir, model.elements)
    held = _held(Path(job.job_dir), model.elements)

    quiet = _elements(model, np.empty((0, 9)))
    stiffness = [e.element_stiffness_matrix() for e in quiet]
    mass = [np.asarray(e.element_mass_matrix().M_e, dtype=float) for e in quiet]
    unloaded = [e.element_force_vector() for e in quiet]

    def uniform(direction: int) -> np.ndarray:
        """Unit acceleration of an element's two nodes along one B axis. An element's unknowns
        are the 12 of its two nodes, then any section modes."""
        a = np.zeros(mass[0].shape[0])
        a[:6] = a[6:12] = b_to_job(np.eye(6)[direction])
        return a

    def static(case: str) -> np.ndarray:
        if case in GRAVITY_CASES:
            a = GRAVITY * uniform(GRAVITY_CASES[case])
            force = [replace(f, F_e=m @ a) for f, m in zip(unloaded, mass, strict=True)]
            load, elements = np.empty((0, 9)), quiet
        else:
            z = np.linspace(0.0, length, LOAD_SAMPLES)
            q = np.array([b_to_job(row) for row in line_load(case, z, length)])
            load = np.column_stack([z, np.zeros((z.size, 2)), q])
            elements = _elements(model, load)
            force = [e.element_force_vector() for e in elements]
        runner = LinearStaticSimulationRunner(
            elements=elements, grid_dictionary=model.grid, element_dictionary=model.elements,
            material_dictionary=model.material, section_dictionary=model.section,
            point_load_array=np.empty((0, 9)), distributed_load_array=load,
            element_objects=_objects(stiffness), force_objects=_objects(force), job_name=case,
            job_results_dir=str(work), simulation_settings={"solver": {"type": "direct"}})
        runner.prescribed_displacements = held
        return np.asarray(runner.solve_linear_system_only(), dtype=float)

    eigen = EigenSimulationRunner({
        "elements": quiet,
        "mesh_dictionary": {"node_ids": model.grid["ids"],
                            "coordinates": model.grid["coordinates"]},
        "grid_dictionary": model.grid, "element_dictionary": model.elements,
        "material_dictionary": model.material, "section_dictionary": model.section,
        "point_load_array": np.empty((0, 9)), "distributed_load_array": np.empty((0, 9)),
        "job_results_dir": str(work),
        "element_stiffness_matrices": _objects([k.K_e for k in stiffness]),
        "element_mass_matrices": _objects(mass),
        "element_objects": _objects(stiffness),
        "force_objects": _objects(unloaded),
        "prescribed_displacement_dict": held,
        "simulation_settings": {"type": "eigen", "solver": {"type": "direct"},
                                "eigen": {"enabled": True, "num_modes": modes}},
    }, "modes")
    free = eigen.run()

    span, z = uniform(2), np.asarray(job.z, dtype=float)
    total = sum(span @ m @ span for m in mass)

    def moment(m: np.ndarray, ends: np.ndarray) -> float:
        """An element's mass times ``z``: the span field times each node's own height."""
        at = np.zeros_like(span)
        at[:6], at[6:12] = ends[0] * span[:6], ends[1] * span[6:12]
        return float(span @ m @ at)

    sections = model.elements["section_analysis_per_element"]
    out: dict[str, np.ndarray] = {
        "z": z,
        "frequencies_hz": np.asarray(free.frequencies_hz, dtype=float),
        "mass": np.array(total),
        "mass_centre_z": np.array(
            sum(moment(m, z[i:i + 2]) for i, m in enumerate(mass)) / total),
        "section_stiffness": np.array([np.asarray(s.stiffness, dtype=float) for s in sections]),
        "section_mass": np.array([np.asarray(s.mass_matrix(), dtype=float) for s in sections]),
    }
    shapes = np.asarray(free.mode_shapes, dtype=float)
    unknowns = {name: static(name) for name in CASES}
    unknowns |= {f"mode_{k + 1:02d}": shapes[:, k] for k in range(shapes.shape[1])}
    for name, values in unknowns.items():
        nodal = values.reshape(out["z"].size, -1)
        out[f"u_{name}"] = nodal
        out[f"motion_{name}"] = np.array([b_to_job(row[:6]) for row in nodal])  # its own inverse
    return out


def _read_job(folder: Path, work: Path) -> SimpleNamespace:
    from onedfem.pre_processing.parsing.element_parser import ElementParser
    from onedfem.pre_processing.parsing.grid_parser import GridParser
    from onedfem.pre_processing.parsing.material_parser import MaterialParser
    from onedfem.pre_processing.parsing.precurvature_parser import parse_precurvature
    from onedfem.pre_processing.parsing.section_parser import SectionParser

    def read(parser: Any, name: str) -> dict[str, Any]:
        return parser(filepath=str(folder / f"{name}.txt"),
                      job_results_dir=str(work)).parse()[f"{name}_dictionary"]

    elements = read(ElementParser, "element")
    curvature, winkler = parse_precurvature(str(folder / "precurvature.txt"), elements["ids"],
                                            with_winkler=True)
    elements["winkler_curvature"] = winkler
    return SimpleNamespace(
        elements=elements, curvature=curvature, grid=read(GridParser, "grid"),
        material=read(MaterialParser, "material"), section=read(SectionParser, "section"),
        work=work)


def _held(folder: Path, elements: dict[str, Any]) -> dict[str, np.ndarray]:
    """The root clamp the job wrote: every unknown of the first node."""
    from onedfem.pre_processing.element_library.dof_layout import mesh_dof_per_node
    from onedfem.pre_processing.parsing.prescribed_displacement_parser import (
        parse_prescribed_displacement,
    )

    held = parse_prescribed_displacement(str(folder / "prescribed_displacement.txt"),
                                         dof_per_node=mesh_dof_per_node(elements))
    return {"global_dof": held["global_dof"], "value": held["value"]}


def _elements(model: SimpleNamespace, distributed: np.ndarray) -> np.ndarray:
    from onedfem.pre_processing.element_library.element_factory import ElementFactory

    made = ElementFactory(job_results_dir=str(model.work)).create_elements_batch(
        element_ids=model.elements["ids"], element_dictionary=model.elements,
        grid_dictionary=model.grid, material_dictionary=model.material,
        section_dictionary=model.section, point_load_array=np.empty((0, 9)),
        distributed_load_array=distributed, precurvature_per_element=model.curvature,
        simulation_settings={"type": "static"}, enable_parallel=False)
    if any(e is None for e in made):
        raise RuntimeError("1d-fem could not build every beam element")
    return _objects(list(made))


def _objects(items: list[Any]) -> np.ndarray:
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


@contextmanager
def _quiet_logs() -> Iterator[None]:
    """1d-fem logs every stage of every element at INFO; keep warnings only."""
    before = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        yield
    finally:
        logging.disable(before)
