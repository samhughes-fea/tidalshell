"""The beam model: 1d-fem elements on anisotropic-section-model's thin-walled sections.

One section per element, cut at its middle, with one laminate per wall segment
(``blade_beam_job``). Two options, each on or off:

- **junctions**: walls end at the faces of the walls they meet, so overlapping material counts
  once (the section model's ``junctions="faces"``). Off, they run to the mid-line points.
- **distortion**: GBT elements whose sections change shape along them (1d-fem's
  ``taper="shape"``), so that a change of shape bends the walls. Off, Timoshenko elements
  whose sections keep the shape of their cut.

The elements are equal in length, with a node moved or added where a web starts or ends, and
where the section has no web no element is longer than half the chord: there the skins bend
between the edges on their own, over a length of the order of the chord. A node also goes where
a ply drop changes its wall's membrane stiffness by a tenth or more (``ply_drops``): an element
takes the plies at its middle, so a drop inside it would count for the whole element or not at
all, and the result would move with the number of elements. A beam's twist is the
twist unknown; ``turn`` is the mean turn of the section, which with distortion adds what each
mode turns the walls by on average.

``blade_beam_job`` writes the job files; the sections are analysed once, and 1d-fem's static
and eigen runners then solve every load case on them.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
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
#: Longest element where the section has no web, as a fraction of the chord at its inboard end.
OPEN_ELEMENT = 0.5
#: A web end this near a node, as a fraction of the equal element length, moves that node.
NEAR_NODE = 0.1
#: A ply drop that changes the membrane stiffness of its wall by this share or more gets a node.
DROP_SHARE = 0.1
#: Ply drops nearer each other than this, as a fraction of the equal element length, share a node.
DROP_MERGE = 0.25
#: Two entries of a thickness table this near in span, m, are one step.
STEP = 1e-6
#: The rule of ``span_nodes``, recorded with a result.
MESH = "web ends, half chord, ply drops"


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
        out = {**asdict(self), "mesh": MESH}
        if not self.distortion:
            del out["gbt_modes"], out["walls_around"]
        return out


def web_ends(blade: Blade) -> np.ndarray:
    """Span positions where a web starts or ends, from the layers the kernel places on webs."""
    ends = {float(z) for extent in blade.layers.extents if str(extent.host).startswith("shear_web")
            for z in extent.z_range}
    return np.array(sorted(ends))


def ply_drops(blade: Blade) -> np.ndarray:
    """``(n, 2)`` span positions where the thickness of a layer steps, in whole plies, and the
    share of its wall's membrane stiffness along the span that the step changes.

    A layer's thickness steps where its table repeats a span position with another value, and
    where the layer starts or stops. Its wall is every layer on the same host; a layer's stiffness
    is that of its ply at the thickness, which the ply book gives."""
    from laminate_constitutive_model import integrate_abd

    book, extents = blade.book, blade.layers.whole_plies.extents

    def thickness(extent: Any, z: float) -> float:
        a, b = extent.z_range if extent.z_range is not None else (-np.inf, np.inf)
        if not a <= z <= b:
            return 0.0
        law = extent.thickness
        return float(law.at(z)) if hasattr(law, "at") else float(law)

    def stiffness(extent: Any) -> float:
        """Membrane stiffness along the span of the layer's ply, per metre of thickness."""
        ply = book.laminate([extent.layer], [1e-3], float(np.mean(extent.z_range)))
        return float(integrate_abd(ply)[0, 0]) / 1e-3

    unit = {id(e): stiffness(e) for e in extents if e.z_range is not None}
    found: set[tuple[float, str]] = set()
    for e in extents:
        if e.z_range is None:
            continue
        found |= {(float(z), str(e.host)) for z in e.z_range}
        table = np.asarray(getattr(e.thickness, "z", ()), dtype=float)
        values = np.asarray(getattr(e.thickness, "values", ()), dtype=float)
        for i in np.flatnonzero(np.diff(table) < STEP):
            if values[i] != values[i + 1]:
                found.add((float(table[i]), str(e.host)))
    out = []
    for z, host in sorted(found):
        wall = [e for e in extents if str(e.host) == host and id(e) in unit]
        before, after = (sum(unit[id(e)] * thickness(e, z + side * 2.0 * STEP) for e in wall)
                         for side in (-1.0, 1.0))
        if max(before, after) > 0.0:
            out.append((z, abs(after - before) / max(before, after)))
    return np.array(out).reshape(-1, 2)


def with_drops(z: np.ndarray, drops: np.ndarray, step: float, keep: np.ndarray) -> np.ndarray:
    """The nodes ``z`` with one at each ply drop of ``drops`` (``ply_drops``) whose share is
    ``DROP_SHARE`` or more. Drops within ``DROP_MERGE`` of ``step`` (the equal element length) of
    the one before share a node at their mean, weighted by share. A node within ``NEAR_NODE`` of
    ``step`` of it is moved there, unless it is one of ``keep`` or an end, which then stands for
    the drop."""
    groups: list[list[tuple[float, float]]] = []
    for at, share in sorted((float(a), float(s)) for a, s in drops if s >= DROP_SHARE):
        if groups and at - groups[-1][-1][0] < DROP_MERGE * step:
            groups[-1].append((at, share))
        else:
            groups.append([(at, share)])
    nodes = [float(x) for x in z]
    for group in groups:
        at = sum(a * s for a, s in group) / sum(s for _, s in group)
        i = int(np.argmin(np.abs(np.array(nodes) - at)))
        if abs(nodes[i] - at) > NEAR_NODE * step:
            nodes = sorted([*nodes, at])
        elif 0 < i < len(nodes) - 1 and not np.any(np.abs(np.asarray(keep) - nodes[i]) < STEP):
            nodes[i] = at
    return np.array(nodes)


def span_nodes(z0: float, z1: float, elements: int, webs: np.ndarray,
               chord: Any, drops: np.ndarray | None = None) -> np.ndarray:
    """The beam's nodes from ``z0`` to ``z1``: ``elements`` equal elements, a node at each web
    end in ``webs`` (a node within ``NEAR_NODE`` of an element of it is moved there), and inboard
    of the first and outboard of the last web end no element longer than ``OPEN_ELEMENT`` of
    ``chord(z)`` at its inboard end. A blade with no web keeps the equal elements. Then a node
    at each ply drop of ``drops`` that counts (``with_drops``)."""
    z = _web_nodes(z0, z1, elements, webs, chord)
    if drops is None or len(drops) == 0:
        return z
    return with_drops(z, drops, (z1 - z0) / elements, np.asarray(webs, dtype=float))


def _web_nodes(z0: float, z1: float, elements: int, webs: np.ndarray, chord: Any) -> np.ndarray:
    z = np.linspace(z0, z1, elements + 1)
    step = (z1 - z0) / elements
    inside = [float(w) for w in webs if z0 + NEAR_NODE * step < w < z1 - NEAR_NODE * step]
    for w in inside:
        i = int(np.argmin(np.abs(z - w)))
        if 0 < i < z.size - 1 and abs(z[i] - w) <= NEAR_NODE * step:
            z[i] = w
        else:
            z = np.sort(np.append(z, w))
    if not inside:
        return z
    out = [float(z[0])]
    for a, b in pairwise(z):
        parts = 1
        if b <= inside[0] or a >= inside[-1]:
            parts = max(1, int(np.ceil((b - a) / (OPEN_ELEMENT * float(chord(a))) - 1e-9)))
        out += list(np.linspace(a, b, parts + 1)[1:])
    return np.array(out)


def mean_turn(moments: np.ndarray, warping: int, modes: int) -> np.ndarray:
    """What one unit of ``[v, w, theta_x, a_1 .. a_modes]`` turns a section by about ``x`` on
    average over its walls' length: ``0, 0, 1`` and each mode's own mean turn.

    ``moments`` are the section model's ``SectionAnalysis.gbt_moments`` (the moments of each
    field's three displacements over the walls, against 1, y, z, y y, y z, z z and higher
    monomials of the scaled section coordinates), ``warping`` its ``gbt_sv_modes``; the fit is
    the least-squares rigid motion of the section, as the shell's stations are read.
    """
    w = np.asarray(moments, dtype=float)
    v = w.shape[1] // 3  # the columns of the second displacement; the third follows
    z = 2 * v
    length = w[1, v]
    sy, sz, syy, _, szz = w[1, v + np.arange(1, 6)]
    # y = cy + hy y', z = cz + hz z'; the row of theta_x holds (v, w) = (-z, y)
    hy, cy = np.linalg.solve([[sy, length], [syy, sy]], [w[3, z], w[3, z + 1]])
    hz, cz = np.linalg.solve([[sz, length], [szz, sz]], [-w[3, v], -w[3, v + 2]])
    rows = np.r_[1, 2, 3, 6 + warping:6 + warping + modes]
    d = w[rows]
    a = np.array([d[:, v], d[:, z],
                  cy * d[:, z] + hy * d[:, z + 1] - cz * d[:, v] - hz * d[:, v + 2]])
    turn = np.asarray(np.linalg.solve(a[:, :3], a)[2], dtype=float)
    if not np.allclose(turn[:3], (0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(f"a rigid section does not turn as itself: {turn[:3]}")
    return turn


def write_job(blade: Blade, options: BeamOptions, folder: Path) -> Any:
    """The 1d-fem job of ``blade`` in ``folder``, without loads (``BladeBeamJob``)."""
    from onedfem.interfaces.blade.blade_beam_job import blade_beam_job

    kind: dict[str, Any] = dict(element_type=TIMOSHENKO, taper=False)
    if options.distortion:
        kind = dict(element_type=GBT, taper="shape", gbt_modes=options.gbt_modes,
                    walls_around=options.walls_around)
    if options.junctions:
        kind["junctions"] = "faces"
    stations = blade.geometry.stations
    at, chords = [s.z for s in stations], [s.chord for s in stations]
    nodes = span_nodes(float(at[0]), float(at[-1]), options.elements, web_ends(blade),
                       lambda z: np.interp(z, at, chords), ply_drops(blade))
    return blade_beam_job(str(folder), blade.geometry, {}, z_nodes=nodes.tolist(),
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
    turns = _mode_turns(sections, model.elements, z.size)
    for name, values in unknowns.items():
        nodal = values.reshape(out["z"].size, -1)
        out[f"u_{name}"] = nodal
        out[f"motion_{name}"] = np.array([b_to_job(row[:6]) for row in nodal])  # its own inverse
        extra = 0.0 if turns is None else np.sum(turns * nodal[:, -turns.shape[1]:], axis=1)
        out[f"turn_{name}"] = out[f"motion_{name}"][:, 5] - extra  # B's Z is the job's -x
    return out


def _mode_turns(sections: Any, elements: dict[str, Any], nodes: int) -> np.ndarray | None:
    """``(nodes, 2 modes)`` the mean turn about the job's ``x`` of each node's last unknowns
    ``[a_1, a_1', ..]``, the mean of the elements at the node; ``None`` without section modes."""
    counts = elements.get("gbt_modes")
    modes = 0 if counts is None else int(np.max(counts))
    if modes == 0:
        return None
    out, share = np.zeros((nodes, 2 * modes)), np.zeros(nodes)
    for e, section in enumerate(sections):
        turn = mean_turn(section.gbt_moments, section.gbt_sv_modes, modes)[3:]
        out[e:e + 2, 0::2] += turn
        share[e:e + 2] += 1.0
    return out / share[:, None]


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
