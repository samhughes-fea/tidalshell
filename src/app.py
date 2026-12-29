"""Composition root: wires concrete collaborators into the orchestrators.

``BladeModelBuilder`` and ``ModelExporter`` only depend on the injected collaborators;
``create_builder`` / ``create_exporter`` / ``create_solver`` are the single place that
chooses implementations. The production solver for the kernel mesh is shell-fem.
Gmsh is the comparison remesher of the kernel shell.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .blade import blade_features
from .blade.planform import BladePlanform
from .composite.layups import LayupLibrary
from .composite.properties import ElementProperties, density_as_nsm
from .core.features import FeatureTable
from .core.interfaces import LoadCaseSource, ShellGeometry
from .core.types import AnyArray, FloatArray
from .export.bdf import BdfDeck, ExportModel, node_masses
from .export.ccx import CcxDeckWriter, ccx_load_cases
from .export.sidecar import SidecarWriter
from .factories import geometry_from_params, library_from_params
from .geometry import KernelShellGeometry, kernel_blade_from_params, kernel_blade_from_windio
from .geometry.comparison import comparison_shell_mesh
from .geometry.production import mesh_from_kernel, properties_from_kernel
from .io.windio import WindIOBlade
from .loads.cards import (
    SID_CENTRIFUGAL,
    SID_GRAVITY,
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
)
from .mesh.axes import ChordDirections, MaterialAxes, MaterialAxisCalculator
from .mesh.edges import unique_edges
from .mesh.quality import ASPECT_GATE, QualityMetrics, aspect_warnings, quality
from .mesh.shell import ShellMesh
from .params import ModelParams, StructureParams
from .solvers.runner import NASTRAN_DIALECT, SolverDialect

if TYPE_CHECKING:
    from .solvers.contract import SolverRegistry
    from .solvers.shell import ShellSolver
    from .solvers.shellfem import ShellFemRunner

log = logging.getLogger(__name__)

MESH_PRESETS: dict[str, tuple[float, float]] = {
    # (chord element size, span element size) multipliers relative to MeshParams
    "coarse": (1.6, 1.6),
    "default": (1.0, 1.0),
    "medium": (0.7, 0.7),
    "fine": (0.45, 0.45),
}


@dataclass
class BladeModel:
    """Everything produced by one build."""

    params: ModelParams
    geometry: BladePlanform
    library: LayupLibrary
    #: the member and laminate each element's ``mesh.feature`` id stands for
    features: FeatureTable
    mesh: ShellMesh
    axes: MaterialAxes
    properties: ElementProperties
    quality: QualityMetrics
    timings: dict[str, float] = field(default_factory=dict)
    #: kernel shell of the production mesh. Absent on the Gmsh comparison remesh.
    kernel_shell: object | None = None
    #: parent kernel element of each shell element in ``mesh`` (same index as ``kernel_shell``)
    kernel_parent: AnyArray | None = None
    #: kernel blade the mesh was cut from. Its stations carry chord, twist and aerofoil.
    kernel_blade: object | None = None

    def midside_nodes(self) -> FloatArray:
        """Deprecated: nothing reads it. Chord mid-points of the unique edges, in
        :func:`unique_edges` order."""
        warnings.warn("BladeModel.midside_nodes is deprecated: use mesh.edges.unique_edges",
                      DeprecationWarning, stacklevel=2)
        uniq, _ = unique_edges(self.mesh)
        mid: FloatArray = 0.5 * (self.mesh.xyz[uniq[:, 0]] + self.mesh.xyz[uniq[:, 1]])
        return mid

    @property
    def blade(self) -> BladePlanform:
        """The outer shape (same object as ``geometry``)."""
        return self.geometry

    @property
    def hub_center(self) -> tuple[float, float, float]:
        """Rotor axis point (RFORCE grid)."""
        return (0.0, 0.0, -float(self.geometry.hub_radius))


def apply_preset(params: ModelParams, preset: str) -> ModelParams:
    fc, fs = MESH_PRESETS[preset]
    m = params.mesh
    return replace(params, mesh=replace(m, chord_element_size=m.chord_element_size * fc,
                                        span_element_size=m.span_element_size * fs))


def _say_default_ribs(structure: StructureParams) -> None:
    """Log the ribs a blade has only because its parameters name none.

    The default is told from the same two ribs written out by identity: a
    parameter that is left out keeps the class's own tuple.
    """
    if structure.ribs is StructureParams.ribs:
        ribs = ", ".join(f"{r.name} at {r.z:g} m (layup {r.layup})" for r in structure.ribs)
        log.warning("the parameters name no ribs: added the default %s; "
                    "give an empty list of ribs for none", ribs)


@dataclass
class BladeModelBuilder:
    """Parametric blade -> kernel shell mesh with partition properties.

    ``kernel_mesh=False`` is the Gmsh comparison remesh of the same kernel
    geometry.
    """

    kernel_mesh: bool = True
    workers: int = 1

    def build(self, params: ModelParams) -> BladeModel:
        """Partition PCOMPs on a kernel-geometry mesh. Nodes stay on the skin
        mid-surface. Cap eccentricity is PCOMP ``Z0``."""
        comparison = not self.kernel_mesh
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        geometry = geometry_from_params(params.blade)
        library = library_from_params(params)
        features = blade_features(params.structure, params.blade.span)
        _say_default_ribs(params.structure)
        h = min(params.mesh.chord_element_size, params.mesh.span_element_size)
        t = time.perf_counter()
        blade = kernel_blade_from_params(params, library)
        station = params.mesh.laminate_station
        if comparison:
            part = comparison_shell_mesh(blade, element_size=h)
        else:
            part = KernelShellGeometry(blade, laminate_station=station).shell_mesh(element_size=h)
        mesh, parent = mesh_from_kernel(part, features, params.structure)
        timings["mesh"] = time.perf_counter() - t
        kind = "comparison" if comparison else "kernel"
        log.info("%s mesh: %d elements, %d triangles (%.0f s)", kind, mesh.n_elements,
                 int(mesh.is_tri.sum()), timings["mesh"])
        t = time.perf_counter()
        axes = MaterialAxisCalculator(
            geometry, features, KernelShellGeometry(blade).chord_directions).compute(mesh)
        book = getattr(blade, "partition_stacks", None)
        props = properties_from_kernel(
            part, mesh, parent, library, features, params.structure, axes.theta_deg,
            None if book is None else book.plies)
        q = quality(mesh)
        over = aspect_warnings(mesh, q)
        if over.size:
            log.warning("%d %s-mesh quads above aspect ratio %g", over.size, kind, ASPECT_GATE)
        timings["properties"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return BladeModel(params, geometry, library, features, mesh, axes,
                          props, q, timings,
                          None if comparison else part, None if comparison else parent,
                          kernel_blade=blade)

def transverse_chord(model: BladeModel) -> ChordDirections | None:
    """The kernel's twisted chord for the rib and tip-closure 0 deg axis of ``model``.

    Pass it to :class:`MaterialAxisCalculator` when recomputing ``model``'s axes, so they
    match ``model.axes``. None on a model without a kernel blade.
    """
    blade = model.kernel_blade
    return None if blade is None else KernelShellGeometry(blade).chord_directions


def default_loads(model: BladeModel, extra: Sequence[LoadCaseSource] = ()
                  ) -> list[LoadCaseSource]:
    """Blade: centrifugal (operating speed) + gravity (+ hydrodynamic if given) + combined."""
    a = model.params.aero
    r_tip = model.blade.hub_radius + model.blade.span
    omega = a.tsr * a.velocity / r_tip
    hub_grid = model.mesh.n_nodes + 1
    loads: list[LoadCaseSource] = [CentrifugalLoad(omega, hub_grid), GravityLoad(a.gravity)]
    loads.extend(extra)
    sets = [SID_CENTRIFUGAL, SID_GRAVITY, *(sc.load_set for src in extra
                                           for sc in src.subcases())]
    loads.append(CombinedLoad(tuple(sets)))
    return loads


def quality_summaries(model: BladeModel) -> dict[str, object]:
    """Element quality of the mesh's quads, and how many exceed the aspect gate."""
    if not model.mesh.n_elements:
        return {}
    if model.mesh.is_tri.any():  # quality rows are the quads only: no element mask
        return dict(model.quality.summary())
    out: dict[str, object] = dict(model.quality.summary())
    out["aspect_warnings"] = int(aspect_warnings(model.mesh, model.quality).size)
    return out


@dataclass
class ModelExporter:
    deck: BdfDeck = field(default_factory=BdfDeck)
    sidecar: SidecarWriter = field(default_factory=SidecarWriter)
    dialect: SolverDialect = NASTRAN_DIALECT

    def export(self, model: BladeModel, out_dir: str | Path,
               loads: Sequence[LoadCaseSource] | None = None,
               only: Sequence[str] | None = None) -> dict[str, Path]:
        out = Path(out_dir)
        props = (density_as_nsm(model.properties) if self.dialect.mass_as_nsm
                 else model.properties)
        deck = replace(self.deck, inline_includes=self.dialect.inline_includes,
                       extra_params=(*self.deck.extra_params, *self.dialect.extra_params))
        em = ExportModel(model.mesh, props, model.hub_center, model.params.name)
        written = deck.write(em, out, default_loads(model) if loads is None else loads, only)
        masses = node_masses(model.mesh, model.properties)
        extra: dict[str, object] = {
            "hashes": {"topology": model.params.topology_hash(),
                       "property": model.params.property_hash()},
            "quality": quality_summaries(model),
            "timings_s": model.timings,
        }
        written["model.json"] = self.sidecar.write(
            out / "model.json", model.mesh, model.properties, model.features, masses, extra)
        return written


@dataclass
class CcxExporter:
    """Writes ``model.inp`` for CalculiX from the same mesh, properties and load sources as
    the Nastran export (:func:`ccx_load_cases` translates the sources)."""

    writer: CcxDeckWriter = field(default_factory=CcxDeckWriter)
    #: deprecated and without effect: mid-side nodes are on the chords either way
    curved: bool | None = None

    def __post_init__(self) -> None:
        if self.curved is not None:
            warnings.warn("CcxExporter(curved=...) is deprecated: it has no effect",
                          DeprecationWarning, stacklevel=3)

    def export(self, model: BladeModel, out_dir: str | Path,
               loads: Sequence[LoadCaseSource] | None = None, modal: bool = True,
               print_nodes: Sequence[int] = (), modal_print_nodes: Sequence[int] = ()
               ) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cases = ccx_load_cases(default_loads(model) if loads is None else loads,
                               model.hub_center)
        return self.writer.write(out / "model.inp", model.mesh, model.properties, model.axes,
                                 cases, modal, print_nodes, modal_print_nodes)


def create_builder(workers: int = 1, kernel_mesh: bool = True) -> BladeModelBuilder:
    """Default wiring. A blade's production mesh is the kernel shell.

    ``kernel_mesh=False`` is the Gmsh comparison remesh of that same geometry.
    """
    return BladeModelBuilder(kernel_mesh=kernel_mesh, workers=workers)


def create_solver() -> ShellFemRunner:
    """The production solver for the kernel mesh: shell-fem, on that mesh and its PCOMP.

    Nastran, MYSTRAN, CalculiX and Gmsh stay the benchmark set. They are not
    removed, and they still run from ``--solve mystran|nastran|calculix`` and
    from ``create_builder(kernel_mesh=False)``."""
    from .solvers.shellfem import ShellFemRunner

    return ShellFemRunner()


def create_shell_solvers() -> SolverRegistry[ShellSolver]:
    """Every shell solver behind one interface (``docs/solver_adapters.md``).

    ``create_shell_solvers().create("calculix", work_dir=...)`` gives a solver that takes
    a :class:`~tidalshell.solvers.shell.ShellCase` and returns a
    :class:`~tidalshell.solvers.shell.ShellResult`, the same for shell-fem, CalculiX and
    Nastran. The blade decks of ``create_exporter`` join this registry in step 3 of the
    plan."""
    from .solvers.shell import shell_solvers

    return shell_solvers()



def create_kernel_geometry(blade: object) -> ShellGeometry:
    """The implicit-geometry-kernel's geometry and mesh, beside the Gmsh stack above.

    ``blade`` is a kernel ``BladeGeometry`` (``create_kernel_geometry_from_params`` builds
    one from tidalshell parameters). ``BladeModelBuilder`` uses it for a blade's
    production mesh.
    """
    return KernelShellGeometry(blade)


def create_kernel_geometry_from_params(params: ModelParams) -> ShellGeometry:
    """The parametric blade ``params`` as the kernel's geometry (plan step T2)."""
    return KernelShellGeometry(kernel_blade_from_params(params, library_from_params(params)))


def create_kernel_geometry_from_windio(blade: WindIOBlade | str | Path) -> ShellGeometry:
    """A windIO blade (a file, or one already read) as the kernel's geometry (plan step
    T2): the file's webs and spar caps are handed to the kernel in arc positions."""
    return KernelShellGeometry(kernel_blade_from_windio(blade))

def create_exporter(dialect: SolverDialect = NASTRAN_DIALECT) -> ModelExporter:
    return ModelExporter(dialect=dialect)

