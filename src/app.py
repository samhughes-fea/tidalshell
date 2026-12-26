"""Composition root: wires concrete collaborators into the orchestrators.

``BladeModelBuilder`` and ``ModelExporter`` only depend on the injected collaborators;
``create_builder`` / ``create_exporter`` / ``create_solver`` are the single place that
chooses implementations. The production solver for the kernel mesh is shell-fem.
The station-network blade geometry is gone. Gmsh remains the comparison remesher
of the kernel shell.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .blade import BladeDagAssembler
from .blade.airfoil import BladeGeometry
from .composite.materials import LayupLibrary
from .composite.properties import ElementProperties, density_as_nsm
from .core.errors import TopologyError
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
from .params import ModelParams
from .section.props import SectionProperties, blade_axes
from .solvers.runner import NASTRAN_DIALECT, SolverDialect
from .structure import StructureDag, SweptBody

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
    geometry: SweptBody
    library: LayupLibrary
    dag: StructureDag
    #: empty: the station-network extract is gone
    networks: list[Any]
    topology: Any
    mesh: ShellMesh
    axes: MaterialAxes
    properties: ElementProperties
    quality: QualityMetrics
    timings: dict[str, float] = field(default_factory=dict)
    from_cache: bool = False
    #: the trailing-edge wedge is gone; bond and core stay materials, not shell geometry
    residual: None = None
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
    def blade(self) -> BladeGeometry:
        """The body as a rotor blade (for rotor loads, blade axes, hydrodynamics)."""
        if not isinstance(self.geometry, BladeGeometry):
            raise TypeError(f"{type(self.geometry).__name__} is not a rotor blade")
        return self.geometry

    @property
    def hub_center(self) -> tuple[float, float, float]:
        """Rotor axis point (RFORCE grid) for a blade; the sweep origin otherwise."""
        return (0.0, 0.0, -float(getattr(self.geometry, "hub_radius", 0.0)))

    def section_properties(self) -> list[SectionProperties]:
        """Empty. Section integrals of the station network are gone with that geometry."""
        return []


def apply_preset(params: ModelParams, preset: str) -> ModelParams:
    fc, fs = MESH_PRESETS[preset]
    m = params.mesh
    return replace(params, mesh=replace(m, chord_element_size=m.chord_element_size * fc,
                                        span_element_size=m.span_element_size * fs))


class StructureDomain(Protocol):
    """A structure family: turns parameters into a swept body and its structure DAG."""

    def geometry(self, params: ModelParams) -> SweptBody: ...

    def assemble(self, geometry: SweptBody, library: LayupLibrary,
                 params: ModelParams) -> StructureDag: ...

    def topology_key(self, params: ModelParams) -> str:
        """Hash of everything that changes the mesh (the mesh cache key)."""
        ...


@dataclass
class BladeDomain:
    """The rotor-blade structure family (``params.blade`` + ``params.structure``)."""

    assembler: BladeDagAssembler = field(default_factory=BladeDagAssembler)

    def geometry(self, params: ModelParams) -> SweptBody:
        return geometry_from_params(params.blade)

    def assemble(self, geometry: SweptBody, library: LayupLibrary,
                 params: ModelParams) -> StructureDag:
        return self.assembler.assemble(geometry, library, params.structure)  # type: ignore[arg-type]

    def topology_key(self, params: ModelParams) -> str:
        return params.topology_hash()



@dataclass
class BladeModelBuilder:
    """Parametric blade -> kernel shell mesh with partition properties.

    ``kernel_mesh=False`` is the Gmsh comparison remesh of the same kernel
    geometry. The station-network mesher is not available.
    """

    domain: StructureDomain
    kernel_mesh: bool = True
    workers: int = 1

    def build(self, params: ModelParams) -> BladeModel:
        if not isinstance(self.domain, BladeDomain):
            raise TopologyError(
                "the station-network mesher is gone; a blade is built from the kernel "
                "shell, or from the Gmsh comparison remesh of that shell")
        return self._from_kernel_geometry(params, comparison=not self.kernel_mesh)

    def _from_kernel_geometry(self, params: ModelParams, *, comparison: bool) -> BladeModel:
        """Partition PCOMPs on a kernel-geometry mesh. Nodes stay on the skin
        mid-surface. Cap eccentricity is PCOMP ``Z0``. No station network."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        geometry = self.domain.geometry(params)
        own = getattr(self.domain, "library", None)
        library = own(params) if callable(own) else library_from_params(params)
        dag = self.domain.assemble(geometry, library, params)
        timings["dag"] = time.perf_counter() - t0
        h = min(params.mesh.chord_element_size, params.mesh.span_element_size)
        t = time.perf_counter()
        blade = kernel_blade_from_params(params, library)
        station = params.mesh.laminate_station
        if comparison:
            part = comparison_shell_mesh(blade, element_size=h)
        else:
            part = KernelShellGeometry(blade, laminate_station=station).shell_mesh(element_size=h)
        mesh, parent = mesh_from_kernel(part, dag.table, params.structure)
        timings["mesh"] = time.perf_counter() - t
        kind = "comparison" if comparison else "kernel"
        log.info("%s mesh: %d elements, %d triangles (%.0f s)", kind, mesh.n_elements,
                 int(mesh.is_tri.sum()), timings["mesh"])
        t = time.perf_counter()
        axes = MaterialAxisCalculator(
            geometry, dag.table, KernelShellGeometry(blade).chord_directions).compute(mesh)
        book = getattr(blade, "partition_stacks", None)
        props = properties_from_kernel(
            part, mesh, parent, library, dag.table, params.structure, axes.theta_deg,
            None if book is None else book.plies)
        q = quality(mesh)
        over = aspect_warnings(mesh, q)
        if over.size:
            log.warning("%d %s-mesh quads above aspect ratio %g", over.size, kind, ASPECT_GATE)
        timings["properties"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return BladeModel(params, geometry, library, dag, [], None, mesh, axes,
                          props, q, timings, False, None,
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
    """Blade: centrifugal (operating speed) + gravity (+ hydrodynamic if given) + combined.
    Other bodies: gravity (+ ``extra``) + combined."""
    a = model.params.aero
    if not isinstance(model.geometry, BladeGeometry):
        loads = [GravityLoad(a.gravity), *extra]
        if not extra:
            return loads
        return [*loads, CombinedLoad((SID_GRAVITY, *(sc.load_set for src in extra
                                                      for sc in src.subcases())))]
    r_tip = model.blade.hub_radius + model.blade.span
    omega = a.tsr * a.velocity / r_tip
    hub_grid = model.mesh.n_nodes + 1
    loads = [CentrifugalLoad(omega, hub_grid), GravityLoad(a.gravity)]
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
        sec = model.section_properties()
        extra: dict[str, object] = {
            "hashes": {"topology": model.params.topology_hash(),
                       "property": model.params.property_hash()},
            "quality": quality_summaries(model),
            "timings_s": model.timings,
            "section_properties": [vars(s) for s in sec],
        }
        if sec and isinstance(model.geometry, BladeGeometry):
            extra["blade_axes"] = blade_axes(sec, model.geometry)
        written["model.json"] = self.sidecar.write(
            out / "model.json", model.mesh, model.properties, model.dag.table, model.topology,
            model.networks, masses, extra)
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


def create_builder(cache_dir: str | Path | None = None, workers: int = 1,
                   gmsh_verbosity: int = 0, domain: StructureDomain | None = None,
                   kernel_mesh: bool = True) -> BladeModelBuilder:
    """Default wiring. A blade's production mesh is the kernel shell.

    ``kernel_mesh=False`` is the Gmsh comparison remesh of that same geometry.
    ``cache_dir`` and ``gmsh_verbosity`` belonged to the station-network mesher
    and are ignored.
    """
    del cache_dir, gmsh_verbosity
    return BladeModelBuilder(
        domain=domain or BladeDomain(),
        kernel_mesh=kernel_mesh,
        workers=workers,
    )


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

