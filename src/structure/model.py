"""Thin-walled structures as implicit contributions (domain-free).

A structure is a closed body (its outer mould line, OML) swept along a path, whose wall is a
laminate and which may carry internal members. Feature builders turn domain parameters into
*contributions*:

* :class:`WallContribution` — part of the wall laminate: the base laminate (covering the
  whole wall) or a partition adding its own plies inside a footprint. :func:`wall_fields`
  turns them into one :class:`~tidalshell.composite.laminate.WallLaminate` (ply footprints) from
  which the thickness field ``T``, the wall reference surface ``phi_OML + T / 2``, the cavity
  ``phi_OML + T`` and the partition regions all derive;
* :class:`BranchContribution` — an internal member with its own mid-surface that meets the
  wall (webs, stiffeners): a mid-surface field plus a mask restricting where it is valid;
* :class:`RegionContribution` — volume-only features (bonds, cores) for tagging and mass;
* :class:`RibContribution` — a transverse member at a sweep station (rib, bulkhead, frame).

:class:`StructureAssembler` combines them into a :class:`StructureDag` with the hard OML
clip ``phi = max(phi_OML, phi_structure_raw)``. Domain vocabulary (chords, suction sides,
trailing edges) belongs to adapters such as :mod:`tidalshell.blade`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..composite.laminate import WallLaminate, WallPartition
from ..composite.materials import LayupLibrary, LayupThicknessLaw
from ..core.errors import ParameterError
from ..core.laws import ScaledLaw, ZLaw
from ..core.types import FeatureClass, FeatureSpec, FloatArray, JunctionPolicy
from ..kernel.base import SDFNode
from ..kernel.leaves import HalfSpaceSDF, OffsetSDF
from ..kernel.nodes import (
    ComplementNode,
    FieldOffsetNode,
    MaxNode,
    PriorityUnionNode,
    SweepNode,
    TagNode,
    TrimNode,
)
from ..kernel.paths import SweepPath

PRIORITY = {
    FeatureClass.CORE: 5,
    FeatureClass.SKIN: 10,
    FeatureClass.SPAR_CAP: 20,
    FeatureClass.WEB: 30,
    FeatureClass.STRINGER: 30,
    FeatureClass.RIB: 40,
    FeatureClass.BONDLINE: 50,
}


class SweptBody(Protocol):
    """A closed body swept along a path: its sections are planes of constant sweep
    coordinate ``z``."""

    @property
    def span(self) -> float:
        """Length of the sweep (sections exist for ``0 <= z <= span``)."""

    def section_polygon(self, z: float) -> FloatArray:
        """Outer mould line at ``z`` (closed polygon, global x/y)."""

    def local_section(self, z: float) -> FloatArray:
        """Outer mould line at ``z`` in the section frame of :meth:`path`."""

    def path(self) -> SweepPath:
        """The sweep path (section frame along ``z``)."""

    def section_keypoints(self) -> tuple[tuple[str, tuple[float, float]], ...]:
        """Named extremal points of the wall loop as section-frame directions. The first is
        the loop seam (the loop starts there; it is solved exactly, so a sharp closure is
        found where it really is); a second one, if given, splits the loop into two sides
        (``upper`` = the arc from the seam to it)."""

    def section_corners(self, z: float) -> tuple[tuple[str, FloatArray], ...]:
        """Named outer-mould-line corners of a blunt trailing edge at ``z`` (empty when the
        section closes sharp). Optional: bodies without a blunt edge omit this or return
        ``()``. The extractor turns each into a wall mid-surface key when the mid-surface
        base between them is long enough; the first name is the seam, the rest become
        ``corner:<name>`` keys."""


# ----------------------------------------------------------------------------- table
@dataclass
class FeatureTable:
    """Registry of feature specs; the DAG metadata is an index into this table."""

    specs: list[FeatureSpec] = field(default_factory=list)

    def add(self, name: str, feature_class: FeatureClass, layup: str,
            junction: JunctionPolicy = JunctionPolicy.SHARED,
            priority: int | None = None) -> FeatureSpec:
        if any(s.name == name for s in self.specs):
            raise ParameterError(f"duplicate feature name {name!r}")
        spec = FeatureSpec(len(self.specs), name, feature_class, layup,
                           PRIORITY[feature_class] if priority is None else priority, junction)
        self.specs.append(spec)
        return spec

    def __getitem__(self, fid: int) -> FeatureSpec:
        return self.specs[fid]

    def by_name(self, name: str) -> FeatureSpec:
        for s in self.specs:
            if s.name == name:
                return s
        raise KeyError(name)

    def __iter__(self) -> Iterator[FeatureSpec]:
        return iter(self.specs)

    def __len__(self) -> int:
        return len(self.specs)


# ----------------------------------------------------------------------------- contributions
@dataclass(frozen=True)
class WallContribution:
    """Part of the wall laminate.

    The base wall (``footprint`` None) covers the whole wall. A partition adds its own plies
    inside ``footprint`` (membership field, negative inside); ``depth`` is its in-surface
    distance field (negative inside, measured along the wall) and ``half_width`` the
    half-width of the widest ply, which set the staggered ply edges.
    """

    spec: FeatureSpec
    thickness: ZLaw  # full laminate thickness (base plies included for partitions)
    footprint: SDFNode | None = None
    depth: SDFNode | None = None
    half_width: ZLaw | None = None


@dataclass(frozen=True)
class BranchContribution:
    """An internal member: mid-surface ``mid`` and material ``region``.

    ``side`` restricts it to one side of the section's local x-axis (+1 positive y, -1
    negative y, 0 both); ``depth`` bounds how far it stands off the wall (stiffeners), in
    which case it has a ``free_end``. ``extent`` is the sweep interval ``(z_start, z_end)``
    the member occupies (None: the whole sweep); its ends are topology events: forced
    stations, where the member ends on a station curve, beyond which its trace on the
    wall is kept as key points so the section topology does not change.
    """

    spec: FeatureSpec
    mid: SDFNode
    region: SDFNode
    thickness: ZLaw
    side: int = 0
    depth: ZLaw | None = None
    free_end: bool = False
    extent: tuple[float, float] | None = None
    #: the member's own laminate (``stacks(points)``) when its layup is not a library
    #: layup (e.g. a windIO web whose layers vary continuously along the span)
    laminate: object | None = None

    def present(self, z: float, tol: float = 1e-9) -> bool:
        return self.extent is None or self.extent[0] - tol <= z <= self.extent[1] + tol


@dataclass(frozen=True)
class RegionContribution:
    """Volume feature. ``tag_region`` (default ``region``) selects tagged elements."""

    spec: FeatureSpec
    region: SDFNode
    tag_tolerance: float = 0.0
    tag_classes: tuple[FeatureClass, ...] = (FeatureClass.SKIN, FeatureClass.SPAR_CAP)
    tag_region: SDFNode | None = None

    @property
    def tagger_field(self) -> SDFNode:
        return self.region if self.tag_region is None else self.tag_region


@dataclass(frozen=True)
class RibContribution:
    """A transverse member (rib, bulkhead, frame) lying in the section plane at ``z``."""

    spec: FeatureSpec
    z: float
    region: SDFNode
    #: the member's own laminate (``stacks(points)``) when its layup is not a library layup
    laminate: object | None = None


Contribution = WallContribution | BranchContribution | RegionContribution | RibContribution


@dataclass(frozen=True)
class BuildContext:
    """What every builder may use; builders must not mutate anything but ``table``.
    Adapters subclass it to add their own parameters."""

    geometry: SweptBody
    oml: SDFNode
    library: LayupLibrary
    table: FeatureTable
    ramp_ratio: float = 20.0
    #: a prebuilt wall laminate (``thickness(points)``, ``stacks(points)``, ``base``) used
    #: instead of composing one from the wall contributions' layups (e.g. windIO layers)
    wall_laminate: object | None = field(default=None, kw_only=True)
    #: depth of the wall's reference (node) surface below the OML, as a fraction of the
    #: local laminate thickness: 0.5 the mid-surface, 0 the OML itself
    wall_reference: float = field(default=0.5, kw_only=True)

    def thickness(self, layup: str) -> LayupThicknessLaw:
        return LayupThicknessLaw(self.library.layup(layup))


class FeatureBuilder(ABC):
    """Open/closed extension point: add a feature type by subclassing."""

    @abstractmethod
    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        """Return this builder's contributions (``prior`` holds earlier builders' output)."""


@dataclass
class FeatureRegistry:
    """Ordered builders; builders joining other features must come after them."""

    builders: list[FeatureBuilder] = field(default_factory=list)

    def register(self, builder: FeatureBuilder) -> FeatureRegistry:
        self.builders.append(builder)
        return self


# ----------------------------------------------------------------------------- wall
@dataclass(frozen=True)
class WallFields:
    """Everything derived from the wall contributions' ply footprints."""

    laminate: Any  # WallLaminate, or a prebuilt laminate with the same interface
    reference: FieldOffsetNode  # phi_OML + T/2: the wall mid-surface (reference surface)
    cavity: FieldOffsetNode  # phi_OML + T: negative in the hollow inside the laminate
    regions: tuple[SDFNode, ...]  # material region of each wall contribution (in order)
    meta: PriorityUnionNode  # partition membership on the wall


def wall_fields(oml: SDFNode, walls: Sequence[WallContribution], library: LayupLibrary,
                ramp_ratio: float, laminate: object | None = None,
                reference: float = 0.5) -> WallFields:
    """Laminate, reference surface, cavity and partition regions of the wall.

    The reference surface is the OML offset inwards by half the local laminate thickness,
    so it is distance-like everywhere (well-conditioned for projection) and, where the
    section is thinner than the laminate, it closes short of the tip by construction
    instead of running out along the medial axis.
    """
    lam: Any
    if laminate is not None:
        lam = laminate
    else:
        base = [w for w in walls if w.footprint is None]
        if len(base) != 1:
            raise ParameterError("the wall needs exactly one base laminate (a wall feature "
                                 "without footprint, e.g. the skin)")
        parts = []
        for w in walls:
            if w.footprint is None:
                continue
            if w.depth is None or w.half_width is None:
                raise ParameterError(f"wall partition {w.spec.name!r} needs depth and "
                                     "half_width")
            parts.append(WallPartition(w.spec.id, library.layup(w.spec.layup), w.footprint,
                                       w.depth, w.half_width))
        lam = WallLaminate(library.layup(base[0].spec.layup), parts, ramp_ratio)
    if not 0.0 <= reference <= 1.0:
        raise ParameterError(f"wall reference fraction must lie in [0, 1], got {reference}")
    ref_surface = FieldOffsetNode(oml, lam.thickness, reference)
    cavity = FieldOffsetNode(oml, lam.thickness, 1.0)
    envelope = ComplementNode(cavity)  # negative within the laminate depth below the OML
    regions: list[SDFNode] = []
    labels: list[SDFNode] = []
    for w in walls:
        r = envelope if w.footprint is None else MaxNode(envelope, w.footprint)
        regions.append(TagNode(TrimNode(r, oml), w.spec.id))
        labels.append(TagNode(r, w.spec.id))
    # the wall a point belongs to is the highest-priority footprint containing it through
    # the laminate depth; the OML clip plays no part in it (on the OML every clipped region
    # is zero, and an OML-referenced wall would be labelled by round-off)
    meta = PriorityUnionNode(labels, [w.spec.priority for w in walls])
    return WallFields(lam, ref_surface, cavity, tuple(regions), meta)


# ----------------------------------------------------------------------------- DAG
@dataclass(frozen=True)
class BranchField:
    """Mid-surface field of a branch feature restricted to ``mask < 0``."""

    contribution: BranchContribution
    mask: SDFNode

    @property
    def spec(self) -> FeatureSpec:
        return self.contribution.spec


@dataclass(frozen=True)
class StructureDag:
    """The assembled structure: every field the extraction pipeline consumes."""

    geometry: SweptBody
    table: FeatureTable
    oml: SDFNode
    wall_mid: FieldOffsetNode
    wall_meta: SDFNode
    cavity: SDFNode
    structure: SDFNode
    walls: tuple[WallContribution, ...]
    branches: tuple[BranchField, ...]
    regions: tuple[RegionContribution, ...]
    ribs: tuple[RibContribution, ...]
    laminate: Any = None  # WallLaminate or a prebuilt wall laminate
    #: reference-surface depth of the wall below the OML (fraction of its thickness)
    wall_reference: float = 0.5

    @property
    def member_laminates(self) -> dict[int, Any]:
        """Feature id -> laminate of members that carry their own (not a library layup)."""
        out = {bf.spec.id: bf.contribution.laminate for bf in self.branches
               if bf.contribution.laminate is not None}
        out.update({r.spec.id: r.laminate for r in self.ribs if r.laminate is not None})
        return out

    def _extent_ends(self, i: int) -> tuple[float, ...]:
        span = self.geometry.span
        return tuple(sorted({bf.contribution.extent[i] for bf in self.branches
                             if bf.contribution.extent is not None
                             and 0.0 < bf.contribution.extent[i] < span}))

    @property
    def member_starts(self) -> tuple[float, ...]:
        """Sweep positions where a member starts inside the sweep (a zone starts there)."""
        return self._extent_ends(0)

    @property
    def member_ends(self) -> tuple[float, ...]:
        """Sweep positions where a member ends inside the sweep (a zone ends there)."""
        return self._extent_ends(1)

    @property
    def events(self) -> tuple[float, ...]:
        """All topology events (member starts and ends): forced mesh stations."""
        return tuple(sorted({*self.member_starts, *self.member_ends}))


class StructureAssembler:
    """Runs the builders on a context and assembles the structure DAG."""

    def __init__(self, registry: FeatureRegistry) -> None:
        self.registry = registry

    def assemble(self, ctx: BuildContext) -> StructureDag:
        oml = ctx.oml
        contributions: list[Contribution] = []
        for builder in self.registry.builders:
            contributions.extend(builder.build(ctx, contributions))
        walls = tuple(c for c in contributions if isinstance(c, WallContribution))
        if not walls:
            raise ParameterError("the structure needs at least one wall feature")
        wf = wall_fields(oml, walls, ctx.library, ctx.ramp_ratio, ctx.wall_laminate,
                         ctx.wall_reference)
        cavity, wall_mid, wall_meta = wf.cavity, wf.reference, wf.meta
        wall_region = {w.spec.id: r for w, r in zip(walls, wf.regions, strict=True)}

        branches: list[BranchField] = []
        path = ctx.geometry.path()
        for c in contributions:
            if not isinstance(c, BranchContribution):
                continue
            masks: list[SDFNode] = [wall_mid]
            if c.depth is not None:
                masks.append(ComplementNode(OffsetSDF(wall_mid, ScaledLaw(c.depth, -1.0))))
            if c.side:
                masks.append(SweepNode(HalfSpaceSDF(0.0, -np.pi / 2 * c.side), path))
            mask = masks[0] if len(masks) == 1 else MaxNode(*masks, meta_from=0)
            branches.append(BranchField(c, mask))

        material = [wall_region[c.spec.id] if isinstance(c, WallContribution) else c.region
                    for c in contributions
                    if isinstance(c, WallContribution | BranchContribution | RibContribution
                                  | RegionContribution)]
        prio = [c.spec.priority for c in contributions]
        structure_raw = PriorityUnionNode(material, prio)
        clipped = TrimNode(structure_raw, oml)  # hard constraint: clip to the OML
        return StructureDag(
            geometry=ctx.geometry, table=ctx.table, oml=oml, wall_mid=wall_mid,
            wall_meta=wall_meta, cavity=cavity, structure=clipped, walls=walls,
            branches=tuple(branches),
            regions=tuple(c for c in contributions if isinstance(c, RegionContribution)),
            ribs=tuple(sorted((c for c in contributions if isinstance(c, RibContribution)),
                              key=lambda r: r.z)),
            laminate=wf.laminate, wall_reference=ctx.wall_reference,
        )
