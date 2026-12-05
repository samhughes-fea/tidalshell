"""Blade adapter: blade structural parameters -> generic structure contributions.

Everything blade-specific lives here: positions as chord fractions measured from the pitch
axis, spar caps on the suction or pressure side, the trailing-edge bond, spanwise ribs. The
builders emit the domain-free contributions of :mod:`tidalshell.structure`, which the
generic assembler turns into a :class:`~tidalshell.structure.StructureDag`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from ..composite.materials import LayupLibrary
from ..core.errors import ParameterError
from ..core.laws import ChordOffsetLaw, ConstantLaw, ScaledLaw, ZLaw
from ..core.types import FeatureClass, JunctionPolicy
from ..kernel.base import SDFNode
from ..kernel.leaves import (
    HalfSpaceSDF,
    LoftedPolygonSDF,
    SlabSDF,
    SpanwiseSlabSDF,
    SweptProfileSDF,
)
from ..kernel.nodes import (
    AbsNode,
    MaxNode,
    MinNode,
    OffsetNode,
    SMinNode,
    SubNode,
    SweepNode,
    TagNode,
    TrimNode,
)
from ..params import StructureParams
from ..structure import (
    BranchContribution,
    BuildContext,
    Contribution,
    FeatureBuilder,
    FeatureRegistry,
    FeatureTable,
    RegionContribution,
    RibContribution,
    StructureAssembler,
    StructureDag,
    WallContribution,
    wall_fields,
)
from .airfoil import BladeGeometry

#: the blade's structure DAG is the generic one
BladeDag = StructureDag


@dataclass(frozen=True)
class BladeBuildContext(BuildContext):
    """Generic build context plus the blade's structural parameters."""

    structure: StructureParams = field(default_factory=StructureParams)

    @property
    def blade(self) -> BladeGeometry:
        return cast(BladeGeometry, self.geometry)

    def chord_x(self, fraction: ZLaw) -> ChordOffsetLaw:
        """Section-local x of a chord fraction (measured from the pitch axis)."""
        g = self.blade
        return ChordOffsetLaw(fraction, g.pitch_axis, g.chord)


def _blade(ctx: BuildContext) -> BladeBuildContext:
    if not isinstance(ctx, BladeBuildContext):
        raise TypeError("blade feature builders need a BladeBuildContext")
    return ctx


class SkinBuilder(FeatureBuilder):
    """The continuous outer skin laminate (the wall's base laminate)."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        layup = _blade(ctx).structure.skin_layup
        spec = ctx.table.add("skin", FeatureClass.SKIN, layup)
        return [WallContribution(spec, ctx.thickness(layup))]


class SparCapBuilder(FeatureBuilder):
    """Spar caps: wall partitions inside a chordwise band on one side of the chord."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _blade(ctx)
        out: list[Contribution] = []
        g = b.blade
        for cap in b.structure.caps:
            if cap.side not in ("suction", "pressure"):
                raise ParameterError(f"cap {cap.name}: side must be suction|pressure")
            sign = 1.0 if cap.side == "suction" else -1.0
            spec = ctx.table.add(cap.name, FeatureClass.SPAR_CAP, cap.layup)
            centre = b.chord_x(cap.center.to_law())
            width = cap.width.to_law()
            # membership: the chordwise band of the cap on its own side of the chord
            footprint = SweptProfileSDF(g.path(), centre, ScaledLaw(g.chord, 0.5 * sign),
                                        width, ScaledLaw(g.chord, 1.0), spec.id)
            # in-surface depth: chordwise distance inside the band edges only (the side
            # bound must not shorten the ply ramps where the wall nears the chord line)
            depth = SweptProfileSDF(g.path(), centre, ConstantLaw(0.0), width,
                                    ConstantLaw(1.0e3), spec.id)
            out.append(WallContribution(spec, ctx.thickness(cap.layup), footprint, depth,
                                        ScaledLaw(width, 0.5)))
        return out


class WebBuilder(FeatureBuilder):
    """Shear webs: oriented slabs whose mid-plane is the web mid-surface."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _blade(ctx)
        out: list[Contribution] = []
        for web in b.structure.webs:
            spec = ctx.table.add(web.name, FeatureClass.WEB, web.layup,
                                 JunctionPolicy(web.junction))
            t = ctx.thickness(web.layup)
            angle = np.radians(web.tilt_deg)
            offset = b.chord_x(web.position.to_law())
            path = ctx.geometry.path()
            mid = SweepNode(HalfSpaceSDF(offset, angle, spec.id), path)
            slab = SweepNode(SlabSDF(offset, ScaledLaw(t, 0.5), angle, spec.id), path)
            region: SDFNode = TrimNode(slab, ctx.oml)
            extent = None
            span = ctx.geometry.span
            z0, z1 = web.z_start, span if web.z_end is None else web.z_end
            if not 0.0 <= z0 < z1 <= span:
                raise ParameterError(f"web {web.name}: need 0 <= z_start < z_end <= span")
            if z0 > 0.0 or z1 < span:
                extent = (z0, z1)
                region = TrimNode(region, SpanwiseSlabSDF(0.5 * (z0 + z1), 0.5 * (z1 - z0),
                                                          spec.id))
            out.append(BranchContribution(spec, mid, region, t, extent=extent))
        return out


class StringerBuilder(FeatureBuilder):
    """Blade stringers: short branches normal to the chord standing off the inner skin."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _blade(ctx)
        out: list[Contribution] = []
        for st in b.structure.stringers:
            spec = ctx.table.add(st.name, FeatureClass.STRINGER, st.layup)
            t = ctx.thickness(st.layup)
            offset = b.chord_x(st.position.to_law())
            path = ctx.geometry.path()
            mid = SweepNode(HalfSpaceSDF(offset, 0.0, spec.id), path)
            slab = SweepNode(SlabSDF(offset, ScaledLaw(t, 0.5), 0.0, spec.id), path)
            side = 1 if st.side == "suction" else -1
            out.append(BranchContribution(spec, mid, TrimNode(slab, ctx.oml), t, side=side,
                                          depth=st.height.to_law(), free_end=True))
        return out


class RibBuilder(FeatureBuilder):
    """Ribs/bulkheads: spanwise slabs, meshed at forced stations."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _blade(ctx)
        out: list[Contribution] = []
        for rib in b.structure.ribs:
            if not 0.0 <= rib.z <= ctx.geometry.span:
                raise ParameterError(f"rib {rib.name} at z={rib.z} is outside the span")
            spec = ctx.table.add(rib.name, FeatureClass.RIB, rib.layup)
            t = ctx.thickness(rib.layup).scalar(rib.z)
            region = TrimNode(SpanwiseSlabSDF(rib.z, 0.5 * t, spec.id), ctx.oml)
            out.append(RibContribution(spec, rib.z, region))
        return out


class BondlineBuilder(FeatureBuilder):
    """Bondlines: trailing-edge bond and web/wall junction fillets (smooth-union residue)."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _blade(ctx)
        bond = b.structure.bond
        if not bond.enabled:
            return []
        g = b.blade
        out: list[Contribution] = []
        spec = ctx.table.add("te_bond", FeatureClass.BONDLINE, bond.layup)
        x_te = b.chord_x(ConstantLaw(1.0))
        box = SweptProfileSDF(g.path(), ScaledLaw(x_te, 1.0, -0.5 * bond.te_width),
                              ConstantLaw(0.0), ConstantLaw(bond.te_width), g.chord, spec.id)
        out.append(RegionContribution(spec, TrimNode(box, ctx.oml)))
        wall_contribs = [c for c in prior if isinstance(c, WallContribution)]
        if not wall_contribs:
            return out
        fields = wall_fields(ctx.oml, wall_contribs, ctx.library, ctx.ramp_ratio,
                             reference=ctx.wall_reference)
        wall = MinNode(*fields.regions)
        wall_mid = fields.reference
        for c in prior:
            if isinstance(c, BranchContribution) and c.spec.feature_class == FeatureClass.WEB:
                bspec = ctx.table.add(f"{c.spec.name}_bond", FeatureClass.BONDLINE, bond.layup)
                k = bond.web_fillet
                # adhesive volume: the residue of a smooth union (smin) over the hard union
                fillet = SubNode(SMinNode(c.region, wall, k), MinNode(c.region, wall))
                # tagging: elements within the fillet radius of the junction curve
                near = OffsetNode(MaxNode(AbsNode(c.mid), AbsNode(wall_mid)), k)
                out.append(RegionContribution(
                    bspec, TagNode(fillet, bspec.id), tag_tolerance=k,
                    tag_classes=(FeatureClass.SKIN, FeatureClass.SPAR_CAP, FeatureClass.WEB),
                    tag_region=near))
        return out


class CoreBuilder(FeatureBuilder):
    """Cavity filler (e.g. foam-filled tidal blades): no mid-surface, contributes mass."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        core = _blade(ctx).structure.core
        if not core.enabled:
            return []
        spec = ctx.table.add("core", FeatureClass.CORE, core.material)
        walls = [c for c in prior if isinstance(c, WallContribution)]
        if not walls:
            return []
        cavity = wall_fields(ctx.oml, walls, ctx.library, ctx.ramp_ratio).cavity
        webs = [c.region for c in prior if isinstance(c, BranchContribution)]
        region = SubNode(cavity, MinNode(*webs)) if webs else cavity
        return [RegionContribution(spec, TagNode(region, spec.id), tag_classes=())]


def default_registry() -> FeatureRegistry:
    """The blade builders in dependency order (bondline and core join earlier features)."""
    reg = FeatureRegistry()
    for b in (SkinBuilder(), SparCapBuilder(), WebBuilder(), StringerBuilder(),
              RibBuilder(), BondlineBuilder(), CoreBuilder()):
        reg.register(b)
    return reg


class BladeDagAssembler:
    """Builds the blade's structure DAG: blade context + generic assembly."""

    def __init__(self, registry: FeatureRegistry | None = None) -> None:
        self.registry = registry or default_registry()

    def context(self, geometry: BladeGeometry, library: LayupLibrary,
                structure: StructureParams) -> BladeBuildContext:
        return BladeBuildContext(geometry, LoftedPolygonSDF(geometry), library, FeatureTable(),
                                 structure.ramp_ratio, structure=structure,
                                 wall_reference=structure.wall_reference_depth())

    def assemble(self, geometry: BladeGeometry, library: LayupLibrary,
                 structure: StructureParams) -> StructureDag:
        return StructureAssembler(self.registry).assemble(
            self.context(geometry, library, structure))
