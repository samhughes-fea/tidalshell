"""Wing box: geometry, parameters, builders and the structure domain."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..composite.materials import LayupLibrary
from ..core.errors import ParameterError
from ..core.laws import ConstantLaw, ScaledLaw, ZLaw
from ..core.types import FeatureClass, FloatArray
from ..kernel.base import SDFNode
from ..kernel.leaves import (
    HalfSpaceSDF,
    LoftedPolygonSDF,
    SlabSDF,
    SpanwiseSlabSDF,
    SweptProfileSDF,
)
from ..kernel.nodes import SweepNode, TrimNode
from ..kernel.paths import LawPath
from ..params import LawSpec, ModelParams, _digest, to_dict
from ..structure import (
    BranchContribution,
    BuildContext,
    Contribution,
    FeatureBuilder,
    FeatureRegistry,
    FeatureTable,
    RibContribution,
    StructureAssembler,
    StructureDag,
    SweptBody,
    WallContribution,
)


# ----------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class WingBoxGeometry:
    """Rounded-rectangle box swept along z: width (x), height (y), corner radius and the
    x offset of the section centre (sweep) vary with z. No twist."""

    span: float
    width: ZLaw
    height: ZLaw
    corner_radius: ZLaw
    sweep_x: ZLaw = field(default_factory=lambda: ConstantLaw(0.0))
    arc_points: int = 9

    def path(self) -> LawPath:
        return LawPath(self.sweep_x, ConstantLaw(0.0), ConstantLaw(0.0))

    def section_keypoints(self) -> tuple[tuple[str, tuple[float, float]], ...]:
        """Seam at the upper-rear corner, split at the lower-front corner (diagonal
        directions: their extreme points on a rounded rectangle are unique)."""
        return (("corner_ur", (1.0, 1.0)), ("corner_ll", (-1.0, -1.0)))

    def section_corners(self, z: float) -> tuple[tuple[str, FloatArray], ...]:
        """Wing-box sections are closed; no blunt trailing-edge corners."""
        return ()

    def local_section(self, z: float) -> FloatArray:
        w = float(self.width.scalar(z))
        h = float(self.height.scalar(z))
        r = min(float(self.corner_radius.scalar(z)), 0.49 * min(w, h))
        cx, cy = 0.5 * w - r, 0.5 * h - r
        t = np.linspace(0.0, 0.5 * np.pi, self.arc_points)
        pts = []
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):  # CCW corners
            a = t + k * 0.5 * np.pi
            pts.append(np.column_stack([sx * cx + r * np.cos(a), sy * cy + r * np.sin(a)]))
        return np.vstack(pts)

    def section_polygon(self, z: float) -> FloatArray:
        loc = self.local_section(z)
        g = self.path().to_global(np.column_stack([loc, np.full(len(loc), z)]))
        return np.asarray(g[:, :2])


# ----------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class WingBoxWeb:
    name: str
    position: float  # x as a fraction of the local width (-0.5 front .. +0.5 rear)
    layup: str = "web"
    z_start: float = 0.0
    z_end: float | None = None  # None: to the tip


@dataclass(frozen=True)
class WingBoxParams:
    span: float = 6.0
    width: LawSpec = LawSpec.table((0.0, 6.0), (1.0, 0.6), "linear")
    height: LawSpec = LawSpec.table((0.0, 6.0), (0.30, 0.18), "linear")
    corner_radius: LawSpec = LawSpec.const(0.03)
    sweep_x: LawSpec = LawSpec.table((0.0, 6.0), (0.0, 0.4), "linear")
    skin_layup: str = "skin"
    cap_layup: str = "spar_cap"
    cap_width_fraction: float = 0.5  # top and bottom caps, centred, of the local width
    webs: tuple[WingBoxWeb, ...] = (
        WingBoxWeb("front_spar", -0.40),
        WingBoxWeb("rear_spar", 0.40),
        WingBoxWeb("centre_spar", 0.0, z_end=3.5),  # ends part-way: a topology event
    )
    ribs: tuple[float, ...] = ()
    rib_layup: str = "rib"

    def geometry(self) -> WingBoxGeometry:
        return WingBoxGeometry(self.span, self.width.to_law(), self.height.to_law(),
                               self.corner_radius.to_law(), self.sweep_x.to_law())


# ----------------------------------------------------------------------------- builders
@dataclass(frozen=True)
class WingBoxBuildContext(BuildContext):
    box: WingBoxParams = field(default_factory=WingBoxParams)

    @property
    def body(self) -> WingBoxGeometry:
        assert isinstance(self.geometry, WingBoxGeometry)
        return self.geometry


def _box(ctx: BuildContext) -> WingBoxBuildContext:
    if not isinstance(ctx, WingBoxBuildContext):
        raise TypeError("wing-box builders need a WingBoxBuildContext")
    return ctx


class SkinBuilder(FeatureBuilder):
    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        layup = _box(ctx).box.skin_layup
        return [WallContribution(ctx.table.add("skin", FeatureClass.SKIN, layup),
                                 ctx.thickness(layup))]


class CapBuilder(FeatureBuilder):
    """Top and bottom spar caps: wall partitions over the central part of the width."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _box(ctx)
        g = b.body
        width = ScaledLaw(g.width, b.box.cap_width_fraction)
        out: list[Contribution] = []
        for name, sign in (("cap_top", 1.0), ("cap_bottom", -1.0)):
            spec = ctx.table.add(name, FeatureClass.SPAR_CAP, b.box.cap_layup)
            footprint = SweptProfileSDF(g.path(), ConstantLaw(0.0), ScaledLaw(g.height, 0.5 * sign),
                                        width, g.height, spec.id)
            depth = SweptProfileSDF(g.path(), ConstantLaw(0.0), ConstantLaw(0.0), width,
                                    ConstantLaw(1.0e3), spec.id)
            out.append(WallContribution(spec, ctx.thickness(b.box.cap_layup), footprint, depth,
                                        ScaledLaw(width, 0.5)))
        return out


class SparWebBuilder(FeatureBuilder):
    """Vertical spar webs at fractions of the local width, optionally part-span."""

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _box(ctx)
        g = b.body
        out: list[Contribution] = []
        for web in b.box.webs:
            spec = ctx.table.add(web.name, FeatureClass.WEB, web.layup)
            t = ctx.thickness(web.layup)
            x = ScaledLaw(g.width, web.position)
            path = g.path()
            mid = SweepNode(HalfSpaceSDF(x, 0.0, spec.id), path)
            region: SDFNode = TrimNode(SweepNode(SlabSDF(x, ScaledLaw(t, 0.5), 0.0, spec.id),
                                                 path), ctx.oml)
            z0, z1 = web.z_start, g.span if web.z_end is None else web.z_end
            if not 0.0 <= z0 < z1 <= g.span:
                raise ParameterError(f"web {web.name}: need 0 <= z_start < z_end <= span")
            extent = None
            if z0 > 0.0 or z1 < g.span:
                extent = (z0, z1)
                region = TrimNode(region, SpanwiseSlabSDF(0.5 * (z0 + z1), 0.5 * (z1 - z0),
                                                          spec.id))
            out.append(BranchContribution(spec, mid, region, t, extent=extent))
        return out


class RibBuilder(FeatureBuilder):
    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        b = _box(ctx)
        out: list[Contribution] = []
        for i, z in enumerate(b.box.ribs):
            spec = ctx.table.add(f"rib{i}", FeatureClass.RIB, b.box.rib_layup)
            t = ctx.thickness(b.box.rib_layup).scalar(z)
            out.append(RibContribution(spec, z, TrimNode(SpanwiseSlabSDF(z, 0.5 * t, spec.id),
                                                         ctx.oml)))
        return out


def wingbox_registry() -> FeatureRegistry:
    reg = FeatureRegistry()
    for builder in (SkinBuilder(), CapBuilder(), SparWebBuilder(), RibBuilder()):
        reg.register(builder)
    return reg


# ----------------------------------------------------------------------------- domain
@dataclass
class WingBoxDomain:
    """Structure domain for :class:`tidalshell.app.BladeModelBuilder` (the generic model
    builder): geometry and DAG come from ``box``; materials, layups and mesh settings from
    the model parameters."""

    box: WingBoxParams = field(default_factory=WingBoxParams)

    def geometry(self, params: ModelParams) -> SweptBody:
        return self.box.geometry()

    def assemble(self, geometry: SweptBody, library: LayupLibrary,
                 params: ModelParams) -> StructureDag:
        assert isinstance(geometry, WingBoxGeometry)
        ctx = WingBoxBuildContext(geometry, LoftedPolygonSDF(geometry), library,
                                  FeatureTable(), params.structure.ramp_ratio, box=self.box)
        return StructureAssembler(wingbox_registry()).assemble(ctx)

    def topology_key(self, params: ModelParams) -> str:
        return _digest({"wingbox": to_dict(self.box), "mesh": to_dict(params.mesh)})
