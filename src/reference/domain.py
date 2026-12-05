"""Structure domain for windIO reference blades (geometry, materials, layered wall, webs).

Plugs into :class:`tidalshell.app.BladeModelBuilder` like the parametric blade and the wing
box: the geometry comes from the windIO planform and airfoils, the material library from the
windIO materials, and the structure DAG from the windIO layers and webs:

* wall — one feature per arc region between consecutive layer anchors, all sharing one
  :class:`~tidalshell.reference.layered.ArcLayeredWall` (overlapping layers, thickness ramps
  at layer edges, stacks in file order);
* webs — mid-surface through the two shell attachment points of each station, their layers
  (glass / foam / glass) as a :class:`~tidalshell.reference.layered.MemberLaminate`.

**Material strengths.** windIO files may omit strengths (some published files have no
shear strength, or zero transverse and shear strengths for carbon UD).
Missing values stay zero, and the failure criteria rate only the modes whose allowables
exist; ``shear_strength`` supplies shear strengths by material name (documented by the
caller, e.g. taken from a comparable material class of another reference file).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path

import numpy as np

from ..blade.airfoil import BladeGeometry
from ..composite.materials import (
    IsotropicMaterial,
    LayupLibrary,
    Material,
    NonStructuralMaterial,
    OrthotropicMaterial,
)
from ..core.laws import ScaledLaw, TableLaw
from ..core.types import FeatureClass, FloatArray, JunctionPolicy
from ..io.windio import Curve, WindIOBlade, blade_geometry, read_windio
from ..kernel.leaves import LoftedPolygonSDF, OffsetSDF, SpanwiseSlabSDF
from ..kernel.nodes import AbsNode, TrimNode
from ..params import ModelParams, _digest, to_dict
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
from .arc import (
    ArcBandSDF,
    ArcProjector,
    Loop,
    MidSurfaceLineSDF,
    TwoPointLineSDF,
)
from .layered import (
    ArcLayer,
    ArcLayeredWall,
    FixedLaminate,
    MemberLaminate,
    regularised_anchors,
    separate_placeholders,
)

Strengths = tuple[float, float, float, float, float]  # Xt, Xc, Yt, Yc, S12 [Pa]


def windio_strengths(path: str | Path, classes: Mapping[str, str]) -> dict[str, Strengths]:
    """Ply strengths of another windIO file's materials: ``classes`` maps a material name of
    the model to the source material's name."""
    src = read_windio(path).materials

    def at(v: tuple[float, ...] | None, i: int) -> float:
        return float(v[i]) if v and len(v) > i else 0.0

    return {name: (at(src[s].xt, 0), at(src[s].xc, 0), at(src[s].xt, 1), at(src[s].xc, 1),
                   at(src[s].s, 0)) for name, s in classes.items()}


def material_from_windio(m: object, shear: float | None = None,
                         strengths: Strengths | None = None) -> Material:
    """windIO material -> MAT8 (orthotropic) or MAT1; absent strengths stay zero.
    ``strengths`` replaces the file's allowables (Xt, Xc, Yt, Yc, S12)."""
    from ..io.windio import Material as WMat

    assert isinstance(m, WMat)
    if m.non_structural:
        return NonStructuralMaterial(m.name, m.rho)
    if not m.orth:
        return IsotropicMaterial(m.name, m.e[0], m.nu[0], m.rho)
    s12 = m.s[0] if m.s else (shear or 0.0)

    def at(v: tuple[float, ...], i: int) -> float:
        return float(v[i]) if len(v) > i else 0.0

    xt, xc, yt, yc, s = (strengths if strengths is not None
                         else (at(m.xt, 0), at(m.xc, 0), at(m.xt, 1), at(m.xc, 1), float(s12)))
    return OrthotropicMaterial(m.name, at(m.e, 0), at(m.e, 1), at(m.nu, 0), at(m.g, 0), m.rho,
                               at(m.g, 1) or None, at(m.g, 2) or None,
                               xt=xt, xc=xc, yt=yt, yc=yc, s=s)


def web_material_spans(w: WindIOBlade) -> dict[str, tuple[float, float]]:
    """Each web's extent (span fractions) where its laminate has thickness, within the
    web's own span; webs without material are left out."""
    spans: dict[str, tuple[float, float]] = {}
    for web in w.webs:
        members = [L for L in w.layers if L.web == web.name]
        if not members:
            continue
        grid = np.unique(np.concatenate([L.thickness.grid for L in members]))
        t_sum = sum(L.thickness(grid) for L in members)
        present = grid[(np.asarray(t_sum) > 0.0) & (grid >= web.span[0])
                       & (grid <= web.span[1])]
        if present.size:
            spans[web.name] = (float(present[0]), float(present[-1]))
    return spans


@dataclass(frozen=True)
class AnchoredBladeGeometry(BladeGeometry):
    """A blade whose leading-edge key point is the file's ``LE`` anchor (an arc position),
    not the section's furthest-forward point, which is ill-defined on the round root and
    drifts across nearby layer edges through the root transition."""

    le_arc: TableLaw | None = None

    def keypoint_point(self, name: str, z: float) -> tuple[float, float] | None:
        if name != "LE" or self.le_arc is None:
            return None
        lp = Loop.of(self.section_polygon(z))
        x, y = lp.point(np.array([float(self.le_arc.scalar(z))]))[0]
        return float(x), float(y)


def wall_reference_fraction(params: ModelParams) -> float:
    """``StructureParams.wall_reference`` as the reference depth below the OML."""
    return params.structure.wall_reference_depth()


class _Fixed(FeatureBuilder):
    def __init__(self, contributions: Sequence[Contribution]) -> None:
        self.contributions = list(contributions)

    def build(self, ctx: BuildContext, prior: Sequence[Contribution]) -> list[Contribution]:
        return self.contributions


@dataclass
class WindIODomain:
    path: Path
    shear_strength: Mapping[str, float] = field(default_factory=dict)
    #: complete allowables replacing the file's, by material name (see windio_strengths)
    strengths: Mapping[str, Strengths] = field(default_factory=dict)
    #: smallest distance [m] along the surface between distinct anchors (where a band
    #: collapses, e.g. a reinforcement of zero width and thickness at the root): keeps the
    #: section's feature lines resolvable by the extraction
    min_gap: float = 0.05
    n_z: int = 241  # spanwise samples of anchors and laws
    #: reads ``path`` into the windIO blade description: windIO itself, or an adapter for a
    #: format that maps onto it (e.g. :func:`tidalshell.io.sector_layup.read_sector_layup`);
    #: the file must hold all its data, since the topology key hashes ``path`` alone
    reader: Callable[[Path], WindIOBlade] = read_windio
    #: per web, the spanwise intervals of its end tapers (set by ``assemble``): modelled
    #: terminations beyond the file's last station with material, not part of the reference
    #: design, so strength gates assess them separately
    web_taper_zones: dict[str, list[tuple[float, float]]] = field(default_factory=dict,
                                                                  init=False)

    @cached_property
    def blade(self) -> WindIOBlade:
        return self.reader(Path(self.path))

    def geometry(self, params: ModelParams) -> SweptBody:
        g = blade_geometry(self.blade)
        w = self.blade
        le = w.anchors.get("LE", {}).get("start_nd_arc")
        law = None if le is None else TableLaw(tuple(w.z(le.grid).tolist()),
                                                tuple(le.values.tolist()), "linear")
        return AnchoredBladeGeometry(**{f.name: getattr(g, f.name) for f in fields(g)},
                                     le_arc=law)

    def library(self, params: ModelParams) -> LayupLibrary:
        mats = {name: material_from_windio(m, self.shear_strength.get(name),
                                           self.strengths.get(name))
                for name, m in self.blade.materials.items()}
        return LayupLibrary(mats, {})

    def topology_key(self, params: ModelParams) -> str:
        digest = hashlib.sha256(Path(self.path).read_bytes()).hexdigest()[:16]
        key = {"windio": digest, "mesh": to_dict(params.mesh),
               "ramp": params.structure.ramp_ratio, "gap": self.min_gap,
               "web_key_points": True,  # ply-edge lines kept clear of web attachments
               "le_split": True,  # sides split at the file's leading edge
               "fill": params.structure.fill}  # ply stops are nodes under "fit" only
        if params.structure.wall_reference != "mid":  # keeps existing cache keys unchanged
            key["wall_reference"] = params.structure.wall_reference
        return _digest(key)

    # ------------------------------------------------------------------ structure
    def assemble(self, geometry: SweptBody, library: LayupLibrary,
                 params: ModelParams) -> StructureDag:
        assert isinstance(geometry, BladeGeometry)
        w = self.blade
        # sides split at the body's leading edge (the file's LE anchor, the key point the
        # extraction uses), so wall edges at the LE match it on a mid-surface wall too
        projector = ArcProjector(geometry.section_polygon,
                                 le_arc=getattr(geometry, "le_arc", None))
        z = np.linspace(0.0, w.length, self.n_z)
        self.web_taper_zones = {}

        def zg(c: Curve) -> FloatArray:
            return w.z(c.grid)

        def law(c: Curve) -> TableLaw:
            return TableLaw(tuple(z.tolist()), tuple(c(w.s(z)).tolist()), "linear")

        shell = [L for L in w.layers if not L.web]
        curves: dict[str, tuple[FloatArray, FloatArray]] = {}
        for L in shell:
            for c, a in ((L.start_arc, L.start_anchor or f"{L.name}.start"),
                         (L.end_arc, L.end_anchor or f"{L.name}.end")):
                curves.setdefault(a, (zg(c), c.values))
        perimeter = np.array([projector.loop(float(zk)).length for zk in z])
        le = w.anchors.get("LE", {}).get("start_nd_arc")
        pins = [] if le is None else [le(w.s(z))]
        # the webs' attachments (inside their extents) are key points too: a ply edge that
        # comes within the gap of one somewhere along the span (e.g. webs converging on the
        # cap edges near the tip) would merge with it there only and change the section
        # topology; the edge's mesh line keeps clear instead (its material still follows
        # the file's arcs). A web on a ply edge all along stays on it (see regularised_anchors)
        spans = web_material_spans(w)
        # A web ending inside the blade is tapered into the shell: beyond its last station
        # with material each layer keeps its end thickness, ramping linearly to zero over one
        # web height (the attachment points' distance there; webs ending at the same station
        # share the largest, so their ends stay aligned as in the file). Files step the
        # thickness from full to zero between two stations: a free web edge, whose FE
        # stresses are singular.
        def height(web: object, sk: float) -> float:
            zk = float(w.z(sk))
            a = projector.point(zk, float(web.start_arc(sk)))[0]  # type: ignore[attr-defined]
            b = projector.point(zk, float(web.end_arc(sk)))[0]  # type: ignore[attr-defined]
            return float(np.linalg.norm(a - b))

        ends: dict[float, float] = {}
        for web in w.webs:
            if web.name not in spans:
                continue
            for sk, inner in zip(spans[web.name], (spans[web.name][0] > 0.0,
                                                   w.z(spans[web.name][1]) < w.length - 1e-9),
                                 strict=True):
                if inner:
                    ends[sk] = max(ends.get(sk, 0.0), height(web, sk))

        # the web exists over its material extent and its tapers; the key point covers the
        # grid interval around each end too, so the (linear) anchor laws keep the gap at the
        # ends themselves, where the placeholders beyond are placed relative to them
        sz, dz = w.s(z), float(z[1] - z[0])
        for web in w.webs:
            if web.name not in spans:
                continue
            lo, hi = spans[web.name]
            za, zb = float(w.z(lo)), float(w.z(hi))
            za -= ends.get(lo, 0.0) if za > 1e-9 else 0.0
            zb += ends.get(hi, 0.0) if zb < w.length - 1e-9 else 0.0
            inside = (z >= za - dz - 1e-9) & (z <= zb + dz + 1e-9)
            for c in (web.start_arc, web.end_arc):
                pins.append(np.where(inside, c(np.clip(sz, lo, hi)), np.nan))
        names, anchor_laws = regularised_anchors(curves, z, self.min_gap / perimeter, pins)
        index = {part: i for i, n in enumerate(names) for part in n.split("|")}
        layers = [ArcLayer(L.name, L.material, law(L.thickness), law(L.fiber_deg),
                           index[L.start_anchor or f"{L.name}.start"],
                           index[L.end_anchor or f"{L.name}.end"],
                           float(w.z(L.span[0])), float(w.z(L.span[1])),
                           law(L.start_arc), law(L.end_arc))
                  for L in shell]
        wall = ArcLayeredWall(projector, anchor_laws, layers, params.structure.ramp_ratio)
        table = FeatureTable()
        oml = LoftedPolygonSDF(geometry)
        contributions: list[Contribution] = []
        for r in wall.regions:
            spec = table.add(r.name, FeatureClass.SPAR_CAP if r.is_cap else FeatureClass.SKIN,
                             r.name)
            band = ArcBandSDF(projector, anchor_laws[r.start], anchor_laws[r.end], spec.id,
                              wrap=r.wrap)
            u0, u1 = anchor_laws[r.start](z), anchor_laws[r.end](z)
            frac = np.mod(u1 - u0, 1.0) if r.wrap else u1 - u0
            u_mid = np.mod(u0 + 0.5 * frac, 1.0)
            centre = np.array([projector.point(float(zk), float(mk))[0]
                               for zk, mk in zip(z, u_mid, strict=True)])
            t = wall.thickness(np.column_stack([centre, z]))
            per = np.array([projector.loop(float(zk)).length for zk in z])
            width = frac * per
            contributions.append(WallContribution(
                spec, TableLaw(tuple(z.tolist()), tuple(t.tolist()), "linear"), band, band,
                TableLaw(tuple(z.tolist()), tuple((0.5 * width).tolist()), "linear")))
        # the web exists where its layers have thickness (files may declare a full-span web
        # whose layers are zero towards the root and tip, where the attachment arcs then
        # collapse onto each other)

        # pass 1: each web's laminate, extent and attachment traces (beyond its extent the
        # trace is a placeholder that keeps the section topology constant)
        built = []
        for web in w.webs:
            members = [L for L in w.layers if L.web == web.name]
            if web.name not in spans:
                continue  # a web without material
            s0, s1 = spans[web.name]
            z0, z1 = float(w.z(s0)), float(w.z(s1))
            h0 = ends.get(s0, 0.0) if z0 > 1e-9 else 0.0
            h1 = ends.get(s1, 0.0) if z1 < w.length - 1e-9 else 0.0
            ramp = np.ones_like(z)
            if h0 > 0.0:
                ramp = np.where(z < z0, np.clip(1.0 - (z0 - z) / h0, 0.0, 1.0), ramp)
            if h1 > 0.0:
                ramp = np.where(z > z1, np.clip(1.0 - (z - z1) / h1, 0.0, 1.0), ramp)

            def tapered(c: Curve, a: float = s0, b: float = s1,
                        r: FloatArray = ramp) -> TableLaw:
                return TableLaw(tuple(z.tolist()),
                                tuple((c(np.clip(w.s(z), a, b)) * r).tolist()), "linear")

            lam = MemberLaminate(tuple((L.material, tapered(L.thickness), law(L.fiber_deg))
                                       for L in members))
            t_law = lam.thickness_law(z)
            self.web_taper_zones[web.name] = [(max(z0 - h0, 0.0), z0)] * (h0 > 0.0) + [
                (z1, min(z1 + h1, w.length))] * (h1 > 0.0)
            z0, z1 = max(z0 - h0, 0.0), min(z1 + h1, w.length)
            extent = None if (z0 <= 1e-9 and z1 >= w.length - 1e-9) else (z0, z1)

            def held(c: Curve, a: float = s0, b: float = s1) -> tuple[FloatArray, FloatArray]:
                """The attachment arc inside the web's extent; beyond it, the same relative
                position between the two anchors that bracket it at the extent's end, so the
                web's trace on the wall (kept for a constant section topology) stays inside
                the same wall region as the anchors move; a web attached on a wall edge keeps
                following that edge. Returns (arc, mask of the movable placeholders)."""
                sz = w.s(z)
                vals = c(np.clip(sz, a, b))
                mask = np.zeros(z.shape, dtype=bool)
                for edge, beyond in ((a, sz < a), (b, sz > b)):
                    if not beyond.any():
                        continue
                    ze = float(w.z(edge))
                    ue = float(c(edge))
                    at = np.array([float(law.scalar(ze)) for law in anchor_laws])
                    on = np.nonzero(np.abs(at - ue) * perimeter[int(np.argmin(np.abs(z - ze)))]
                                    < 1e-6)[0]
                    if on.size:  # attached on a wall edge (a box spar's web at its cap edge):
                        # the trace follows that edge, so junction and edge stay one point
                        vals[beyond] = anchor_laws[int(on[0])](z[beyond])
                        continue
                    i = int(np.clip(np.searchsorted(at, ue) - 1, 0, len(at) - 2))
                    f = (ue - at[i]) / max(at[i + 1] - at[i], 1e-12)
                    lo, hi = anchor_laws[i](z[beyond]), anchor_laws[i + 1](z[beyond])
                    vals[beyond] = lo + f * (hi - lo)
                    mask |= beyond
                return vals, mask

            built.append((web, lam, t_law, extent, held(web.start_arc), held(web.end_arc)))
        # pass 2: placeholders keep at least min_gap from the wall anchors, from the real
        # attachments and from each other (a fixed fraction of a narrowing interval, e.g. at
        # a tapering tip, comes within the extraction's snap tolerance and changes topology)
        traces = [t for b in built for t in (b[4], b[5])]
        if any(m.any() for _, m in traces):
            separated = separate_placeholders(
                [v for v, _ in traces], [m for _, m in traces],
                np.array([law(z) for law in anchor_laws]), self.min_gap / perimeter)
            for k, b in enumerate(built):
                built[k] = (*b[:4], (separated[2 * k], b[4][1]), (separated[2 * k + 1], b[5][1]))

        def as_law(v: FloatArray) -> TableLaw:
            return TableLaw(tuple(z.tolist()), tuple(np.asarray(v).tolist()), "linear")

        for web, lam, t_law, extent, (a_arc, _), (b_arc, _) in built:
            spec = table.add(web.name, FeatureClass.WEB, web.name,
                             JunctionPolicy(params.structure.web_junction))
            if web.attach == "mid_surface":
                mid: TwoPointLineSDF = MidSurfaceLineSDF(
                    projector, as_law(a_arc), as_law(b_arc), wall.thickness, spec.id,
                    depth=wall_reference_fraction(params))
            elif web.attach == "oml":
                mid = TwoPointLineSDF(projector, as_law(a_arc), as_law(b_arc), spec.id)
            else:
                raise ValueError(f"web {web.name}: unknown attachment {web.attach!r}")
            region = TrimNode(OffsetSDF(AbsNode(mid), ScaledLaw(t_law, 0.5)), oml)
            contributions.append(BranchContribution(spec, mid, region, t_law, extent=extent,
                                                    laminate=lam))
        # The tip is closed by a plate in the last section (real blades end in a tip block or
        # cap; an open shell edge flaps under the surface loads). The files define no tip
        # block: the plate takes the tip's trailing-edge skin stack.
        z_tip = float(geometry.span)
        cap = FixedLaminate(tuple(wall.base.plies_at(z_tip)))
        spec = table.add("tip_closure", FeatureClass.RIB, "tip_closure")
        contributions.append(RibContribution(
            spec, z_tip, TrimNode(SpanwiseSlabSDF(z_tip, 0.5 * cap.thickness, spec.id), oml),
            laminate=cap))
        ctx = BuildContext(geometry, oml, library, table, params.structure.ramp_ratio,
                           wall_laminate=wall, wall_reference=wall_reference_fraction(params))
        registry = FeatureRegistry([_Fixed(contributions)])
        return StructureAssembler(registry).assemble(ctx)
