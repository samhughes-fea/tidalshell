"""Chordwise Cp -> element gauge pressures (PLOAD4), consistent with the BEM loads.

bem returns the chordwise Cp of each annulus at its solved angle of attack (no mesh). This
module is the mesh side: element lookup by radius, chord position and side, ``Cp`` to
PLOAD4, and the in-plane remainder as a surface traction.

For each skin element: its radius selects the BEM inflow (W, alpha) and the Cp curves of the
bracketing aero stations; its section-local chord position (x/c) and side (suction/pressure,
from the mesh topology) select the Cp value; ``p = 0.5 rho W^2 Cp``.

Per station band the field then reproduces both BEM force components, thrust ``dFn/dr``
(rotor axis) and in-plane ``dFt/dr`` (driving direction), expressed in the blade frame at the
operating pitch (:func:`tidalshell.loads.cards.rotor_to_blade`): the pressure is scaled by
its chord-normal resultant matching the BEM force's chord-normal component (chord normal
from the band's twist, the section frame of the mesh), and the remainder, which a Cp model
normal to the surface cannot carry (leading-edge suction, skin friction, the
chordwise pressure drag of separated and feathered sections), is applied as a uniform
surface traction over the band's skin (nodal forces). The traction carries no spanwise
component; its centre of action is the band's skin-area centroid, not the quarter chord.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from bem import CpCurve, CpProvider, XfoilAnalysis, XfoilCpProvider, cavitation_margin

from ..blade.planform import BladePlanform
from ..core.features import FeatureTable
from ..core.types import AnyArray, FeatureClass, FloatArray
from ..geometry.outer_shape import unit_coordinates
from ..loads.cards import rotor_to_blade
from ..mesh.shell import ShellMesh
from ..params import AeroParams
from .rotor import RotorBem


class CpSource(ABC):
    """Builds bem's Cp provider for the blade's annuli.

    bem computes the chordwise Cp at each annulus's solved angle of attack;
    tidalshell supplies what it knows about the blade, here the kernel's
    section shape at each annulus, keyed by the annulus label.
    """

    @abstractmethod
    def provider(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
                 labels: Sequence[str]) -> CpProvider: ...


class XfoilCpSource(CpSource):
    """bem's XFOIL Cp on the kernel's unit-chord section at each annulus (the meshed OML)."""

    def __init__(self, analysis: XfoilAnalysis | None = None) -> None:
        self.analysis = analysis or XfoilAnalysis()

    def provider(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
                 labels: Sequence[str]) -> CpProvider:
        sections = {name: unit_coordinates(geometry, float(zk))
                    for name, zk in zip(labels, z, strict=True)}
        return XfoilCpProvider(sections, aero.ncrit, self.analysis)


class FixedCpSource(CpSource):
    """A Cp provider that needs no section shape (thin aerofoil, stall aware)."""

    def __init__(self, cp: CpProvider) -> None:
        self.cp = cp

    def provider(self, geometry: BladePlanform, aero: AeroParams, z: FloatArray,
                 labels: Sequence[str]) -> CpProvider:
        return self.cp


@dataclass(frozen=True)
class PressureMapResult:
    element_ids: AnyArray  # 1-based element ids
    gauge_pressure: FloatArray
    band_scale: FloatArray  # rescale factor per station band
    cavitation_margin: FloatArray  # per aero station: sigma + Cp_min (negative => cavitation)
    cp_min: FloatArray
    traction_nodes: AnyArray  # 0-based mesh nodes carrying the in-plane remainder
    traction_forces: FloatArray  # (n, 3) N, nodal forces of the surface traction
    band_traction: FloatArray  # (bands, 3) N, traction resultant per band
    #: bands at a spanwise sign change of the normal-force coefficient whose pressure is
    #: dropped (traction only): there the pressure and force interpolants cross zero at
    #: slightly different radii, so a band between the two zeros sees opposite signs
    zero_crossing_bands: AnyArray


def integrate_linear(x: FloatArray, y: FloatArray, a: float, b: float) -> float:
    """Exact integral over [a, b] of the piecewise-linear interpolant of (x, y), constant
    beyond the end points (``np.interp`` semantics)."""
    if b <= a:
        return 0.0
    pts = np.unique(np.concatenate([[a, b], x[(x > a) & (x < b)]]))
    vals = np.interp(pts, x, y)
    return float(np.sum(0.5 * (vals[1:] + vals[:-1]) * np.diff(pts)))


class PressureMappingError(ValueError):
    """Mapped pressures cannot reproduce the BEM force in a station band."""


class PressureMapper:
    def __init__(self, geometry: BladePlanform, aero: AeroParams, table: FeatureTable) -> None:
        self.geometry = geometry
        self.aero = aero
        self.table = table

    def map(self, mesh: ShellMesh, bem: RotorBem, aero_z: FloatArray,
            curves: Sequence[CpCurve], r_edges: FloatArray) -> PressureMapResult:
        """``r_edges`` are the BEM annulus edges (the loaded radial range).

        One continuous spanwise loading model is used for both the pressure field and its
        target: inflow, Cp and dFn/dr are interpolated linearly between annulus centres
        (constant beyond the end centres). A band's target is the exact integral of that
        dFn/dr over the part of the band inside the loaded range."""
        r_range = (float(r_edges[0]), float(r_edges[-1]))
        g = self.geometry
        wall = [s.id for s in self.table if s.feature_class.is_wall]
        sk = np.nonzero(np.isin(mesh.feature, wall) & (mesh.upper >= 0))[0]
        cen = mesh.centroids()[sk]
        z = cen[:, 2]
        local = g.path().to_local(cen)
        xc = local[:, 0] / g.chord(z) + g.pitch_axis(z)
        upper = mesh.upper[sk] == 1
        # inflow and Cp interpolated between aero stations
        r = g.radius(z)
        rq = bem.r
        w = np.interp(r, rq, bem.w)
        inside = (r >= r_range[0]) & (r <= r_range[1])
        j = np.clip(np.searchsorted(aero_z, z) - 1, 0, len(curves) - 2)
        t = np.clip((z - aero_z[j]) / (aero_z[j + 1] - aero_z[j]), 0.0, 1.0)
        cp = np.empty(sk.size)
        for k in np.unique(j):
            sel = j == k
            c0 = curves[k].at(xc[sel], upper[sel])
            c1 = curves[k + 1].at(xc[sel], upper[sel])
            cp[sel] = (1 - t[sel]) * c0 + t[sel] * c1
        p = np.where(inside, 0.5 * self.aero.rho * w**2 * cp, 0.0)

        # per station band: the pressure carries the chord-normal component of the BEM force,
        # a uniform surface traction the rest (blade x-y plane)
        normals = mesh.normals()[sk]
        areas = mesh.areas()[sk]
        band = mesh.station[sk]
        n_bands = mesh.stations.size - 1
        scale = np.ones(n_bands)
        band_traction = np.zeros((n_bands, 3))
        traction = np.zeros((sk.size, 3))  # Pa
        to_blade = rotor_to_blade(self.aero.pitch_deg)[:2, :2]
        cn_st = bem.cl * np.cos(bem.alpha) + bem.cd * np.sin(bem.alpha)
        crossing: list[int] = []
        hub = g.hub_radius
        for k in np.unique(band):
            sel = (band == k) & inside
            if not sel.any():
                continue
            fp = np.sum(-p[sel, None] * normals[sel] * areas[sel, None], axis=0)[:2]
            ra = max(hub + mesh.stations[k], r_range[0])
            rb = min(hub + mesh.stations[k + 1], r_range[1])
            target = to_blade @ np.array([-integrate_linear(rq, bem.dft_dr, ra, rb),
                                          integrate_linear(rq, bem.dfn_dr, ra, rb)])
            zb = 0.5 * (mesh.stations[k] + mesh.stations[k + 1])
            tw = float(g.twist_rad()(np.array([zb]))[0])
            normal = np.array([-np.sin(tw), np.cos(tw)])  # section +y (suction side)
            fpn, tn = float(fp @ normal), float(target @ normal)
            if fpn * tn < 0.0:
                # a Cp shape cannot be inverted: legitimate only where the normal-force
                # coefficient changes sign between the stations bracketing the band
                i = int(np.clip(np.searchsorted(aero_z, zb) - 1, 0, len(aero_z) - 2))
                if not (aero_z[0] <= zb <= aero_z[-1]
                        and np.sign(cn_st[i]) != np.sign(cn_st[i + 1])):
                    raise PressureMappingError(
                        f"band {k} (z={mesh.stations[k]:.3f}): mapped pressure force (x, y) = "
                        f"({fp[0]:.4g}, {fp[1]:.4g}) N opposes the BEM force "
                        f"({target[0]:.4g}, {target[1]:.4g}) N (chord-normal {fpn:.4g} vs "
                        f"{tn:.4g} N)")
                crossing.append(int(k))
                scale[k] = 0.0
            else:
                scale[k] = tn / fpn if fpn != 0.0 else 0.0
            p[band == k] *= scale[k]
            rest = target - scale[k] * fp
            band_traction[k, :2] = rest
            traction[sel, :2] = rest / areas[sel].sum()
        nodes, forces = _lumped(mesh, sk, traction * areas[:, None])

        # cavitation: blade at top dead centre (shallowest)
        rr = g.radius(aero_z)
        depth = np.maximum(self.aero.hub_depth - rr, 0.0)
        cpmin = np.array([c.cp_min for c in curves])
        margin = np.asarray(cavitation_margin(
            cpmin, np.interp(rr, rq, bem.w), depth, density_kg_m3=self.aero.rho,
            vapour_pressure_pa=self.aero.p_vapour, surface_pressure_pa=self.aero.p_atm,
            gravity_m_s2=self.aero.gravity), dtype=float)
        return PressureMapResult(sk.astype(np.int64) + 1, p, scale, margin, cpmin,
                                 nodes, forces, band_traction,
                                 np.asarray(crossing, dtype=np.int64))


def _lumped(mesh: ShellMesh, elements: AnyArray, force: FloatArray
            ) -> tuple[AnyArray, FloatArray]:
    """Element forces (n, 3) split equally over each element's distinct corner nodes;
    returns the loaded nodes and their summed forces."""
    quads = mesh.quads[elements]
    valid = quads >= 0
    # a degenerate quad repeats a node: count each distinct node once
    dup = np.zeros_like(valid)
    for a in range(1, quads.shape[1]):
        dup[:, a] = valid[:, a] & np.any(quads[:, :a] == quads[:, a:a + 1], axis=1)
    use = valid & ~dup
    share = force / use.sum(axis=1)[:, None]
    out = np.zeros((mesh.n_nodes, 3))
    for a in range(quads.shape[1]):
        m = use[:, a]
        np.add.at(out, quads[m, a], share[m])
    nodes = np.nonzero(np.any(out != 0.0, axis=1))[0]
    return nodes, out[nodes]


__all__ = ["CpSource", "FeatureClass", "FixedCpSource", "PressureMapResult", "PressureMapper",
           "XfoilCpSource"]
