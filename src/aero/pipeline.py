"""Hydrodynamic load pipeline: polars -> bem (BEM and Cp at its alpha) -> PLOAD4."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from bem import CpCurve, CpProvider

from ..blade.planform import BladePlanform
from ..core.features import FeatureTable
from ..core.interfaces import LoadCaseSource, PolarProvider
from ..core.types import FloatArray
from ..loads.cards import SID_TRACTION, NodalForceLoad, PressureLoad
from ..mesh.shell import ShellMesh
from ..params import AeroParams
from .polars import PolarSource
from .pressure_map import CpSource, FixedCpSource, PressureMapper, PressureMapResult
from .rotor import OperatingPoint, RotorBem, rotor_from_edges, solve_rotor, station_labels


@dataclass(frozen=True)
class HydroLoadResult:
    operating_point: OperatingPoint
    aero_z: FloatArray
    bem: RotorBem
    curves: tuple[CpCurve, ...]
    pressure: PressureMapResult
    polars: PolarProvider | None = None

    def load_cases(self) -> list[LoadCaseSource]:
        """The pressure field and the in-plane surface traction (see
        :mod:`tidalshell.aero.pressure_map`)."""
        return [PressureLoad(self.pressure.element_ids, self.pressure.gauge_pressure),
                self.traction_load()]

    def traction_load(self, factor: float = 1.0) -> NodalForceLoad:
        return NodalForceLoad(self.pressure.traction_nodes,
                              factor * self.pressure.traction_forces, SID_TRACTION,
                              "HYDRODYNAMIC TRACTION", 5)

    def summary(self) -> dict[str, object]:
        b = self.bem
        return {
            "velocity": np.asarray(self.operating_point.velocity).tolist(),
            "omega": self.operating_point.omega,
            "thrust_N": b.thrust, "torque_Nm": b.torque, "power_W": b.power,
            "cp": b.cp, "ct": b.ct, "bem_fallback_annuli": int(b.used_fallback.sum()),
            "bem_free_stream_annuli": int(b.free_stream.sum()),
            "band_scale_min": float(self.pressure.band_scale.min()),
            "band_scale_max": float(self.pressure.band_scale.max()),
            "traction_resultant_N": self.pressure.band_traction.sum(axis=0).tolist(),
            "zero_crossing_bands": int(self.pressure.zero_crossing_bands.size),
            "min_cavitation_margin": float(self.pressure.cavitation_margin.min()),
            "cp_not_converged": int(sum(not c.converged for c in self.curves)),
            "stations": [
                {"z": float(z), "r": float(r), "alpha_deg": float(np.degrees(al)),
                 "w": float(w), "dfn_dr": float(fn), "dft_dr": float(ft),
                 "cp_min": float(cm), "cavitation_margin": float(cav)}
                for z, r, al, w, fn, ft, cm, cav in zip(
                    self.aero_z, b.r, b.alpha, b.w, b.dfn_dr, b.dft_dr,
                    self.pressure.cp_min, self.pressure.cavitation_margin, strict=True)],
        }


class HydroLoadPipeline:
    """Orchestrates the load chain; every stage is injected (DIP).

    bem solves the annuli and returns Cp at each annulus's solved angle of attack;
    tidalshell supplies the polars and section shapes and maps the Cp onto the mesh.
    ``cp`` is a :class:`CpSource`, or a bem Cp provider that needs no section shape.
    """

    def __init__(self, polar_source: PolarSource, cp: CpSource | CpProvider) -> None:
        self.polar_source = polar_source
        self.cp_source = cp if isinstance(cp, CpSource) else FixedCpSource(cp)

    def annulus_edges(self, geometry: BladePlanform, n: int) -> FloatArray:
        """``n + 1`` cosine-spaced annulus edges from the end of the root transition to the
        tip; the aero stations are the annulus centres (never exactly on the tip)."""
        z0 = min(geometry.transition_end, 0.5 * geometry.span)
        u = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, n + 1)))
        return np.asarray(z0 + u * (geometry.span - z0))

    def run(self, geometry: BladePlanform, table: FeatureTable, mesh: ShellMesh,
            aero: AeroParams, inflow: Callable[[FloatArray], FloatArray] | None = None,
            omega: float | None = None, polars: PolarProvider | None = None,
            tangential: Callable[[FloatArray], FloatArray] | None = None
            ) -> HydroLoadResult:
        """Uniform inflow ``aero.velocity`` at ``aero.tsr`` by default. ``inflow`` gives the
        axial free stream at radii r along the blade (sheared current, waves; see
        :mod:`tidalshell.loads.tidal`) and ``omega`` the rotor speed (0 = parked).
        ``polars`` reuses a provider built earlier (e.g. once per environment across an
        azimuth sweep, whose Reynolds numbers differ by a few percent)."""
        edges = self.annulus_edges(geometry, aero.n_stations)
        z = 0.5 * (edges[1:] + edges[:-1])
        r_tip = geometry.hub_radius + geometry.span
        if omega is None:
            omega = aero.tsr * aero.velocity / r_tip
        radii = geometry.radius(z)
        velocity = aero.velocity if inflow is None else np.asarray(inflow(radii))
        op = OperatingPoint(velocity, omega, np.radians(aero.pitch_deg), aero.rho,
                            0.0 if tangential is None else np.asarray(tangential(radii)))
        chord = geometry.chord(z)
        w_est = np.hypot(op.axial(radii) * (2.0 / 3.0 if omega > 0 else 1.0), omega * radii)
        re = aero.rho * w_est * chord / aero.mu
        if polars is None:
            polars = self.polar_source.build(geometry, aero, z, re)
        rotor = rotor_from_edges(edges, chord, geometry.twist_rad()(z), geometry.hub_radius,
                                 geometry.span, aero.n_blades)
        cp = self.cp_source.provider(geometry, aero, z, station_labels(z.size))
        bem = solve_rotor(polars, rotor, op, viscosity=aero.mu, pressure=cp)
        curves: tuple[CpCurve, ...] = bem.case.pressure
        pressure = PressureMapper(geometry, aero, table).map(mesh, bem, z, curves,
                                                             geometry.hub_radius + edges)
        return HydroLoadResult(op, z, bem, curves, pressure, polars)
