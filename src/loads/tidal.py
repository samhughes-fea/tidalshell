"""Design load cases for a tidal rotor blade (plan Step 4).

**Every site input here is a PLACEHOLDER** (a sheared current of 2.5 m/s at the hub, 30 m
water depth, illustrative sea states) so the pipeline can be built and tested; every result
derived from them must be labelled as placeholder.

Quasi-static physics per case:

* **current** — power-law shear ``U(h) = U_hub (h / h_hub)^(1/7)``, ``h`` above the seabed;
* **waves** — linear (Airy) theory in finite depth, wave travelling with the current, crest
  phase over the rotor: horizontal orbital velocity
  ``u = (pi H / T) cosh(k (d + zeta)) / sinh(k d)`` added to the axial inflow (``zeta`` is the
  elevation relative to still water, negative below). Wave accelerations (inertia, added
  mass) and the vertical orbital component are neglected: the blade loading is the
  quasi-steady BEM response to the instantaneous inflow;
* **blade position** — the loaded blade at top (shallowest, highest inflow) or bottom dead
  centre (deepest); a station at radius ``r`` sits at depth ``hub_depth -+ r``;
* **rotor** — rotating at the rated tip-speed ratio on the hub current, at a fixed speed
  (e.g. rated speed held in an extreme current), or parked (no rotation, no induction);
* **hydrostatic** — optionally a sealed blade with internal atmospheric pressure: the outer
  skin carries the gauge pressure ``rho g depth``;
* gravity along the blade at its position; centrifugal load when rotating.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.interfaces import LoadCaseSource, PolarProvider
from ..core.types import FloatArray
from .cards import (
    SID_CENTRIFUGAL,
    SID_GRAVITY,
    SID_PRESSURE,
    SID_TRACTION,
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
    rotor_to_blade,
)

if TYPE_CHECKING:
    from ..aero.pipeline import HydroLoadPipeline, HydroLoadResult
    from ..app import BladeModel

PLACEHOLDER = "PLACEHOLDER site data (generic current, depth and sea states)"
#: The azimuth and wave chain does not re-solve blade-element momentum per state.
SECTION_FORCES = (
    "section forces are the bem aerodynamic load case from the design loop; "
    "azimuth and waves stay placeholder site data"
)
NO_FACTORS = "no partial safety factors"


# ----------------------------------------------------------------------------- environment
@dataclass(frozen=True)
class CurrentProfile:
    """Power-law sheared current, ``hub_velocity`` at the hub height above the seabed."""

    hub_velocity: float
    exponent: float = 1.0 / 7.0

    def velocity(self, height: FloatArray, hub_height: float) -> FloatArray:
        h = np.maximum(np.asarray(height, dtype=np.float64), 1e-3)
        return np.asarray(self.hub_velocity * (h / hub_height) ** self.exponent)


@dataclass(frozen=True)
class LinearWave:
    """Regular linear (Airy) wave of height ``height`` (crest to trough) and ``period``."""

    height: float
    period: float

    def wavenumber(self, depth: float, gravity: float = 9.81) -> float:
        """Solution of the finite-depth dispersion relation ``w^2 = g k tanh(k d)``."""
        w2 = (2.0 * np.pi / self.period) ** 2
        k = w2 / gravity  # deep-water start; Newton converges monotonically from here
        for _ in range(50):
            th = np.tanh(k * depth)
            f = gravity * k * th - w2
            df = gravity * (th + k * depth * (1.0 - th * th))
            step = f / df
            k -= step
            if abs(step) < 1e-14 * k:
                break
        return float(k)

    def horizontal_velocity(self, elevation: FloatArray, depth: float,
                            gravity: float = 9.81) -> FloatArray:
        """Orbital velocity under the crest at ``elevation`` relative to still water
        (negative below), valid below the still-water level."""
        k = self.wavenumber(depth, gravity)
        zeta = np.minimum(np.asarray(elevation, dtype=np.float64), 0.0)
        return np.asarray(np.pi * self.height / self.period
                          * np.cosh(k * (depth + zeta)) / np.sinh(k * depth))

    def steepness(self, depth: float, gravity: float = 9.81) -> float:
        """H / L (linear theory is reasonable well below the 1/7 breaking limit)."""
        return self.height * self.wavenumber(depth, gravity) / (2.0 * np.pi)


@dataclass(frozen=True)
class Site:
    """Water depth and rotor placement (PLACEHOLDER values by default)."""

    depth: float = 30.0
    hub_depth: float = 15.5  # 26 m rotor: 2.5 m clearance to the surface, 1.5 m to the bed
    rho: float = 1025.0
    gravity: float = 9.81

    def hub_height(self) -> float:
        return self.depth - self.hub_depth


# ----------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class DesignLoadCase:
    """One quasi-static design load case at one blade azimuth.

    ``azimuth_deg`` = 0 with the blade pointing up (top dead centre), 180 down; the blade tip
    moves towards the blade's -x at top dead centre, so at azimuth psi the upward vertical in
    the blade frame is ``(sin psi, 0, cos psi)``. Rotor speed: ``omega`` [rad/s] if given
    (0 = parked), else the rated tip-speed ratio ``tsr`` applied to ``rated_velocity`` (the hub
    current the rotor is controlled for)."""

    name: str
    description: str
    current: CurrentProfile
    wave: LinearWave | None = None
    azimuth_deg: float = 0.0
    tsr: float = 5.5
    rated_velocity: float | None = None
    omega: float | None = None
    hydrostatic: bool = True

    def at(self, azimuth_deg: float) -> DesignLoadCase:
        return replace(self, azimuth_deg=float(azimuth_deg))

    @property
    def label(self) -> str:
        return f"{self.name}@{self.azimuth_deg:g}"

    def rotor_speed(self, tip_radius: float) -> float:
        if self.omega is not None:
            return self.omega
        v = self.rated_velocity if self.rated_velocity is not None else self.current.hub_velocity
        return self.tsr * v / tip_radius

    def up(self) -> FloatArray:
        """Upward vertical in the blade frame."""
        a = np.radians(self.azimuth_deg)
        return np.array([np.sin(a), 0.0, np.cos(a)])

    def depth_of(self, xyz: FloatArray, hub_radius: float, site: Site) -> FloatArray:
        """Depth below still water of blade-frame points (root centre at the origin, the hub
        centre at ``z = -hub_radius``)."""
        p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        rel = p + np.array([0.0, 0.0, hub_radius])
        return np.asarray(site.hub_depth - rel @ self.up())

    def depth_at(self, radius: FloatArray, site: Site) -> FloatArray:
        """Depth of points on the blade axis at ``radius`` from the rotor axis."""
        return np.asarray(site.hub_depth - np.asarray(radius, dtype=np.float64)
                          * np.cos(np.radians(self.azimuth_deg)))

    def inflow(self, site: Site) -> Callable[[FloatArray], FloatArray]:
        """Axial free stream at radii r along the loaded blade: sheared current plus the
        wave's horizontal orbital velocity at each depth."""

        def axial(r: FloatArray) -> FloatArray:
            depth = self.depth_at(r, site)
            v = self.current.velocity(site.depth - depth, site.hub_height())
            if self.wave is not None:
                v = v + self.wave.horizontal_velocity(-depth, site.depth, site.gravity)
            return np.asarray(v)

        return axial

    def gravity_direction(self) -> tuple[float, float, float]:
        u = self.up()
        return (float(-u[0]), 0.0, float(-u[2]))


def placeholder_cases(rated: float = 2.5, tsr: float = 5.5) -> tuple[DesignLoadCase, ...]:
    """The PLACEHOLDER environments (each swept over azimuth by :func:`azimuth_sweep`): rated
    operation in an operating sea state; an extreme current (1.2x rated) with an extreme wave
    (H = 1.86 Hs, Hs = 5 m, T = 11 s) while held at rated speed; parked in the same extreme
    environment (any parked azimuth)."""
    operating_sea = LinearWave(height=2.0, period=8.0)
    extreme_wave = LinearWave(height=1.86 * 5.0, period=11.0)
    extreme = CurrentProfile(1.2 * rated)
    return (
        DesignLoadCase("rated", "rated current, operating sea state, rated TSR",
                       CurrentProfile(rated), operating_sea, 0.0, tsr),
        DesignLoadCase("extreme_operating",
                       "1.2x rated current + extreme wave crest, held at rated speed",
                       extreme, extreme_wave, 0.0, tsr, rated_velocity=rated),
        DesignLoadCase("parked", "parked, 1.2x rated current + extreme wave crest",
                       extreme, extreme_wave, 0.0, omega=0.0),
    )


def azimuth_sweep(cases: Sequence[DesignLoadCase], step_deg: float = 15.0
                  ) -> list[DesignLoadCase]:
    """Every case at azimuths 0, step, ..., 360 - step."""
    az = np.arange(0.0, 360.0, step_deg)
    return [c.at(float(a)) for c in cases for a in az]


# ----------------------------------------------------------------------------- loads
@dataclass(frozen=True)
class CaseLoads:
    case: DesignLoadCase
    loads: tuple[LoadCaseSource, ...]
    hydro: HydroLoadResult | None
    omega: float
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RootLoads:
    """Resultant of the applied loads about the blade root centre, blade frame.

    ``force`` = (Fx edgewise, Fy flapwise/thrust, Fz axial). With M = sum (x - root) x F:
    ``flap`` = -Mx (thrust downstream, +y, gives positive flap), ``edge`` = -My (in-plane
    load towards -x, the direction of rotation at top dead centre, gives positive edge),
    ``torsion`` = Mz about the root z axis. Statics: the root reaction is minus these."""

    force: FloatArray
    flap: float
    edge: float
    torsion: float

    def vector(self) -> FloatArray:
        return np.array([self.flap, self.edge, self.torsion])


class DesignLoadBuilder:
    """Turns a design load case into the static load sources of one solver deck."""

    def __init__(self, pipeline: HydroLoadPipeline | None, site: Site | None = None) -> None:
        self.pipeline = pipeline
        self.site = site or Site()
        # polars per (model, environment): built at the first azimuth, reused for the sweep
        self._polars: dict[tuple[int, str], PolarProvider] = {}

    def build(self, model: BladeModel, case: DesignLoadCase, *,
              section_load: object | None = None) -> CaseLoads:
        """``section_load`` is the bem load case from the design loop.

        When it is given, hydrodynamic section forces are that case. Gravity,
        hydrostatic pressure and centrifugal load still follow ``case`` and the
        placeholder site. Without it, the internal hydrodynamic pipeline is
        used (the wind design-load path).
        """
        if section_load is not None:
            return self._from_load_case(model, case, section_load)
        if self.pipeline is None:
            raise ValueError("the internal hydrodynamic pipeline is missing")
        return self._from_pipeline(model, case)

    def _from_pipeline(self, model: BladeModel, case: DesignLoadCase) -> CaseLoads:
        pipeline = self.pipeline
        if pipeline is None:
            raise ValueError("the internal hydrodynamic pipeline is missing")
        g = model.blade
        site = self.site
        aero = replace(model.params.aero, rho=site.rho, gravity=site.gravity,
                       hub_depth=getattr(site, "hub_depth", model.params.aero.hub_depth),
                       mu=getattr(site, "mu", model.params.aero.mu),
                       pitch_deg=getattr(case, "pitch_deg", model.params.aero.pitch_deg))
        r_tip = g.hub_radius + g.span
        omega = case.rotor_speed(r_tip)
        key = (id(model), case.name)
        tangential = getattr(case, "tangential", None)
        hydro = pipeline.run(g, model.dag.table, model.mesh, aero, case.inflow(site),
                                  omega, self._polars.get(key),
                                  tangential(site) if callable(tangential) else None)
        if hydro.polars is not None:
            self._polars.setdefault(key, hydro.polars)
        p = np.array(hydro.pressure.gauge_pressure, dtype=np.float64)
        static = np.zeros_like(p)
        if case.hydrostatic:
            eid = np.asarray(hydro.pressure.element_ids) - 1
            depth = case.depth_of(model.mesh.centroids()[eid], g.hub_radius, site)
            static = site.rho * site.gravity * np.maximum(depth, 0.0)
        # design loads: the partial load factor is applied in every source (see
        # CombinedLoad for why not on the LOAD card)
        gf = float(getattr(case, "load_factor", 1.0))
        pressure = PressureLoad(hydro.pressure.element_ids, gf * (p + static),
                                label="HYDRODYNAMIC+HYDROSTATIC" if case.hydrostatic
                                else "HYDRODYNAMIC")
        loads: list[LoadCaseSource] = []
        sets = [SID_PRESSURE, SID_GRAVITY, SID_TRACTION]
        to_blade = rotor_to_blade(aero.pitch_deg)
        if omega > 0.0:
            axis = to_blade @ np.array(CentrifugalLoad.axis)
            loads.append(CentrifugalLoad(omega, model.mesh.n_nodes + 1,
                                         (float(axis[0]), float(axis[1]), float(axis[2])),
                                         factor=gf))
            sets.append(SID_CENTRIFUGAL)
        gravity = to_blade @ np.asarray(case.gravity_direction())
        loads += [pressure, hydro.traction_load(gf),
                  GravityLoad(gf * site.gravity, (float(gravity[0]), float(gravity[1]),
                                                  float(gravity[2])))]
        loads.append(CombinedLoad(tuple(sets)))
        return CaseLoads(case, tuple(loads), hydro, omega,
                         self._summary(case, hydro, omega, static, model.params.aero.n_blades))

    def _from_load_case(self, model: BladeModel, case: DesignLoadCase,
                        section_load: object) -> CaseLoads:
        """Hydrodynamic section forces from one bem load case. Site data stays."""
        from bem import AerodynamicLoadCase

        from ..design_loop import aerodynamic_load

        if not isinstance(section_load, AerodynamicLoadCase):
            raise TypeError("section_load must be an AerodynamicLoadCase")
        g = model.blade
        site = self.site
        aero = model.params.aero
        omega = case.rotor_speed(g.hub_radius + g.span)
        gf = float(getattr(case, "load_factor", 1.0))
        mesh = model.mesh
        upper = np.asarray(mesh.upper)
        eid = np.nonzero(upper >= 0)[0]
        if eid.size == 0:
            eid = np.arange(mesh.n_elements)
        static = np.zeros(eid.shape, dtype=np.float64)
        if case.hydrostatic:
            depth = case.depth_of(mesh.centroids()[eid], g.hub_radius, site)
            static = site.rho * site.gravity * np.maximum(depth, 0.0)
        label = "HYDROSTATIC" if case.hydrostatic else "HYDROSTATIC (off)"
        pressure = PressureLoad(eid + 1, gf * static, label=label)
        nodal = aerodynamic_load(model, section_load, case.label)
        if gf != 1.0:
            nodal = NodalForceLoad(nodal.nodes, gf * np.asarray(nodal.forces),
                                   nodal.load_set, nodal.label, nodal.subcase_id)
        loads: list[LoadCaseSource] = []
        sets = [SID_PRESSURE, SID_GRAVITY, SID_TRACTION]
        to_blade = rotor_to_blade(aero.pitch_deg)
        if omega > 0.0:
            axis = to_blade @ np.array(CentrifugalLoad.axis)
            loads.append(CentrifugalLoad(omega, mesh.n_nodes + 1,
                                         (float(axis[0]), float(axis[1]), float(axis[2])),
                                         factor=gf))
            sets.append(SID_CENTRIFUGAL)
        gravity = to_blade @ np.asarray(case.gravity_direction())
        loads += [pressure, nodal,
                  GravityLoad(gf * site.gravity, (float(gravity[0]), float(gravity[1]),
                                                  float(gravity[2])))]
        loads.append(CombinedLoad(tuple(sets)))
        return CaseLoads(case, tuple(loads), None, omega,
                         self._load_case_summary(case, section_load, omega, static))

    def _load_case_summary(self, case: DesignLoadCase, section_load: object, omega: float,
                           static: FloatArray) -> dict[str, Any]:
        from bem import AerodynamicLoadCase

        load = section_load if isinstance(section_load, AerodynamicLoadCase) else None
        z = np.zeros(0) if load is None else np.asarray(load.z_m, dtype=np.float64)
        fy = np.zeros(0) if load is None else np.asarray(load.force_y_n_per_m, dtype=np.float64)
        thrust = (float(np.sum(0.5 * (fy[1:] + fy[:-1]) * np.diff(z))) if z.size > 1 else 0.0)
        alpha = (np.zeros(1) if load is None
                 else np.degrees(np.asarray(load.angle_of_attack_rad, dtype=np.float64)))
        site = self.site
        out: dict[str, Any] = {
            "placeholder": f"{PLACEHOLDER}; {NO_FACTORS}",
            "section_forces": SECTION_FORCES,
            "site_depth_m": float(site.depth),
            "case": case.name, "azimuth_deg": case.azimuth_deg,
            "description": case.description,
            "omega_rad_s": omega, "rpm": omega * 60.0 / (2.0 * np.pi),
            "alpha_deg_min_max": [float(alpha.min()), float(alpha.max())],
            "thrust_this_blade_N": thrust,
            "max_hydrostatic_kPa": float(static.max() / 1e3) if static.size else 0.0,
        }
        wave = getattr(case, "wave", None)
        if wave is not None:
            out["wave_steepness_H_over_L"] = wave.steepness(site.depth, site.gravity)
        return out

    def root_loads(self, model: BladeModel, cl: CaseLoads) -> RootLoads:
        """Statics of the applied loads (pressure on element centroids, surface traction on
        its nodes, gravity and centrifugal on lumped nodal masses) about the root centre."""
        from ..export.bdf import node_masses

        m = model.mesh
        pressure = next(x for x in cl.loads if isinstance(x, PressureLoad))
        e = np.asarray(pressure.element_ids) - 1
        f_el = (-np.asarray(pressure.gauge_pressure)[:, None] * m.normals()[e]
                * m.areas()[e][:, None])
        pts = [m.centroids()[e]]
        forces = [f_el]
        traction = next(x for x in cl.loads
                        if isinstance(x, NodalForceLoad) and x.load_set == SID_TRACTION)
        pts.append(m.xyz[np.asarray(traction.nodes)])
        forces.append(np.asarray(traction.forces).reshape(-1, 3))
        mass = node_masses(m, model.properties)
        grav = next(x for x in cl.loads if isinstance(x, GravityLoad))
        g_vec = grav.g * np.asarray(grav.direction)
        pts.append(m.xyz)
        forces.append(mass[:, None] * g_vec)
        cen = [x for x in cl.loads if isinstance(x, CentrifugalLoad)]
        if cen:
            # rotor axis (blade frame at the case's pitch) through the hub
            a = np.asarray(cen[0].axis) / np.linalg.norm(cen[0].axis)
            d = m.xyz - np.asarray(model.hub_center)
            radial = d - (d @ a)[:, None] * a
            pts.append(m.xyz)
            forces.append(mass[:, None] * cen[0].omega_effective**2 * radial)
        x = np.vstack(pts)
        f = np.vstack(forces)  # the sources carry the load factor
        mom = np.cross(x, f).sum(axis=0)  # (Mx, My, Mz) about the root centre
        return RootLoads(f.sum(axis=0), flap=float(-mom[0]), edge=float(-mom[1]),
                         torsion=float(mom[2]))

    def _summary(self, case: DesignLoadCase, hydro: HydroLoadResult, omega: float,
                 static: FloatArray, n_blades: int) -> dict[str, Any]:
        b = hydro.bem
        site = self.site
        v = case.inflow(site)(b.r)
        out: dict[str, Any] = {
            "placeholder": PLACEHOLDER, "case": case.name, "azimuth_deg": case.azimuth_deg,
            "description": case.description,
            "omega_rad_s": omega, "rpm": omega * 60.0 / (2.0 * np.pi),
            "inflow_min_max_m_s": [float(v.min()), float(v.max())],
            "alpha_deg_min_max": [float(np.degrees(b.alpha.min())),
                                  float(np.degrees(b.alpha.max()))],
            "stalled_annuli_beyond_12deg": int((np.abs(np.degrees(b.alpha)) > 12.0).sum()),
            # this blade's loading; rotor totals would assume every blade sees the same
            "thrust_this_blade_N": b.thrust / n_blades, "power_equivalent_W": b.power,
            "max_hydrostatic_kPa": float(static.max() / 1e3) if static.size else 0.0,
        }
        if hasattr(site, "hub_depth"):  # water sites: cavitation is meaningless in air
            out["min_cavitation_margin"] = float(hydro.pressure.cavitation_margin.min())
        wave = getattr(case, "wave", None)
        if wave is not None:
            out["wave_steepness_H_over_L"] = wave.steepness(site.depth, site.gravity)
        return out
