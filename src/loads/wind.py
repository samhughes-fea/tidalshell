"""Wind environment and IEC 61400-1 (ed. 4) design load cases as quasi-static load states.

IEC 61400-1 defines its load cases for time-domain aeroelastic simulation. Here every
ultimate case is represented by steady states at its extreme instant, each solved with the
steady BEM and swept over the loaded blade's azimuth into the root-load envelope.

The DLC rows (which cases exist, their wind model, speeds, return periods and safety
class) are read from the design standards template ``design_load_cases/wind/``, and the
partial load factors from the table it names (``design_load_cases/factors/``). This module
holds the environment models and the quasi-static expansion, which are tidalshell's:

* wind fields — normal wind profile (power law, alpha 0.2), steady equivalents of the
  turbulence models (hub speed + ``k`` sigma_1 of the NTM / ETM), the extreme operating gust
  at its peak (EOG), the extreme coherent gust with direction change at its peak (ECD,
  15 m/s with theta_cg), the extreme wind shear transients at their peak (EWS, vertical and
  horizontal), the extreme direction change (EDC, as yaw), the extreme wind model
  (Ve50 = 1.4 V_ref, Ve1 = 0.8 Ve50, alpha 0.11);
* rotor state — the control schedule (optimal tip-speed ratio within the rotor-speed
  limits below rated, rated speed with pitch regulating rated power above), overspeed
  (maximum rotor speed) and blade-stuck faults, idling or parked (feathered);
* yaw — axial component V cos(gamma), in-plane component V sin(gamma) projected on the
  loaded blade's tangential direction (cos psi).

Fatigue rows need time series and damage accumulation; they are reported as not
represented. Cone and tilt angles, tower shadow, dynamics and controller transients are
neglected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import brentq

from ..aero.rotor import OperatingPoint, rotor_from_edges, solve_rotor
from ..core.interfaces import PolarProvider
from ..core.types import FloatArray

if TYPE_CHECKING:
    from .factors import FactorTable

#: IEC 61400-1 reference wind speeds by class and turbulence intensities by category
V_REF = {"I": 50.0, "II": 42.5, "III": 37.5}
I_REF = {"A+": 0.18, "A": 0.16, "B": 0.14, "C": 0.12}


@dataclass(frozen=True)
class WindSite:
    """IEC 61400-1 site from the turbine class (air at standard conditions)."""

    hub_height: float
    rotor_diameter: float
    wind_class: str = "I"
    turbulence: str = "B"
    rho: float = 1.225
    mu: float = 1.81e-5
    gravity: float = 9.81
    alpha_nwp: float = 0.2
    alpha_ewm: float = 0.11

    @property
    def v_ref(self) -> float:
        return V_REF[self.wind_class]

    @property
    def i_ref(self) -> float:
        return I_REF[self.turbulence]

    @property
    def v_ave(self) -> float:
        return 0.2 * self.v_ref

    @property
    def lambda1(self) -> float:
        return 0.7 * self.hub_height if self.hub_height < 60.0 else 42.0

    @property
    def v_e50(self) -> float:
        return 1.4 * self.v_ref

    @property
    def v_e1(self) -> float:
        return 0.8 * self.v_e50

    def sigma_ntm(self, v: float) -> float:
        return self.i_ref * (0.75 * v + 5.6)

    def sigma_etm(self, v: float, c: float = 2.0) -> float:
        return c * self.i_ref * (0.072 * (self.v_ave / c + 3.0) * (v / c - 4.0) + 10.0)

    def eog_gust(self, v: float) -> float:
        s = self.sigma_ntm(v)
        return min(1.35 * (self.v_e1 - v),
                   3.3 * s / (1.0 + 0.1 * self.rotor_diameter / self.lambda1))

    @property
    def v_cg(self) -> float:
        """ECD coherent gust magnitude [m/s]."""
        return 15.0

    def ecd_direction_deg(self, v: float) -> float:
        return 180.0 if v < 4.0 else 720.0 / v

    def edc_direction_deg(self, v: float) -> float:
        s = self.sigma_ntm(v)
        return float(np.degrees(4.0 * np.arctan(s / (v * (1.0 + 0.1 * self.rotor_diameter
                                                         / self.lambda1)))))

    def ews_amplitude(self, v: float) -> float:
        """IEC 61400-1 EWS bracket term per unit (z - z_hub) / D [m/s]: the transient shear is
        this times (1 - cos(2 pi t / T)), so it peaks at twice this value (ews_peak)."""
        return 2.5 + 0.2 * 6.4 * self.sigma_ntm(v) * (self.rotor_diameter / self.lambda1) ** 0.25

    def ews_peak(self, v: float) -> float:
        """Peak transient shear per unit (z - z_hub) / D [m/s] (at t = T / 2)."""
        return 2.0 * self.ews_amplitude(v)


@dataclass(frozen=True)
class RotorControl:
    rpm_min: float
    rpm_rated: float
    rpm_max: float
    tsr: float
    rated_power: float
    v_in: float = 3.0
    v_out: float = 25.0
    fine_pitch_deg: float = 0.0

    @classmethod
    def from_windio(cls, assembly: dict[str, Any], control: dict[str, Any]) -> RotorControl:
        rated = assembly.get("rated_power") or control.get("rated_power")
        if rated is None:
            raise ValueError("the turbine file gives no rated power")
        return cls(float(control["min_rotor_speed"]), float(control["rated_rotor_speed"]),
                   float(control["max_rotor_speed"]), float(control["optimal_tsr"]),
                   float(rated),
                   float(assembly.get("cut_in_wind_speed", 3.0)),
                   float(assembly.get("cut_out_wind_speed", 25.0)),
                   float(control.get("fine_pitch", 0.0)))


@dataclass(frozen=True)
class ControlSchedule:
    """Steady operating points on uniform inflow: rotor speed and pitch against wind speed."""

    v: FloatArray
    omega: FloatArray
    pitch_deg: FloatArray
    power: FloatArray
    thrust: FloatArray
    v_rated: float

    def at(self, v: float) -> tuple[float, float]:
        return float(np.interp(v, self.v, self.omega)), float(np.interp(v, self.v, self.pitch_deg))

    @classmethod
    def solve(cls, polars: PolarProvider, z_edges: FloatArray, chord: FloatArray,
              twist_rad: FloatArray, hub_radius: float, span: float, n_blades: int,
              control: RotorControl, rho: float, v: FloatArray | None = None
              ) -> ControlSchedule:
        rotor = rotor_from_edges(z_edges, chord, twist_rad, hub_radius, span, n_blades)
        r_tip = hub_radius + span
        vv = np.arange(control.v_in, control.v_out + 1e-9, 0.5) if v is None else v
        w_min, w_rated = (np.pi / 30.0 * x for x in (control.rpm_min, control.rpm_rated))
        omega, pitch, power, thrust = [], [], [], []
        fine = np.radians(control.fine_pitch_deg)

        def run(vk: float, w: float, p: float) -> Any:
            return solve_rotor(polars, rotor, OperatingPoint(vk, w, p, rho))

        for vk in vv:
            w = float(np.clip(control.tsr * vk / r_tip, w_min, w_rated))
            res = run(vk, w, fine)
            p = fine
            if res.power > control.rated_power:
                def excess(pp: float, vk: float = vk, w: float = w) -> float:
                    return run(vk, w, pp).power - control.rated_power
                p = brentq(excess, fine, np.radians(45.0), xtol=1e-6)
                res = run(vk, w, p)
            omega.append(w)
            pitch.append(np.degrees(p))
            power.append(res.power)
            thrust.append(res.thrust)
        pw = np.array(power)
        above = np.nonzero(pw >= 0.999 * control.rated_power)[0]
        v_rated = float(vv[above[0]]) if above.size else float(vv[-1])
        return cls(np.asarray(vv), np.array(omega), np.array(pitch), pw, np.array(thrust),
                   v_rated)


# ----------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class WindLoadCase:
    """One quasi-static state of an IEC load case at one azimuth of the loaded blade.

    Compatible with :class:`tidalshell.loads.tidal.DesignLoadBuilder`."""

    name: str
    dlc: str
    description: str
    v_hub: float
    omega: float  # rad/s (0 parked/idling)
    pitch_deg: float  # loaded blade's pitch
    load_factor: float  # gamma_f, from the standard's factor table
    yaw_deg: float = 0.0
    gust: float = 0.0  # uniform addition at the extreme instant
    alpha: float = 0.2  # power-law shear exponent
    shear_vertical: float = 0.0  # transient linear term [m/s per unit (z - z_hub)/D]
    shear_horizontal: float = 0.0  # transient linear term [m/s per unit y/D]
    azimuth_deg: float = 0.0
    hydrostatic: bool = False
    factor_id: str = ""  # the factor table row of load_factor

    @property
    def label(self) -> str:
        return f"{self.name}@{self.azimuth_deg:g}"

    def at(self, azimuth_deg: float) -> WindLoadCase:
        return replace(self, azimuth_deg=float(azimuth_deg))

    def rotor_speed(self, tip_radius: float) -> float:
        return self.omega

    def up(self) -> FloatArray:
        a = np.radians(self.azimuth_deg)
        return np.array([np.sin(a), 0.0, np.cos(a)])

    def gravity_direction(self) -> tuple[float, float, float]:
        u = self.up()
        return (float(-u[0]), 0.0, float(-u[2]))

    def _speed(self, r: FloatArray, site: WindSite) -> FloatArray:
        a = np.radians(self.azimuth_deg)
        z = site.hub_height + np.asarray(r) * np.cos(a)
        y = np.asarray(r) * np.sin(a)
        d = site.rotor_diameter
        v = (self.v_hub + self.gust) * (np.maximum(z, 1.0) / site.hub_height) ** self.alpha
        return np.asarray(v + self.shear_vertical * (z - site.hub_height) / d
                          + self.shear_horizontal * y / d)

    def inflow(self, site: WindSite) -> Callable[[FloatArray], FloatArray]:
        g = np.radians(self.yaw_deg)
        return lambda r: self._speed(r, site) * np.cos(g)

    def tangential(self, site: WindSite) -> Callable[[FloatArray], FloatArray]:
        g, a = np.radians(self.yaw_deg), np.radians(self.azimuth_deg)
        return lambda r: self._speed(r, site) * np.sin(g) * np.cos(a)

    def depth_of(self, xyz: FloatArray, hub_radius: float, site: Any) -> FloatArray:
        return np.zeros(np.asarray(xyz).reshape(-1, 3).shape[0])


#: parked blades with no fault are feathered to this pitch [deg] (tidalshell's choice)
FEATHER_DEG = 90.0


@dataclass(frozen=True)
class QuasiStatic:
    """How tidalshell represents one IEC 61400-1 template row by steady states.

    This is the expansion of a design load case, which is tidalshell's. The rows
    themselves (which DLCs exist, their wind model, speeds, return periods and safety
    class) are read from the design standards template; the factors from its table.

    ``rotor``: ``operating`` (control schedule), ``overspeed`` (maximum rotor speed),
    ``start-up`` (minimum rotor speed) or ``parked``. ``pitch``: ``schedule``, ``fine``
    or ``feather``. ``turbulence_peak`` adds the steady equivalent ``k sigma`` of the
    row's turbulence model (NTM or ETM). ``yaw_deg`` is the yaw set of a parked row;
    ``yaw_sweep`` replaces it by every yaw at the sweep step.
    """

    rotor: str
    pitch: str = "schedule"
    turbulence_peak: bool = False
    yaw_deg: tuple[float, ...] = (0.0,)
    yaw_sweep: bool = False
    note: str = ""


#: The quasi-static realisation of each IEC 61400-1 ed. 4 ultimate row. A template row
#: that is not here is reported as not represented, never guessed.
IEC_QUASI_STATIC: dict[str, QuasiStatic] = {
    "1.1": QuasiStatic("operating", turbulence_peak=True),
    "1.3": QuasiStatic("operating", turbulence_peak=True),
    "1.4": QuasiStatic("operating"),
    "1.5": QuasiStatic("operating"),
    "2.1": QuasiStatic("overspeed", note="control fault: overspeed to the maximum rotor speed"),
    "2.2": QuasiStatic("overspeed", "fine", note="one blade stuck at fine pitch, overspeed"),
    "2.3": QuasiStatic("overspeed", note="grid loss: overspeed at the gust peak"),
    "2.5": QuasiStatic("operating", note="low-voltage ride-through: operating state"),
    "3.2": QuasiStatic("start-up", "fine", note="pitch at fine, rotor at minimum speed"),
    "3.3": QuasiStatic("start-up", "fine", note="pitch at fine, rotor at minimum speed"),
    "4.2": QuasiStatic("operating", note="normal shut-down at the gust peak"),
    "5.1": QuasiStatic("operating", note="emergency stop: operating state"),
    "6.1": QuasiStatic("parked", "feather", yaw_deg=(-15.0, 15.0), note="yaw misalignment"),
    "6.2": QuasiStatic("parked", "feather", yaw_sweep=True, note="loss of grid, any yaw"),
    "6.3": QuasiStatic("parked", "feather", yaw_deg=(-30.0, 30.0),
                       note="extreme yaw misalignment"),
    "7.1": QuasiStatic("parked", "fine", yaw_deg=(-15.0, 0.0, 15.0),
                       note="loaded blade stuck at fine pitch"),
    "8.2": QuasiStatic("parked", "feather", yaw_deg=(-30.0, 30.0),
                       note="parked for maintenance, rotor locked"),
}


@dataclass(frozen=True)
class NotRepresented:
    """A template row, or one of its inflows, with no quasi-static state, and why."""

    dlc: str
    reason: str
    inflow: str = ""


def template_states(rows: Sequence[Mapping[str, Any]], factors: FactorTable | None,
                    site: WindSite, control: RotorControl, schedule: ControlSchedule, *,
                    site_parameters: Sequence[str] = (), k_ntm: float = 3.0,
                    k_etm: float = 3.0, yaw_step_deg: float = 30.0,
                    realisation: Mapping[str, QuasiStatic] | None = None,
                    ) -> tuple[list[WindLoadCase], list[NotRepresented]]:
    """Quasi-static states (azimuth 0; sweep with
    :func:`tidalshell.loads.tidal.azimuth_sweep`) of an IEC 61400-1 template's rows.

    ``rows`` and ``factors`` come from the design standards database
    (:func:`tidalshell.loads.matrix.read_template`,
    :func:`tidalshell.loads.factors.read_factor_table`). Speeds are the row's own,
    expanded as the DLC matrix expands them, with V_in and V_out from the controller
    and V_r from the control schedule. ``factors`` None gives characteristic states
    (gamma_f = 1). ``k_*`` are the peak factors of the turbulence steady equivalents.
    """
    from .factors import load_factor
    from .templates import inflow_points

    plan = IEC_QUASI_STATIC if realisation is None else realisation
    parameters = {"V_in": control.v_in, "V_r": schedule.v_rated, "V_out": control.v_out}
    w_max = np.pi / 30.0 * control.rpm_max
    w_min = np.pi / 30.0 * control.rpm_min
    fine = control.fine_pitch_deg
    out: list[WindLoadCase] = []
    missing: list[NotRepresented] = []
    for row in rows:
        dlc = str(row["id"])
        if row.get("analysis") != "U":
            missing.append(NotRepresented(dlc, "fatigue: needs time series and damage "
                                          "accumulation"))
            continue
        how = plan.get(dlc)
        if how is None:
            missing.append(NotRepresented(dlc, "no quasi-static realisation"))
            continue
        if factors is None:
            gamma, gamma_id = 1.0, "characteristic"
        else:
            found = load_factor(factors, row)
            if isinstance(found, str):
                missing.append(NotRepresented(dlc, found))
                continue
            gamma, gamma_id = found.value, found.id
        model = str(row.get("wind", ""))
        text = f"{row.get('situation', '')}, {model}" + (f": {how.note}" if how.note else "")

        def state(name: str, v: float, *, gust: float = 0.0, yaw: float = 0.0,
                  alpha: float = site.alpha_nwp, shear_v: float = 0.0, shear_h: float = 0.0,
                  how: QuasiStatic = how, text: str = text, dlc: str = dlc,
                  gamma: float = gamma, gamma_id: str = gamma_id) -> WindLoadCase:
            w, p = schedule.at(v)
            if how.rotor == "overspeed":
                w = w_max
            elif how.rotor == "start-up":
                w = w_min
            elif how.rotor == "parked":
                w = 0.0
            if how.pitch == "fine":
                p = fine
            elif how.pitch == "feather":
                p = FEATHER_DEG
            return WindLoadCase(name, dlc, text, v, w, p, gamma, yaw_deg=yaw, gust=gust,
                                alpha=alpha, shear_vertical=shear_v,
                                shear_horizontal=shear_h, factor_id=gamma_id)

        if how.rotor == "parked":
            years = row.get("return_period_y")
            v_ewm = ({50: site.v_e50, 1: site.v_e1}.get(years) if model == "EWM"
                     and isinstance(years, int) else None)
            if v_ewm is None:
                missing.append(NotRepresented(dlc, "a parked row needs the EWM at a 1- or "
                                              "50-year return period"))
                continue
            yaws = (tuple(float(y) for y in np.arange(-180.0, 180.0, yaw_step_deg))
                    if how.yaw_sweep else how.yaw_deg)
            for yaw in yaws:
                out.append(state(f"{dlc}_yaw{yaw:+.0f}", v_ewm, yaw=yaw,
                                 alpha=site.alpha_ewm))
            continue
        for expr, speed, reason in inflow_points(row, parameters, site_parameters, "wind"):
            if speed is None:
                missing.append(NotRepresented(dlc, reason, expr))
                continue
            v = float(speed)
            tag = f"{dlc}_V{v:.1f}"
            if model == "EWS":
                peak = site.ews_peak(v)
                out += [state(f"{tag}_up", v, shear_v=peak), state(f"{tag}_dn", v, shear_v=-peak),
                        state(f"{tag}_h", v, shear_h=peak)]
            elif model == "ECD":
                out.append(state(tag, v, gust=site.v_cg, yaw=site.ecd_direction_deg(v)))
            elif model == "EOG":
                out.append(state(tag, v, gust=site.eog_gust(v)))
            elif model == "EDC":
                out.append(state(tag, v, yaw=site.edc_direction_deg(v)))
            elif model == "ETM":
                out.append(state(tag, v, gust=k_etm * site.sigma_etm(v)
                                 if how.turbulence_peak else 0.0))
            elif model == "NTM":
                out.append(state(tag, v, gust=k_ntm * site.sigma_ntm(v)
                                 if how.turbulence_peak else 0.0))
            elif model == "NWP":
                out.append(state(tag, v))
            else:
                missing.append(NotRepresented(dlc, f"unknown wind model {model!r}", expr))
    return out, missing


def dlc_table(cases: Sequence[WindLoadCase]) -> list[dict[str, Any]]:
    return [{"name": c.name, "dlc": c.dlc, "description": c.description, "v_hub": c.v_hub,
             "rpm": c.omega * 30.0 / np.pi, "pitch_deg": c.pitch_deg, "yaw_deg": c.yaw_deg,
             "gust": c.gust, "gamma_f": c.load_factor, "gamma_f_id": c.factor_id}
            for c in cases]
