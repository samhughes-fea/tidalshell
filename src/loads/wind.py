"""Wind environment and IEC 61400-1 (ed. 4) design load cases as quasi-static load states.

IEC 61400-1 defines its load cases for time-domain aeroelastic simulation. Here every
ultimate case is represented by steady states at its extreme instant, each solved with the
steady BEM and swept over the loaded blade's azimuth into the root-load envelope:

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
  loaded blade's tangential direction (cos psi);
* partial load factors — gamma_f per case type (N 1.35, A 1.1, T 1.5; DLC 1.1 1.25),
  applied through the load combination's scale factor.

Fatigue cases (1.2, 2.4, 3.1, 4.1, 6.4) need time series and damage accumulation; they are
listed but not represented. Cone and tilt angles, tower shadow, dynamics and controller
transients are neglected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import brentq

from ..aero.rotor import OperatingPoint, rotor_from_edges, solve_rotor
from ..core.interfaces import PolarProvider
from ..core.types import FloatArray

#: IEC 61400-1 reference wind speeds by class and turbulence intensities by category
V_REF = {"I": 50.0, "II": 42.5, "III": 37.5}
I_REF = {"A+": 0.18, "A": 0.16, "B": 0.14, "C": 0.12}
#: "K": characteristic (unfactored), for comparisons with design-tool and report values
GAMMA_F = {"N": 1.35, "A": 1.1, "T": 1.5, "N1.1": 1.25, "K": 1.0}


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
    load_type: str  # "N", "A", "T" or "N1.1"
    yaw_deg: float = 0.0
    gust: float = 0.0  # uniform addition at the extreme instant
    alpha: float = 0.2  # power-law shear exponent
    shear_vertical: float = 0.0  # transient linear term [m/s per unit (z - z_hub)/D]
    shear_horizontal: float = 0.0  # transient linear term [m/s per unit y/D]
    azimuth_deg: float = 0.0
    hydrostatic: bool = False

    @property
    def label(self) -> str:
        return f"{self.name}@{self.azimuth_deg:g}"

    @property
    def load_factor(self) -> float:
        return GAMMA_F[self.load_type]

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


#: IEC 61400-1 ed. 4 fatigue cases: not represented by quasi-static ultimate states
FATIGUE_DLCS = ("1.2", "2.4", "3.1", "4.1", "6.4")


def iec_dlcs(site: WindSite, control: RotorControl, schedule: ControlSchedule,
             k_ntm: float = 3.0, k_etm: float = 3.0, yaw_step_deg: float = 30.0
             ) -> list[WindLoadCase]:
    """The ultimate IEC 61400-1 ed. 4 cases as quasi-static states (azimuth 0; sweep with
    :func:`tidalshell.loads.tidal.azimuth_sweep`). ``k_*`` are the peak factors of the
    turbulence steady equivalents."""
    vr = schedule.v_rated
    v_op = sorted({max(control.v_in, vr - 2.0), vr, vr + 2.0, control.v_out})
    w_max = np.pi / 30.0 * control.rpm_max
    fine = control.fine_pitch_deg
    out: list[WindLoadCase] = []

    def op(v: float) -> tuple[float, float]:
        return schedule.at(v)

    for v in v_op:
        w, p = op(v)
        tag = f"{v:.1f}"
        out += [
            WindLoadCase(f"1.1_V{tag}", "1.1", f"NTM steady equivalent V+{k_ntm:g}sigma",
                         v, w, p, "N1.1", gust=k_ntm * site.sigma_ntm(v)),
            WindLoadCase(f"1.3_V{tag}", "1.3", f"ETM steady equivalent V+{k_etm:g}sigma",
                         v, w, p, "N", gust=k_etm * site.sigma_etm(v)),
            WindLoadCase(f"1.5_V{tag}_up", "1.5", "EWS vertical, positive", v, w, p, "N",
                         shear_vertical=site.ews_peak(v)),
            WindLoadCase(f"1.5_V{tag}_dn", "1.5", "EWS vertical, negative", v, w, p, "N",
                         shear_vertical=-site.ews_peak(v)),
            WindLoadCase(f"1.5_V{tag}_h", "1.5", "EWS horizontal", v, w, p, "N",
                         shear_horizontal=site.ews_peak(v)),
            WindLoadCase(f"2.1_V{tag}", "2.1", "control fault: overspeed to the maximum rotor "
                         "speed (NTM)", v, w_max, p, "N"),
            WindLoadCase(f"2.2_V{tag}", "2.2", "one blade stuck at fine pitch, overspeed",
                         v, w_max, fine, "A"),
            WindLoadCase(f"2.3_V{tag}", "2.3", "EOG with grid loss: overspeed at the gust "
                         "peak", v, w_max, p, "A", gust=site.eog_gust(v)),
            WindLoadCase(f"3.2_V{tag}", "3.2", "start-up at the EOG peak (pitch at fine, "
                         "rotor at minimum speed)", v, np.pi / 30.0 * control.rpm_min, fine,
                         "N", gust=site.eog_gust(v)),
            WindLoadCase(f"3.3_V{tag}", "3.3", "start-up with extreme direction change",
                         v, np.pi / 30.0 * control.rpm_min, fine, "N",
                         yaw_deg=site.edc_direction_deg(v)),
            WindLoadCase(f"4.2_V{tag}", "4.2", "normal shut-down at the EOG peak (operating "
                         "pitch and speed)", v, w, p, "N", gust=site.eog_gust(v)),
            WindLoadCase(f"5.1_V{tag}", "5.1", "emergency stop: operating state (NTM)",
                         v, w, p, "N"),
            WindLoadCase(f"2.5_V{tag}", "2.5", "low-voltage ride-through: operating state "
                         "(NWP)", v, w, p, "N"),
        ]
    for v in sorted({max(control.v_in, vr - 2.0), vr, vr + 2.0}):
        w, p = op(v)
        out.append(WindLoadCase(f"1.4_V{v:.1f}", "1.4", "ECD at its peak (15 m/s gust with "
                                "direction change)", v, w, p, "N", gust=15.0,
                                yaw_deg=site.ecd_direction_deg(v)))
    feather = 90.0
    for yaw in (-15.0, 15.0):
        out.append(WindLoadCase(f"6.1_yaw{yaw:+.0f}", "6.1", "parked, EWM 50-year, yaw "
                                "misalignment", site.v_e50, 0.0, feather, "N", yaw_deg=yaw,
                                alpha=site.alpha_ewm))
    for yaw in np.arange(-180.0, 180.0, yaw_step_deg):
        out.append(WindLoadCase(f"6.2_yaw{yaw:+.0f}", "6.2", "parked, EWM 50-year, loss of "
                                "grid (any yaw)", site.v_e50, 0.0, feather, "A",
                                yaw_deg=float(yaw), alpha=site.alpha_ewm))
    for yaw in (-30.0, 30.0):
        out.append(WindLoadCase(f"6.3_yaw{yaw:+.0f}", "6.3", "parked, EWM 1-year, extreme "
                                "yaw misalignment", site.v_e1, 0.0, feather, "N", yaw_deg=yaw,
                                alpha=site.alpha_ewm))
    for yaw in (-15.0, 0.0, 15.0):
        out.append(WindLoadCase(f"7.1_yaw{yaw:+.0f}", "7.1", "parked, EWM 1-year, loaded blade "
                                "stuck at fine pitch", site.v_e1, 0.0, fine, "A", yaw_deg=yaw,
                                alpha=site.alpha_ewm))
    for yaw in (-30.0, 30.0):
        out.append(WindLoadCase(f"8.2_yaw{yaw:+.0f}", "8.2", "parked for maintenance, EWM "
                                "1-year, rotor locked (transport/maintenance factor)",
                                site.v_e1, 0.0, feather, "T", yaw_deg=yaw,
                                alpha=site.alpha_ewm))
    return out


def dlc_table(cases: Sequence[WindLoadCase]) -> list[dict[str, Any]]:
    return [{"name": c.name, "dlc": c.dlc, "description": c.description, "v_hub": c.v_hub,
             "rpm": c.omega * 30.0 / np.pi, "pitch_deg": c.pitch_deg, "yaw_deg": c.yaw_deg,
             "gust": c.gust, "gamma_f": c.load_factor} for c in cases]
