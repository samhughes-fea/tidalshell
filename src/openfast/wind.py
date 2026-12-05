"""InflowWind uniform-wind files (WindType = 2) for IEC 61400-1 deterministic events.

Columns: time, hub-height speed, direction [deg], vertical speed, horizontal linear shear,
power-law exponent, vertical linear shear, gust speed. A linear shear column ``s`` adds
``V s (z - RefHt) / RefLength`` (``RefLength`` = rotor diameter), so a transient term of
``A (z - z_hub) / D`` is the column ``A / V``.

Each event starts at ``t0`` after a settling period at the initial conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.types import FloatArray
from ..loads.wind import WindSite


@dataclass(frozen=True)
class UniformWind:
    time: FloatArray
    speed: FloatArray
    direction_deg: FloatArray
    alpha: float
    vertical_shear: FloatArray  # linear, per unit (z - RefHt) / RefLength, relative to speed
    horizontal_shear: FloatArray

    def write(self, path: str | Path, title: str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [f"! {title}",
                "! Time  Speed  Dir  VertSpeed  HorizShear  PwrLawVShear  LinVShear  Gust"]
        for t, v, d, h, s in zip(self.time, self.speed, self.direction_deg,
                                 self.horizontal_shear, self.vertical_shear, strict=True):
            rows.append(f"{t:9.3f} {v:10.5f} {d:10.5f} 0.0 {h:12.7f} {self.alpha:8.4f} "
                        f"{s:12.7f} 0.0")
        path.write_text("\n".join(rows) + "\n", encoding="latin-1")
        return path


def _grid(t_end: float, dt: float = 0.1) -> FloatArray:
    return np.round(np.arange(0.0, t_end + 0.5 * dt, dt), 6)


def steady(v: float, alpha: float, t_end: float, direction_deg: float = 0.0) -> UniformWind:
    t = np.array([0.0, t_end])
    z = np.zeros(2)
    return UniformWind(t, np.full(2, v), np.full(2, direction_deg), alpha, z, z)


def ecd(site: WindSite, v: float, t0: float, t_end: float, sign: float = 1.0,
        alpha: float = 0.2) -> UniformWind:
    """Extreme coherent gust with direction change: 15 m/s rise and the direction change
    theta_cg, both as 0.5 (1 - cos(pi t / T)) over T = 10 s, then held."""
    t = _grid(t_end)
    tau = np.clip((t - t0) / 10.0, 0.0, 1.0)
    shape = 0.5 * (1.0 - np.cos(np.pi * tau))
    z = np.zeros_like(t)
    return UniformWind(t, v + 15.0 * shape, sign * site.ecd_direction_deg(v) * shape, alpha,
                       z, z)


def ews(site: WindSite, v: float, t0: float, t_end: float, sign: float = 1.0,
        horizontal: bool = False, alpha: float = 0.2) -> UniformWind:
    """Extreme wind shear: transient linear shear ``+- A (1 - cos(2 pi t / T))`` per unit
    (z - z_hub) / D over T = 12 s (A = ``WindSite.ews_amplitude``)."""
    t = _grid(t_end)
    inside = (t >= t0) & (t <= t0 + 12.0)
    trans = np.where(inside, 1.0 - np.cos(2.0 * np.pi * (t - t0) / 12.0), 0.0)
    rel = sign * site.ews_amplitude(v) * trans / v
    z = np.zeros_like(t)
    return UniformWind(t, np.full_like(t, v), z, alpha, z if horizontal else rel,
                       rel if horizontal else z)
