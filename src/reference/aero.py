"""Aerodynamic data of windIO reference blades: polars at the BEM stations.

Each station's polar blends the two file airfoils that bracket its relative thickness,
linearly in thickness, the same rule the geometry uses for the shapes (cylinders included).
Files give one Reynolds number per airfoil; the polars cover -180..180 deg, so no
post-stall extrapolation is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..aero.polars import Polar, PolarSource, StationPolarSet
from ..core.interfaces import PolarProvider
from ..core.types import FloatArray
from ..io.windio import WindIOBlade


@dataclass
class WindIOPolarSource(PolarSource):
    blade: WindIOBlade

    def _polar(self, rthick: float) -> Polar:
        foils = sorted(self.blade.airfoils, key=lambda a: a.rthick)
        ts = np.array([a.rthick for a in foils])
        if rthick <= ts[0]:
            k, w = 0, 0.0
        elif rthick >= ts[-1]:
            k, w = len(ts) - 2, 1.0
        else:
            k = int(np.searchsorted(ts, rthick) - 1)
            w = float((rthick - ts[k]) / max(ts[k + 1] - ts[k], 1e-12))
        a, b = foils[k].polars[0], foils[min(k + 1, len(foils) - 1)].polars[0]
        alpha = np.union1d(a.alpha_deg, b.alpha_deg)
        cl = (1 - w) * np.interp(alpha, a.alpha_deg, a.cl) + w * np.interp(alpha, b.alpha_deg, b.cl)
        cd = (1 - w) * np.interp(alpha, a.alpha_deg, a.cd) + w * np.interp(alpha, b.alpha_deg, b.cd)
        cm = (1 - w) * np.interp(alpha, a.alpha_deg, a.cm) + w * np.interp(alpha, b.alpha_deg, b.cm)
        return Polar(np.radians(alpha), cl, cd, cm)

    def build(self, geometry: object, aero: object, z: FloatArray,
              reynolds: FloatArray) -> PolarProvider:
        w = self.blade
        polars = [self._polar(float(w.rthick(w.s(float(zk))))) for zk in z]
        r = w.hub_radius + np.asarray(z, dtype=np.float64)
        return StationPolarSet(list(r), polars)
