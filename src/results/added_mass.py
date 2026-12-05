"""The plates of 1d-fem's labelled ``strip_heave`` added mass, placed by the geometry kernel.

tidalshell only orchestrates here. The geometry is the kernel's: each beam
element's section at its middle gives the chord, the mid-chord point and the
chord direction (the kernel's ``blade.chord_point``, through ``geometry.blade``), in the blade
frame B (``X`` flapwise towards the suction side, ``Y`` edgewise towards the
trailing edge). The added mass and where it acts are 1d-fem's: the Newman /
Theodorsen flat plate ``rho pi (c/2)**2`` per length on the heave of the
mid-chord point, normal to the chord, so a plate off the beam axis couples
heave and torsion. This is a potential-flow model, not a measured frequency in
water. The fluid density is the run's density, with its source.

The beam runs along the span through the origin of the kernel's section plane
(the pitch axis before offsets), so the mid-chord point read in B is its
offset from the beam axis.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: 1d-fem's label of the plate model this module feeds.
STRIP_HEAVE = "strip_heave"


@dataclass(frozen=True)
class StripHeavePlates:
    """One plate per beam element: chord, mid-chord point and chord direction in B.

    ``z`` is each element's section position; ``midchord`` is ``(X, Y)`` from the
    beam axis (m) and ``chord_direction`` ``(X, Y)`` from the leading to the
    trailing edge, both in B.
    """

    rho_fluid: float
    z: np.ndarray
    chord: np.ndarray
    midchord: np.ndarray
    chord_direction: np.ndarray
    density_source: str = ""

    def __post_init__(self) -> None:
        n = np.asarray(self.z).shape[0]
        if not np.isfinite(self.rho_fluid) or self.rho_fluid <= 0.0:
            raise ValueError(f"added mass needs a positive fluid density, got {self.rho_fluid!r}")
        for name, shape in (("chord", (n,)), ("midchord", (n, 2)), ("chord_direction", (n, 2))):
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")

    @property
    def n_elements(self) -> int:
        return int(np.asarray(self.z).shape[0])

    def settings(self) -> dict[str, Any]:
        """1d-fem's ``added_mass`` settings, per element."""
        return {
            "model": STRIP_HEAVE,
            "rho_fluid": float(self.rho_fluid),
            "chord": np.asarray(self.chord, dtype=float),
            "midchord": np.asarray(self.midchord, dtype=float),
            "chord_direction": np.asarray(self.chord_direction, dtype=float),
        }

    def record(self) -> dict[str, Any]:
        """What the run stores: the model, its density and the added-mass axis in B."""
        from onedfem.pre_processing.element_library.added_mass import (
            STRIP_HEAVE_FORMULA,
            strip_heave_added_mass_per_length,
        )

        return {
            "model": STRIP_HEAVE,
            "formula": STRIP_HEAVE_FORMULA,
            "rho_fluid_kg_m3": float(self.rho_fluid),
            "density_source": self.density_source,
            "frame": "B (X flapwise to suction, Y edgewise to trailing edge)",
            "geometry": "implicit-geometry-kernel chord_point at each element's section",
            "z_m": [float(v) for v in self.z],
            "chord_m": [float(v) for v in self.chord],
            "added_mass_axis_m": np.asarray(self.midchord, dtype=float).round(9).tolist(),
            "added_mass_per_length_kg_m": [
                float(strip_heave_added_mass_per_length(self.rho_fluid, c)) for c in self.chord],
            "note": "labelled potential-flow model; not a measured frequency in water",
        }


def plates_from_kernel(kernel: Any, z_sections: Sequence[float] | np.ndarray, rho_fluid: float,
                       density_source: str = "") -> StripHeavePlates:
    """The plate of each element from the kernel blade's sections at ``z_sections``."""
    from ..geometry.blade import chord_points_b

    z = np.asarray(z_sections, dtype=float).reshape(-1)
    leading = chord_points_b(kernel, z, 0.0)
    trailing = chord_points_b(kernel, z, 1.0)
    middle = chord_points_b(kernel, z, 0.5)
    along = trailing[:, :2] - leading[:, :2]
    chord = np.linalg.norm(along, axis=1)
    if np.any(chord <= 0.0):
        raise ValueError("the kernel blade has a zero chord at an element section")
    return StripHeavePlates(
        rho_fluid=float(rho_fluid), z=z, chord=chord, midchord=middle[:, :2].copy(),
        chord_direction=along / chord[:, None], density_source=density_source)
