"""The plates of 1d-fem's labelled ``strip_heave`` added mass, placed by the geometry kernel.

tidalshell only orchestrates here. The geometry is the kernel's: each beam
element's section at its middle gives the chord, the mid-chord point and the
chord direction (the kernel's ``blade.chord_point``, through ``geometry.blade``), in the blade
frame B (``X`` flapwise towards the suction side, ``Y`` edgewise towards the
trailing edge). The added mass and where it acts are 1d-fem's: the Newman /
Theodorsen flat plate ``rho pi (c/2)**2`` per length on the heave of the
mid-chord point, normal to the chord, so a plate off the beam axis couples
heave and torsion, plus the plate's rotary added inertia ``rho pi (c/2)**4 / 8``
about its mid-chord on the section's pitch (1d-fem's ``rotary_inertia``). This
is a potential-flow model, not a measured frequency in water. The fluid
density is the run's density, with its source.

Buoyancy (``Buoyancy``) is the other half of the blade in water. The kernel's
``oml_area`` gives each element's displaced area and its centroid in B (a
sealed blade); 1d-fem's ``hydrostatic`` prestress puts the section's weight and
the buoyancy ``rho g A`` on the beam in the gravity field of the parked blade,
and solves the modes about that static state. Neither changes the mass.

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
    #: The plate's pitch added inertia about its mid-chord (1d-fem ``rotary_inertia``).
    rotary_inertia: bool = True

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
            "rotary_inertia": bool(self.rotary_inertia),
        }

    def record(self) -> dict[str, Any]:
        """What the run stores: the model, its density and the added-mass axis in B."""
        from onedfem.pre_processing.element_library.added_mass import (
            STRIP_HEAVE_FORMULA,
            STRIP_PITCH_FORMULA,
            strip_heave_added_mass_per_length,
            strip_pitch_added_inertia_per_length,
        )

        pitch = ([float(strip_pitch_added_inertia_per_length(self.rho_fluid, c))
                  for c in self.chord] if self.rotary_inertia else None)
        return {
            "model": STRIP_HEAVE,
            "formula": STRIP_HEAVE_FORMULA,
            "rotary_inertia": bool(self.rotary_inertia),
            "rotary_formula": STRIP_PITCH_FORMULA if self.rotary_inertia else None,
            "rotary_added_inertia_kg_m2_per_m": pitch,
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


def gravity_in_b(azimuth_deg: float, g: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Gravity on a blade at ``azimuth_deg`` (0 at 12 o'clock) in B, ``(X, Y, Z)`` m/s**2.

    The rotor-aligned blade frame of ``loads.cards`` (``x`` towards the trailing
    edge in the rotor plane, ``y`` downstream along the rotor axis, ``z`` root to
    tip) has the blade pointing up ``(sin a, 0, cos a)``. It is turned into the
    pitched blade frame (``rotor_to_blade``) and relabelled to B, whose ``(X, Y)``
    are the frame's ``(y, x)`` (kernel decision 0025).
    """
    from ..loads.cards import rotor_to_blade

    a = np.radians(float(azimuth_deg))
    down = -float(g) * np.array([np.sin(a), 0.0, np.cos(a)])
    xyz = rotor_to_blade(float(pitch_deg)) @ down
    return np.array([xyz[1], xyz[0], xyz[2]])


@dataclass(frozen=True)
class Buoyancy:
    """Weight and buoyancy of each beam element in water, for 1d-fem's ``hydrostatic`` prestress.

    ``area`` is the kernel's displaced (outer-mould-line) area at each element's
    section and ``centre`` its centroid ``(X, Y)`` from the beam axis in B.
    ``gravity_b`` is gravity in B (``gravity_in_b``); the beam's axes are B's
    ``(Z, Y, X)`` (span along ``x``, rotor axis along ``z``), which ``settings``
    uses to hand 1d-fem a global vector.
    """

    rho_fluid: float
    gravity_b: np.ndarray
    z: np.ndarray
    area: np.ndarray
    centre: np.ndarray
    density_source: str = ""
    azimuth_deg: float = 0.0
    weight: bool = True

    def __post_init__(self) -> None:
        n = np.asarray(self.z).shape[0]
        if not np.isfinite(self.rho_fluid) or self.rho_fluid <= 0.0:
            raise ValueError(f"buoyancy needs a positive fluid density, got {self.rho_fluid!r}")
        if np.asarray(self.gravity_b).shape != (3,):
            raise ValueError("gravity_b must be (X, Y, Z) in B")
        for name, shape in (("area", (n,)), ("centre", (n, 2))):
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if np.any(np.asarray(self.area) <= 0.0):
            raise ValueError(
                "the kernel blade has a zero outer-mould-line area at an element section")

    def gravity_beam(self) -> tuple[float, float, float]:
        """Gravity in the beam's global axes: B ``(X, Y, Z)`` is beam ``(z, y, x)``."""
        g = np.asarray(self.gravity_b, dtype=float)
        return float(g[2]), float(g[1]), float(g[0])

    def settings(self) -> dict[str, Any]:
        """1d-fem's ``hydrostatic`` settings, per element."""
        return {
            "gravity": self.gravity_beam(),
            "weight": bool(self.weight),
            "rho_fluid": float(self.rho_fluid),
            "area": np.asarray(self.area, dtype=float),
            "centre": np.asarray(self.centre, dtype=float),
        }

    def record(self) -> dict[str, Any]:
        """What the run stores: the loads, their density and the buoyancy axis in B."""
        g = float(np.linalg.norm(self.gravity_b))
        return {
            "model": "weight and buoyancy prestress (1d-fem hydrostatic)",
            "formula": "buoyancy per length = rho_fluid * g * A_oml, at the OML centroid",
            "rho_fluid_kg_m3": float(self.rho_fluid),
            "density_source": self.density_source,
            "azimuth_deg": float(self.azimuth_deg),
            "gravity_b_m_s2": [float(v) for v in self.gravity_b],
            "weight": bool(self.weight),
            "frame": "B (X flapwise to suction, Y edgewise to trailing edge)",
            "geometry": "implicit-geometry-kernel oml_area at each element's section (sealed)",
            "z_m": [float(v) for v in self.z],
            "area_m2": [float(v) for v in self.area],
            "buoyancy_axis_m": np.asarray(self.centre, dtype=float).round(9).tolist(),
            "buoyancy_per_length_n_m": [float(self.rho_fluid * g * a) for a in self.area],
            "note": "dead loads at the undeformed section; they change the stiffness, not the mass",
        }


def buoyancy_from_kernel(kernel: Any, z_sections: Sequence[float] | np.ndarray, rho_fluid: float,
                         gravity_b: Sequence[float] | np.ndarray, density_source: str = "",
                         azimuth_deg: float = 0.0) -> Buoyancy:
    """Each element's displaced area and buoyancy centre from the kernel blade at ``z_sections``."""
    from ..geometry.blade import oml_areas_b

    z = np.asarray(z_sections, dtype=float).reshape(-1)
    area, centre = oml_areas_b(kernel, z)
    return Buoyancy(rho_fluid=float(rho_fluid), gravity_b=np.asarray(gravity_b, dtype=float),
                    z=z, area=area, centre=centre, density_source=density_source,
                    azimuth_deg=float(azimuth_deg))
