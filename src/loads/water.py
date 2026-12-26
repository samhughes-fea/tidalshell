"""The water loads of one blade, from bem.

``results/`` takes bem's coefficients through this module and never imports bem
itself. The formulas are bem's (its R7); the record of a run names them here.
"""

from __future__ import annotations

from bem import buoyancy_per_length, plate_added_inertia_per_length, plate_added_mass_per_length

#: bem's plate formulas, in the names a run's record uses.
ADDED_MASS_FORMULA = "rho_fluid * pi * (chord/2)**2"
ADDED_INERTIA_FORMULA = "rho_fluid * pi * (chord/2)**4 / 8"

__all__ = [
    "ADDED_INERTIA_FORMULA",
    "ADDED_MASS_FORMULA",
    "buoyancy_per_length",
    "plate_added_inertia_per_length",
    "plate_added_mass_per_length",
]
