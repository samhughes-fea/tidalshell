"""1d-fem rotating-frame and in-water blade modes as labelled variants.

Default rotation terms stay ``none``: still-air eigen, same as today's
production path. ``centrifugal`` and ``centrifugal_coriolis`` solve the blade
modes at the case rotor speed with 1d-fem's rotating-frame terms and pass
those modes to rotor-dynamics for assembly only. The gyroscopic matrix stays
zero there; Coriolis, when selected, lives in the 1d-fem eigenproblem.

``added_mass`` is the top rung: the ``centrifugal_coriolis`` terms plus 1d-fem's
labelled ``strip_heave`` added mass (``results.added_mass``), whose plates the
geometry kernel places per element. It is solved at every case, a parked one
too (still water). No measured in-water frequency is invented. ``results.added_mass``
lists what the model leaves out in bending, twist and edgewise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..model_options import ModelOptions

ADDED_MASS_RUNG = "added_mass"
ROTATING_RUNGS = frozenset({"centrifugal", "centrifugal_coriolis", ADDED_MASS_RUNG})
_AXIS = (0.0, 0.0, 1.0)


def uses_rotating_frame(options: ModelOptions) -> bool:
    """True on the labelled rotating rungs. The default stays still-air."""
    return options.rotation_terms in ROTATING_RUNGS


def uses_added_mass(options: ModelOptions) -> bool:
    """True on the in-water rung: 1d-fem's ``strip_heave`` added mass is on."""
    return options.rotation_terms == ADDED_MASS_RUNG


def solves_variant(options: ModelOptions, omega: float | None) -> bool:
    """True when the selected rung changes the modes at this rotor speed.

    The rotating rungs need a nonzero speed; added mass changes them in still
    water too.
    """
    if uses_added_mass(options):
        return True
    return uses_rotating_frame(options) and omega is not None and float(omega) != 0.0


def gyroscopic_in_blade(options: ModelOptions) -> bool:
    """Coriolis in the 1d-fem eigenproblem. rotor-dynamics G stays zero."""
    return options.rotation_terms in ("centrifugal_coriolis", ADDED_MASS_RUNG)


def strip_heave_ready() -> bool:
    """True when installed 1d-fem takes ``strip_heave`` plates per element."""
    try:
        from onedfem.pre_processing.element_library.added_mass import (  # noqa: F401
            added_mass_per_element,
        )
        from onedfem.processing.eigen.added_mass import (  # noqa: F401
            add_labelled_added_mass,
        )
    except ImportError:
        return False
    return True


def eigen_settings(
        options: ModelOptions, omega: float | None,
        origin: Sequence[float],
        added_mass: Mapping[str, Any] | None = None,
        hydrostatic: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Eigen job settings. Rotation is omitted on ``none`` or at zero speed.

    On the ``added_mass`` rung ``added_mass`` is 1d-fem's per-element
    ``strip_heave`` settings (``StripHeavePlates.settings``) and is required;
    ``hydrostatic`` is 1d-fem's weight-and-buoyancy prestress
    (``Buoyancy.settings``), used when given.
    """
    settings: dict[str, Any] = {
        "solver": {"type": "direct"},
        "eigen": {"num_modes": 6},
    }
    if uses_added_mass(options):
        if added_mass is None:
            raise ValueError(
                "rotation_terms='added_mass' needs the strip_heave plates the geometry "
                "kernel places; this beam has none")
        settings["added_mass"] = dict(added_mass)
        if hydrostatic is not None:
            settings["hydrostatic"] = dict(hydrostatic)
    if not uses_rotating_frame(options):
        return settings
    speed = 0.0 if omega is None else float(omega)
    if speed == 0.0:
        return settings
    settings["rotation"] = {
        "omega": speed,
        "axis": _AXIS,
        "origin": (float(origin[0]), float(origin[1]), float(origin[2])),
        "gyroscopic": gyroscopic_in_blade(options),
        "prestress": True,
    }
    return settings


def overlay_from_tracks(run: Any, rung: str) -> dict[str, dict[str, dict[str, float]]]:
    """Fidelity overlay for rotation-term rungs. Unstored rungs stay out."""
    still = _first_frequency(run, "beam")
    rotating = _first_frequency(run, "beam_rotating")
    by_rung: dict[str, dict[str, float]] = {}
    if still is not None:
        by_rung["none"] = {"first_beam_frequency_hz": still}
    if rung in ROTATING_RUNGS and rotating is not None:
        by_rung[rung] = {"first_beam_frequency_hz": rotating}
    if not by_rung:
        return {}
    return {"rotation_terms": by_rung}


def _first_frequency(run: Any, key: str) -> float | None:
    for case in getattr(run, "run_cases", ()):
        tracks = getattr(case, "tracks", {})
        vibration = tracks.get("blade_vibration") if isinstance(tracks, dict) else None
        if not isinstance(vibration, dict):
            continue
        block = vibration.get(key)
        if not isinstance(block, dict):
            continue
        values = block.get("frequencies_hz")
        if isinstance(values, list) and values and isinstance(values[0], (int, float)):
            return float(values[0])
    return None


def overlay_from_mapping(
        stored: Mapping[str, Mapping[str, Any] | None] | None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Fidelity extra from a dump-held mapping of rung to first frequency."""
    if not isinstance(stored, Mapping):
        return {}
    by_rung: dict[str, dict[str, float]] = {}
    for rung, row in stored.items():
        if not isinstance(row, Mapping):
            continue
        raw = row.get("first_beam_frequency_hz", row.get("frequency_hz"))
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            by_rung[str(rung)] = {"first_beam_frequency_hz": float(raw)}
    if not by_rung:
        return {}
    return {"rotation_terms": by_rung}
