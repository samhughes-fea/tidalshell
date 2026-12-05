"""Blade-page Fidelity from a stored solid 2D section comparison.

anisotropic-section-model #17 writes ``StationComparison.as_dict`` at root and
cap. Reports read that dict when a dump already holds it. Nothing is solved
here, and a published 6x6 is not invented: published cells stay out unless
the stored comparison already holds a number. VABS and BECAS stay absent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

ABSENT = "absent"


def overlay_from_dump(run: Any) -> dict[str, dict[str, dict[str, float]]]:
    """``section_source.solid_2d`` overlay when the dump holds a comparison."""
    definition = getattr(run, "blade_definition", None)
    if not isinstance(definition, Mapping):
        return {}
    stored = definition.get("solid_2d")
    if stored is None:
        stored = definition.get("solid_2d_comparison")
    return overlay_from_comparison(stored)


def overlay_from_comparison(
        stored: object,
) -> dict[str, dict[str, dict[str, float]]]:
    """Map an ASM #17 comparison (or a list of them) to Fidelity extra.

    ``flapwise_ei_nm2`` is the solid ``EI_flap`` at the root station when that
    term is present. ``blade_mass_kg`` is filled only from an explicit blade
    mass on the stored record, never from section mass per length.
    """
    station = _root_station(stored)
    if station is None:
        return {}
    held: dict[str, float] = {}
    flap = _term_solid(station, "EI_flap")
    if flap is None:
        flap = _held_float(station, "flapwise_ei_nm2", "EI_flap")
    if flap is not None:
        held["flapwise_ei_nm2"] = flap
    mass = _held_float(station, "blade_mass_kg", "mass_kg")
    if mass is None and isinstance(stored, Mapping):
        mass = _held_float(stored, "blade_mass_kg", "mass_kg")
    if mass is not None:
        held["blade_mass_kg"] = mass
    if not held:
        return {}
    return {"section_source": {"solid_2d": held}}


def published_from_comparison(stored: object) -> dict[str, float]:
    """Published named terms the stored comparison already holds.

    Missing, null, or ``absent`` cells stay out. A 6x6 is not read or
    converted: BeamDyn-order matrices and invented VABS/BECAS values are not
    written.
    """
    station = _root_station(stored)
    if station is None:
        return {}
    out: dict[str, float] = {}
    flap = _term_published(station, "EI_flap")
    if flap is not None:
        out["flapwise_ei_nm2"] = flap
    mass = _term_published(station, "mass")
    if mass is not None:
        out["mass_per_length"] = mass
    return out


def _root_station(stored: object) -> Mapping[str, Any] | None:
    if isinstance(stored, Mapping):
        if "terms" in stored or "role" in stored or "flapwise_ei_nm2" in stored:
            return stored
        nested = stored.get("stations") or stored.get("comparisons")
        if nested is not None:
            return _root_station(nested)
        return None
    if isinstance(stored, Sequence) and not isinstance(stored, (str, bytes)):
        root = None
        first = None
        for item in stored:
            if not isinstance(item, Mapping):
                continue
            if first is None:
                first = item
            if item.get("role") == "root":
                root = item
                break
        return root if root is not None else first
    return None


def _term_solid(station: Mapping[str, Any], name: str) -> float | None:
    terms = station.get("terms")
    if not isinstance(terms, Mapping):
        return None
    row = terms.get(name)
    if isinstance(row, Mapping):
        return _as_float(row.get("solid"))
    return _as_float(row)


def _term_published(station: Mapping[str, Any], name: str) -> float | None:
    terms = station.get("terms")
    if not isinstance(terms, Mapping):
        return None
    row = terms.get(name)
    if isinstance(row, Mapping):
        return _as_float(row.get("published"))
    return None


def _held_float(record: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key not in record:
            continue
        value = _as_float(record.get(key))
        if value is not None:
            return value
    return None


def _as_float(value: object) -> float | None:
    if value is None or value == ABSENT:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
