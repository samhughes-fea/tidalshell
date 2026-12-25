"""Timoshenko beam on the anisotropic-section-model 6x6.

The production beam stays Euler-Bernoulli on ElastoDyn scalars. This module
builds the labelled variant: a Timoshenko element whose section stiffness and
mass come from ``ThinWalledSectionAnalysis``, with taper when the geometry supplies
it; 1d-fem adds the pretwist from the element rates. It does not promote that rung. Reports read the
station table this writer stores; they do not call a solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.types import FloatArray
from ..model_options import BEAM_ELEMENT, TIMOSHENKO_ELEMENT, ModelOptions
from .limit_states import BeamModel
from .section_recovery import NAMED_TERMS, named_from_section

_MODULUS_PA = 70.0e9
_KAPPA = 5.0 / 6.0


def element_name(options: ModelOptions) -> str:
    """1d-fem type for the selected beam-theory rung."""
    if options.beam_theory == "timoshenko":
        return TIMOSHENKO_ELEMENT
    return BEAM_ELEMENT


def analysis_from_thin_walled(section: Any, laminates: Mapping[int, Any], *,
                              hoop: str = "deformable") -> tuple[Any, Any]:
    """Contract ``SectionAnalysis`` (frame B) and the solver object it came from."""
    from anisotropic_section_model.section_analysis import SectionAnalysis
    from anisotropic_section_model.thin_walled.section_analysis import (
        ThinWalledSectionAnalysis,
    )

    thin = ThinWalledSectionAnalysis(section, dict(laminates), hoop=hoop)
    return SectionAnalysis.from_thin_walled(thin), thin


def with_geometry(analysis: Any, *, taper: Any = None) -> Any:
    """Apply a ``SectionTaper`` when one is held.

    Pretwist is not applied here. 1d-fem pretwists every assigned section by the element
    ``pretwist_rate`` it is given (``element_1D_base.section_analysis`` calls
    ``sections.element_pretwist``), so a section that already carries it would be
    pretwisted twice. Pass the rates to ``beam_from_analyses`` instead.
    """
    out = analysis
    if taper is not None:
        out = out.with_taper(taper)
    return out


def takes_pretwist(analysis: Any, rate: float) -> bool:
    """Whether the section accepts 1d-fem's pretwist at ``rate`` (rad/m about beam x).

    1d-fem calls ``with_pretwist(-rate)`` on the section in B when an element is built;
    a section that refuses it would fail there, so its element gets rate 0.
    """
    if not rate:
        return True
    try:
        analysis.with_pretwist(-float(rate))
    except ValueError:
        return False
    return True


def beam_from_analyses(
        coordinates: np.ndarray,
        analyses: Sequence[Any],
        distributed: Any,
        outer_profile: np.ndarray,
        *,
        element_type: str = TIMOSHENKO_ELEMENT,
        pretwist_rate: np.ndarray | None = None,
) -> BeamModel:
    """A Timoshenko (or EB) beam whose sections are the given 6x6 analyses."""
    n_elem = int(np.asarray(coordinates).shape[0] - 1)
    if len(analyses) != n_elem:
        raise ValueError(f"need one section analysis per element, got {len(analyses)} for {n_elem}")
    dummy = np.ones(n_elem)
    rho = np.array([_mass_per_length(item) for item in analyses], dtype=float)
    section = {
        "A": dummy.copy(),
        "I_x": np.full(n_elem, 1.0e-6),
        "I_y": np.full(n_elem, 1.0e-6),
        "I_z": np.full(n_elem, 1.0e-6),
        "J_t": np.full(n_elem, 1.0e-6),
        "kappa": np.full(n_elem, _KAPPA),
        "alpha": np.zeros(n_elem),
    }
    material = {
        "E": np.full(n_elem, _MODULUS_PA),
        "G": np.full(n_elem, _MODULUS_PA / 2.6),
        "nu": np.full(n_elem, 0.3),
        "rho": np.maximum(rho, 1.0e-6),
    }
    rates = None if pretwist_rate is None else np.asarray(pretwist_rate, dtype=float)
    return BeamModel(
        np.asarray(coordinates, dtype=float), section, material,
        np.asarray(outer_profile, dtype=float), distributed,
        element_type=element_type,
        section_analyses=tuple(analyses),
        pretwist_rate=rates,
    )


def station_table(analyses: Sequence[Any], stations_m: Sequence[float]) -> list[dict[str, Any]]:
    """Named 6x6 terms per station, for the blade-page Fidelity table."""
    rows = []
    for station, analysis in zip(stations_m, analyses, strict=True):
        named = named_from_section(analysis)
        mass = analysis.mass if isinstance(getattr(analysis, "mass", None), dict) else {}
        shear = getattr(analysis, "shear_centre", (None, None))
        tension = getattr(analysis, "tension_centre", (None, None))
        rows.append({
            "station_m": float(station),
            "named": {name: float(named[name]) for name in NAMED_TERMS if name in named},
            "mass_per_length": _mass_per_length(analysis),
            # mass centre and section centres in B: (X flapwise, Y edgewise)
            "X_m": mass.get("X_m"),
            "Y_m": mass.get("Y_m"),
            "shear_centre": [None if v is None else float(v) for v in shear],
            "tension_centre": [None if v is None else float(v) for v in tension],
            "stiffness": np.asarray(analysis.stiffness, dtype=float).tolist(),
        })
    return rows


def blade_mass_kg(analyses: Sequence[Any], coordinates: np.ndarray) -> float:
    """Integrate mass per length along the beam nodes."""
    coords = np.asarray(coordinates, dtype=float)
    lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    mass = np.array([_mass_per_length(item) for item in analyses], dtype=float)
    return float(np.sum(mass * lengths))


def pretwist_rates(coordinates: FloatArray,
                   placed_twist_rad: Sequence[float] | FloatArray) -> FloatArray:
    """Element pretwist rad/m about 1d-fem's beam axis ``x``, from the kernel's twist.

    ``placed_twist_rad`` is the kernel's placed twist ``tau`` at each node
    (``geometry.blade.placed_twist_rad``): nose up positive, a turn of the section by
    ``-tau`` about the span. 1d-fem's beam axes ``(x, y, z) = (Z, Y, X)`` are a cyclic
    relabelling of the kernel's Cartesian ``(z, x, y)``, so the rate about ``x`` is
    ``-dtau/dz``, as 1d-fem's ``blade_beam_job`` writes it. For a windIO or AeroDyn twist
    ``theta`` (nose down, ``tau = -theta``) that is ``+dtheta/dz``.
    """
    coords = np.asarray(coordinates, dtype=float)
    tau = np.asarray(placed_twist_rad, dtype=float)
    length = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    length = np.maximum(length, 1.0e-12)
    return -(tau[1:] - tau[:-1]) / length


def fidelity_rungs(
        *,
        beam_theory: str,
        section_source: str,
        peak_beam_deflection_m: float | None = None,
        first_beam_frequency_hz: float | None = None,
        blade_mass_kg: float | None = None,
        flapwise_ei_nm2: float | None = None,
        extra: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
        published: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The stored overlay the Fidelity tables read. Missing rungs stay absent."""
    rungs: dict[str, dict[str, dict[str, float]]] = {
        "beam_theory": {beam_theory: {}},
        "section_source": {section_source: {}},
    }
    if peak_beam_deflection_m is not None:
        rungs["beam_theory"][beam_theory]["peak_beam_deflection_m"] = float(peak_beam_deflection_m)
    if first_beam_frequency_hz is not None:
        rungs["beam_theory"][beam_theory]["first_beam_frequency_hz"] = float(
            first_beam_frequency_hz)
    if blade_mass_kg is not None:
        rungs["section_source"][section_source]["blade_mass_kg"] = float(blade_mass_kg)
    if flapwise_ei_nm2 is not None:
        rungs["section_source"][section_source]["flapwise_ei_nm2"] = float(flapwise_ei_nm2)
    if extra:
        for stage, by_rung in extra.items():
            bucket = rungs.setdefault(stage, {})
            for rung, quantities in by_rung.items():
                bucket.setdefault(rung, {}).update(
                    {key: float(value) for key, value in quantities.items()})
    held = {}
    if published:
        held = {key: float(value) for key, value in published.items()}
    return {"rungs": rungs, "published": held}


_PUBLISHED_YAML = Path("reference_results/reference_results.yaml")
# Catalogue quantity names that already match a Fidelity cell. Nothing else is mapped.
_YAML_TO_FIDELITY = {
    "blade_mass": "blade_mass_kg",
    "frequency_1st_flap": "first_beam_frequency_hz",
}


def published_from_catalogue(blade: str, *, station: int = 0) -> dict[str, float]:
    """Named published terms this dump holds. Nothing is invented."""
    from ..io.private_data import blade_folder, private_data_root
    from .section_recovery import load_published

    out: dict[str, float] = {}
    loaded = load_published(blade, station=station)
    if loaded.get("status") == "loaded":
        held = loaded.get("named")
        named = held if isinstance(held, dict) else {}
        flap = named.get("EI_flap")
        if isinstance(flap, (int, float)):
            out["flapwise_ei_nm2"] = float(flap)
        mass = named.get("mass")
        if isinstance(mass, (int, float)):
            out["mass_per_length"] = float(mass)
    root = private_data_root()
    folder = None if root is None else blade_folder(root, blade)
    if folder is None:
        return out
    path = folder / _PUBLISHED_YAML
    if not path.is_file():
        return out
    import yaml

    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return out
    for row in doc.get("results") or []:
        if not isinstance(row, dict):
            continue
        key = _YAML_TO_FIDELITY.get(str(row.get("quantity", "")))
        raw = row.get("value")
        if key is None or not isinstance(raw, (int, float)) or isinstance(raw, bool):
            continue
        out[key] = float(raw)
    return out


def _mass_per_length(analysis: Any) -> float:
    mass = getattr(analysis, "mass", None)
    if isinstance(mass, dict):
        raw = mass.get("m")
        if isinstance(raw, (int, float)):
            return float(raw)
    matrix = getattr(analysis, "mass_matrix", None)
    if callable(matrix):
        array = np.asarray(matrix(), dtype=float)
        if array.shape[0] >= 1:
            return float(array[0, 0])
    return 0.0
