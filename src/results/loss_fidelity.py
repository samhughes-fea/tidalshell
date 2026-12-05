"""Analysis-only Prandtl / Buhl variants. Production default stays ``none``.

Reports read stored dumps only. Exp_001 is never invented: published aero
numbers are stored only when the caller already holds that comparison.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..loads.matrix import aerodynamic_load_case
from ..model_options import RUNGS

Polar = Callable[[str, float], tuple[float, float, float]]

_LOSS_RUNGS = RUNGS["loss_model"]
_KEYS = (
    ("thrust_n", "rotor_thrust_n"),
    ("power_w", "rotor_power_w"),
    ("root_flap_nm", "root_flap_nm"),
    ("root_edge_nm", "root_edge_nm"),
)


def record_loss_variants(
    shape: Any,
    operating_point: Any,
    polar: Polar,
) -> dict[str, dict[str, float] | None]:
    """Solve each held loss-model rung. A failed rung is stored as null.

    Does not call :meth:`~tidalshell.model_options.ModelOptions.require_stage`.
    """
    recorded: dict[str, dict[str, float] | None] = {}
    for model in _LOSS_RUNGS:
        try:
            load = aerodynamic_load_case(
                shape, operating_point, polar, loss_model=model)
        except (RuntimeError, ValueError):
            recorded[model] = None
            continue
        recorded[model] = summarise_load(load)
    return recorded


def summarise_load(load: Any) -> dict[str, Any]:
    """Rotor thrust, power and root moments from a solved load case."""
    z = np.asarray(load.z_m, dtype=np.float64)
    fx = np.asarray(load.force_x_n_per_m, dtype=np.float64)
    fy = np.asarray(load.force_y_n_per_m, dtype=np.float64)
    n_blades = int(load.operating_point.n_blades)
    omega = float(load.operating_point.rotor_speed_rad_s)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    if z.size < 2:
        raise ValueError("a load case needs at least two stations to integrate")
    thrust = n_blades * float(trapz(fy, z))
    torque = n_blades * float(trapz((-fx) * z, z))
    lever = z - z[0]
    flap = n_blades * float(trapz(fy * lever, z))
    edge = n_blades * float(trapz((-fx) * lever, z))
    return {
        "thrust_n": thrust,
        "power_w": torque * omega,
        "root_flap_nm": flap,
        "root_edge_nm": edge,
        "loss_model": load.loss_model,
    }


def overlay_from_variants(
        variants: Mapping[str, Mapping[str, Any] | None],
) -> dict[str, dict[str, dict[str, float]]]:
    """Fidelity extra for stored loss-model rungs. Missing rungs stay out."""
    by_rung: dict[str, dict[str, float]] = {}
    for rung in _LOSS_RUNGS:
        row = variants.get(rung)
        if not isinstance(row, Mapping):
            continue
        kept = _quantity_map(row)
        if kept:
            by_rung[rung] = kept
    if not by_rung:
        return {}
    return {"loss_model": by_rung}


def overlay_from_load(load: Mapping[str, Any] | None, rung: str
                      ) -> dict[str, dict[str, dict[str, float]]]:
    """One selected rung from a stored case load. Unstored quantities stay out."""
    if not isinstance(load, Mapping):
        return {}
    kept = _quantity_map(load)
    if not kept:
        return {}
    return {"loss_model": {rung: kept}}


def overlay_from_run(run: Any, rung: str) -> dict[str, dict[str, dict[str, float]]]:
    """Selected-rung overlay from the first solved case load on ``run``."""
    for case in getattr(run, "run_cases", ()):
        extra = overlay_from_load(getattr(case, "load", None), rung)
        if extra:
            return extra
    return {}


def published_from_exp001(raw: Mapping[str, Any] | None) -> dict[str, float]:
    """Numeric published loads only when Exp_001 is already labelled on ``raw``."""
    if not isinstance(raw, Mapping):
        return {}
    if raw.get("source") != "Exp_001" and raw.get("exp001") is not True:
        return {}
    return _quantity_map(raw)


def _quantity_map(row: Mapping[str, Any]) -> dict[str, float]:
    kept: dict[str, float] = {}
    for src, dest in _KEYS:
        raw = row.get(dest, row.get(src))
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            kept[dest] = float(raw)
    return kept
