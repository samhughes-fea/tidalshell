"""Solve-quality consistency ladder for a result-levels archive.

The checks are a reported block, not a gate. They do not retune the mesh and
they do not invent a tolerance. The catalogue-rotor mesh-size sweep stays
labelled absent until a stored dump with result-levels sidecars exists.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# 1d-fem #71 (StaticResult, gauss xyz, totals.csv, modal element energy)
# is on origin/main.
ONEDFEM_PIN = "98f661104c222eaaca66fcb22d9458b4368c80fe"
ONEDFEM_PR71 = "https://github.com/samhughes-fea/1d-fem/pull/71"

MESH_SWEEP_ABSENT = {
    "status": "absent",
    "reason": "no stored catalogue-rotor mesh-size dumps with result-levels archives",
    "mesh_sizes": None,
}

NODAL_RULE = (
    "shape-function extrapolation (values_g ≈ N @ values_nodal); "
    "fallback Lagrange interpolation in natural coordinate xi"
)
HALF_WORK_RULE = "strain energy compared with 0.5 U^T F of the assembled load"


def evaluate_ladder(
        *,
        gauss_integrated: np.ndarray,
        element_energy: np.ndarray,
        strain_energy: float | None,
        half_work: float | None,
        applied: np.ndarray | None,
        reaction: np.ndarray | None,
        gauss_field: np.ndarray | None,
        recovered_gauss: np.ndarray | None,
        pin_includes_pr71: bool = False,
) -> dict[str, Any]:
    """Build the five-check block. Nothing here is a pass/fail gate."""
    total = None if strain_energy is None else float(strain_energy)
    if total is None and element_energy.size:
        total = float(np.sum(element_energy))
    checks = {
        "gauss_integrates_to_element": _pair(gauss_integrated, element_energy),
        "element_sums_to_total": _scalar(
            float(np.sum(element_energy)) if element_energy.size else None, total),
        "total_equals_half_work": {
            **_scalar(total, None if half_work is None else float(half_work)),
            "rule": HALF_WORK_RULE,
        },
        "reactions_balance_applied": _balance(applied, reaction),
        "nodal_recovers_gauss": {
            **_fields(gauss_field, recovered_gauss),
            "rule": NODAL_RULE,
        },
    }
    return {
        "gate": False,
        "pin_includes_pr71": bool(pin_includes_pr71),
        "onedfem_pin": ONEDFEM_PIN,
        "onedfem_pr71": ONEDFEM_PR71,
        "mesh_sweep": dict(MESH_SWEEP_ABSENT),
        "checks": checks,
    }


def _pair(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    if left.size == 0 or right.size == 0 or left.shape != right.shape:
        return {"absent": True, "reason": "gauss or element energy is missing"}
    residual = left - right
    return {
        "absent": False,
        "max_abs": float(np.max(np.abs(residual))),
        "relative": _relative_norm(left, right),
    }


def _scalar(left: float | None, right: float | None) -> dict[str, Any]:
    if left is None or right is None:
        return {"absent": True, "reason": "a compared scalar is missing"}
    denom = max(abs(right), abs(left), 1e-30)
    return {
        "absent": False,
        "left": float(left),
        "right": float(right),
        "relative": abs(float(left) - float(right)) / denom,
    }


def _balance(applied: np.ndarray | None, reaction: np.ndarray | None) -> dict[str, Any]:
    if applied is None or reaction is None:
        return {"absent": True, "reason": "applied load or reactions are missing"}
    force = np.asarray(applied, dtype=float).reshape(-1)
    react = np.asarray(reaction, dtype=float).reshape(-1)
    n = min(3, force.size, react.size)
    if n == 0:
        return {"absent": True, "reason": "no translational resultant"}
    residual = force[:n] + react[:n]
    scale = max(float(np.linalg.norm(force[:n])), float(np.linalg.norm(react[:n])), 1e-30)
    return {
        "absent": False,
        "rule": "translational resultant of applied plus reactions",
        "residual": [float(v) for v in residual],
        "relative": float(np.linalg.norm(residual) / scale),
    }


def _fields(actual: np.ndarray | None, recovered: np.ndarray | None) -> dict[str, Any]:
    if actual is None or recovered is None:
        return {"absent": True, "reason": "gauss or recovered nodal field is missing"}
    left = np.asarray(actual, dtype=float)
    right = np.asarray(recovered, dtype=float)
    if left.size == 0 or left.shape != right.shape:
        return {"absent": True, "reason": "recovered gauss shape does not match"}
    return {
        "absent": False,
        "relative": _relative_norm(right, left),
    }


def _relative_norm(left: np.ndarray, right: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(right)), float(np.linalg.norm(left)), 1e-30)
    return float(np.linalg.norm(np.asarray(left) - np.asarray(right)) / denom)
