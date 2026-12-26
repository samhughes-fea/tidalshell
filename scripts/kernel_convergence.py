"""Mesh-convergence gate (plan Step 1) on the recorded kernel and Gmsh series.

The series in ``tests/data/kernel_convergence.json`` was solved in MYSTRAN at the
solver-report blade's element size and the factors x1, x0.7 and x0.5, on the kernel mesh and
on the Gmsh remesh, with the compliance taken against a section integrator that is no longer
in this package. ``evaluate`` applies the rule to it; ``scripts/partition_convergence.py``
runs the series afresh with shell-fem.

The tolerance is the suite's acceptance tolerance: 2 % on the
first four frequencies and on the shell/beam compliance. It is not loosened.

Usage::

    python scripts/kernel_convergence.py
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

RECORDED = Path(__file__).resolve().parents[1] / "tests" / "data" / "kernel_convergence.json"
#: plan Step 1, unchanged
THRESHOLD = 0.02
#: stations this close count as the same place (the Step 1 co-location)
COLOCATE_M = 0.06
FACTORS = (1.0, 0.7, 0.5)
#: the published legacy-stack Step 1 result, so a move can be stated against it
LEGACY = {
    "freq_change_x0.7_to_x0.5": [0.0005, 0.0030],
    "mass_kg": {"x1": 546.8, "x0.7": 547.0, "x0.5": 546.4},
    "compliance_x0.7_to_x0.5": {
        "flap_median": 0.004, "edge_median": 0.003,
        "flap_max_outboard": 0.031, "edge_max_outboard": 0.036,
        "flap_max_root": 0.039, "edge_max_root": 0.086,
    },
}


def _freq_change(a: dict[str, Any], b: dict[str, Any]) -> list[float]:
    return [b["modes"][k]["f"] / a["modes"][k]["f"] - 1.0 for k in range(4)]


def _compliance_change(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    """Change of ``b`` relative to ``a`` at stations within ``COLOCATE_M``."""
    az = np.array([r["z"] for r in a["span"]], dtype=np.float64)
    out: dict[str, float] = {"n": 0}
    if az.size == 0:
        return out
    pairs = []
    for row in b["span"]:
        j = int(np.argmin(np.abs(az - row["z"])))
        if abs(float(az[j]) - row["z"]) <= COLOCATE_M:
            pairs.append((a["span"][j], row))
    out["n"] = len(pairs)
    if not pairs:
        return out
    z = np.array([p[1]["z"] for p in pairs])
    for key in ("flap", "edge"):
        rel = np.array([p[1][key] / p[0][key] - 1.0 for p in pairs])
        out[f"{key}_median"] = float(np.median(np.abs(rel)))
        root, outer = z < 2.5, z >= 2.5
        out[f"{key}_max_root"] = float(np.max(np.abs(rel[root]))) if np.any(root) else float("nan")
        out[f"{key}_max_outboard"] = (
            float(np.max(np.abs(rel[outer]))) if np.any(outer) else float("nan"))
    return out


def _within(values: list[float] | dict[str, float], keys: tuple[str, ...] = ()) -> bool:
    if isinstance(values, dict):
        nums = [values[k] for k in keys if k in values and np.isfinite(values[k])]
    else:
        nums = list(values)
    return bool(nums) and all(abs(v) < THRESHOLD for v in nums)


def evaluate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 1 on the kernel series, and the kernel against the Gmsh series.

    ``cases`` is ordered coarse to fine. Each item has ``kernel`` and ``gmsh``.
    """
    steps = []
    matched = []
    for a, b in pairwise(cases):
        k_freq = _freq_change(a["kernel"], b["kernel"])
        g_freq = _freq_change(a["gmsh"], b["gmsh"])
        k_comp = _compliance_change(a["kernel"], b["kernel"])
        g_comp = _compliance_change(a["gmsh"], b["gmsh"])
        steps.append({
            "from": a["name"], "to": b["name"],
            "kernel_freq_change": k_freq,
            "gmsh_freq_change": g_freq,
            "kernel_compliance": k_comp,
            "gmsh_compliance": g_comp,
            "kernel_freq_within": _within(k_freq),
            "kernel_compliance_within": _within(
                k_comp, ("flap_median", "edge_median", "flap_max_root", "edge_max_root",
                         "flap_max_outboard", "edge_max_outboard")),
        })
    for row in cases:
        freq = _freq_change(row["gmsh"], row["kernel"])
        comp = _compliance_change(row["gmsh"], row["kernel"])
        matched.append({
            "name": row["name"], "h": row["h"],
            "freq_kernel_over_gmsh": freq,
            "compliance_kernel_over_gmsh": comp,
            "freq_within": _within(freq),
            "compliance_within": _within(
                comp, ("flap_median", "edge_median", "flap_max_root", "edge_max_root",
                       "flap_max_outboard", "edge_max_outboard")),
        })
    finest = steps[-1] if steps else None
    converged = matched[-1] if matched else None
    comp_keys = ("flap_median", "edge_median", "flap_max_root", "edge_max_root",
                 "flap_max_outboard", "edge_max_outboard")
    move: dict[str, Any] = {}
    if finest is not None:
        legacy_band = LEGACY["freq_change_x0.7_to_x0.5"]
        move["kernel_freq_change_vs_legacy_band"] = [
            float(v - legacy_band[0]) for v in finest["kernel_freq_change"]]
        legacy_c = LEGACY["compliance_x0.7_to_x0.5"]
        move["kernel_compliance_minus_legacy"] = {
            k: finest["kernel_compliance"].get(k, float("nan")) - legacy_c[k] for k in comp_keys}
    move["mass_minus_legacy_kg"] = {
        row["name"]: row["kernel"]["mass"] - LEGACY["mass_kg"][row["name"]]
        for row in cases if row["name"] in LEGACY["mass_kg"]}

    def flag(row: dict[str, Any] | None, key: str) -> str:
        if row is None:
            return "not run"
        return "met" if row[key] else "not met"

    return {
        "threshold": THRESHOLD,
        "steps": steps,
        "matched": matched,
        "kernel_freq_gate": flag(finest, "kernel_freq_within"),
        "kernel_compliance_gate": flag(finest, "kernel_compliance_within"),
        "kernel_matches_gmsh_freq": flag(converged, "freq_within"),
        "kernel_matches_gmsh_compliance": flag(converged, "compliance_within"),
        "move_from_legacy_step1": move,
    }


def main() -> None:
    print(json.dumps(evaluate(json.loads(RECORDED.read_text())["cases"]), indent=1))


if __name__ == "__main__":
    main()
