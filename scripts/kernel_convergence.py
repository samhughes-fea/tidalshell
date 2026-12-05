"""Mesh-convergence gate (plan Step 1) on the kernel production mesh.

The series is the kernel's own target size. For the solver-report blade
(``small_params``) that size is ``min(chord_element_size, span_element_size)``
and the stations are the ones ``mesh_stations`` builds at that size. The same
factors as Step 1 (×1, ×0.7, ×0.5) scale it. At each level the T4 Gmsh remesher
runs at that same element size.

The tolerance is the suite's acceptance tolerance: 2 % on the
first four frequencies and on the shell/beam compliance. It is not loosened.

Usage::

    python scripts/kernel_convergence.py --out runs/kernel_convergence
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from solver_report import blade_runs, classify_modes, span_compliance

from tidalshell.app import BladeModel, create_builder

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


def target_h() -> float:
    """Element size the production mesh uses on the solver-report blade."""
    from conftest import small_params

    mesh = small_params().mesh
    return min(mesh.chord_element_size, mesh.span_element_size)


def case_params(h: float) -> Any:
    """Solver-report blade with both element sizes set to ``h``.

    The kernel mesh and the comparison remesh both take
    ``min(chord, span)``, so this is one element size and the station count
    that size produces.
    """
    from conftest import small_params

    base = small_params()
    return replace(base, mesh=replace(base.mesh, chord_element_size=h, span_element_size=h))


def _properties(model: BladeModel, h: float, cache: dict[float, Any]) -> list[Any]:
    """The recorded series is the gate. The station-network beam that built it is gone."""
    del model, h, cache
    raise RuntimeError(
        "the station-network section beam is gone; the 2% gate is the recorded series "
        "in tests/data/kernel_convergence.json")


def run_case(name: str, h: float, *, kernel: bool, work: Path,
             cache: dict[float, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = create_builder(workers=1, kernel_mesh=kernel).build(case_params(h))
    t1 = time.perf_counter()
    props = _properties(model, h, cache)
    model.section_properties = lambda props=props: props  # type: ignore[method-assign]
    t2 = time.perf_counter()
    runs = blade_runs(model, work / name)
    t3 = time.perf_counter()
    rows = span_compliance(model, runs["moments"])
    modes = classify_modes(model, runs["modal"], n=6)
    return {
        "name": name,
        "mesher": "kernel" if kernel else "gmsh",
        "h": h,
        "n_elements": model.mesh.n_elements,
        "n_nodes": model.mesh.n_nodes,
        "n_stations": len(model.mesh.stations),
        "stations": [float(z) for z in model.mesh.stations],
        "mass": float((model.mesh.areas() * model.properties.element_areal_mass).sum()),
        "modes": modes,
        "span": rows,
        "time_s": {"build": t1 - t0, "sections": t2 - t1, "solve": t3 - t2},
    }


def load_or_run(name: str, h: float, *, kernel: bool, out: Path, work: Path,
                cache: dict[float, Any]) -> dict[str, Any]:
    path = out / "cases" / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    res = run_case(name, h, kernel=kernel, work=work, cache=cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/kernel_convergence")
    ap.add_argument("--work", default=None)
    ap.add_argument("--target-h", type=float, default=None)
    ap.add_argument("--factors", nargs="+", type=float, default=list(FACTORS))
    ap.add_argument("--meshers", nargs="+", choices=("kernel", "gmsh"), default=["kernel", "gmsh"])
    args = ap.parse_args()
    h0 = args.target_h if args.target_h is not None else target_h()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "work"
    cache: dict[float, Any] = {}
    built: dict[tuple[str, str], dict[str, Any]] = {}
    for factor in args.factors:
        h = h0 * factor
        label = f"x{factor:g}"
        for mesher in args.meshers:
            name = f"{mesher}-{label}"
            print(f"running {name} h={h:.4f}", flush=True)
            built[(mesher, label)] = load_or_run(
                name, h, kernel=(mesher == "kernel"), out=out, work=work, cache=cache)
            row = built[(mesher, label)]
            print(f"  {row['n_elements']} el, {row['n_stations']} stations, "
                  f"mass {row['mass']:.2f} kg, "
                  f"f {[round(m['f'], 4) for m in row['modes'][:4]]} "
                  f"{[m['kind'] for m in row['modes'][:4]]} {row['time_s']}", flush=True)
    cases = []
    for factor in args.factors:
        label = f"x{factor:g}"
        if ("kernel", label) in built and ("gmsh", label) in built:
            cases.append({"name": label, "h": h0 * factor,
                          "kernel": built[("kernel", label)], "gmsh": built[("gmsh", label)]})
    report = evaluate(cases) if len(cases) >= 1 else {}
    summary = {"target_h_m": h0, "factors": args.factors, "cases": cases, "gate": report,
               "legacy_step1": LEGACY}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
