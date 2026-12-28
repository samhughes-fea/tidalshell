"""T5 mesh-convergence series on the partition mesher, solved by shell-fem.

The production mesh is the kernel's partition mesher and its production solver
is shell-fem (tidalshell #50). This re-runs the T5 series on that pair. It
keeps the 2 % rule of ``scripts/kernel_convergence.py`` (plan Step 1) and its
sizes: the solver-report blade at h = 0.04 m and the factors x1, x0.7, x0.5.

Two things differ from the recorded T5 series, and both are forced:

* Frequencies are shell-fem's (``shell_fem.vibration_modes``, root clamped),
  not MYSTRAN's.
* Compliance is the shell's own section curvature per unit tip moment at each
  mesh station, in the twisted-chord frame: about the chord ("flap") and about
  the section normal ("edge"). The recorded series divided it by a section
  integrator's beam compliance. That integrator went with the station network,
  and the beam is the same on every mesh, so the step change between two
  meshes is the same either way.

The Gmsh comparison remesh is not part of this series: shell-fem solves the
kernel mesh only.

Integral parameters are also judged by the grid convergence index (Celik et al.
2008, ``shell_fem.processing.diagnostics.grid_convergence_index``) on the three
meshes, each with its representative size h = (A / N)^(1/2): the first four
frequencies, the mass, and the tip rotation and deflection per unit tip moment
in the tip chord frame. Each gets its observed order with the Richardson
extrapolation to h -> 0 and GCI_fine (Fs 1.25), and the same with the order
fixed at 2 (Fs 3), the formal order of the element.

Usage::

    python scripts/partition_convergence.py --out runs/partition_convergence
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernel_convergence import COLOCATE_M, FACTORS, THRESHOLD

from tidalshell.app import BladeModel, create_builder
from tidalshell.geometry import KernelShellGeometry
from tidalshell.loads.cards import NodalForceLoad
from tidalshell.params import ModelParams
from tidalshell.solvers.shellfem import ShellFemRunner

#: plan Step 1 target size on the solver-report blade (tests/conftest.py small_params)
TARGET_H = 0.04
#: tip moment of each case (N m); the response is linear, so its size only sets the scale
M0 = 1.0e4
N_MODES = 6


def case_params(h: float) -> ModelParams:
    base = ModelParams()
    return replace(base, mesh=replace(base.mesh, chord_element_size=h, span_element_size=h,
                                      field_resolution=0.004, chordal_tolerance=0.002))


def tip_edge(part: Any) -> tuple[np.ndarray, np.ndarray]:
    """The nodes of the skin and web walls at the tip, and the wall length each stands for.

    The length is half of each wall edge that ends at the node. The load and the rigid
    fit at the tip are weighted by it, so neither depends on how the nodes are spaced.
    """
    nodes = np.asarray(part.nodes, dtype=np.float64)
    at_tip = np.isclose(nodes[:, 2], nodes[:, 2].max())
    edges = {(min(a, b), max(a, b))
             for e, s in zip(part.elements, part.surface, strict=True) if s in ("skin", "web")
             for a, b in zip(e, (*e[1:], e[0]), strict=True) if at_tip[a] and at_tip[b]}
    length = np.zeros(len(nodes))
    for a, b in edges:
        half = 0.5 * float(np.linalg.norm(nodes[a] - nodes[b]))
        length[a] += half
        length[b] += half
    tip = np.nonzero(length > 0.0)[0]
    return tip, length[tip]


def _tip_moments(model: BladeModel) -> list[NodalForceLoad]:
    """Two pure couples on the tip's walls: M0 about global x, then about global y."""
    nodes = np.asarray(model.kernel_shell.nodes)  # type: ignore[attr-defined]
    tip, length = tip_edge(model.kernel_shell)
    out = []
    for k, (mx, my) in enumerate(((M0, 0.0), (0.0, M0))):
        forces = NodalForceLoad.pure_moment(nodes, tip, mx, my, weights=length)
        out.append(NodalForceLoad(tip, forces, 90 + k, f"TIP_M{'XY'[k]}", 90 + k))
    return out


def _curvatures(model: BladeModel, run: Any) -> list[dict[str, float]]:
    """Section curvature per unit moment at each interior mesh station, chord frame."""
    part = model.kernel_shell
    nodes = np.asarray(part.nodes)  # type: ignore[attr-defined]
    stations = np.asarray(part.stations, dtype=np.float64)  # type: ignore[attr-defined]
    wall = {int(k) for e, s in zip(part.elements, part.surface, strict=True)  # type: ignore[attr-defined]
            if s in ("skin", "web") for k in e}
    wall_idx = np.array(sorted(wall))
    chord = KernelShellGeometry(model.kernel_blade).chord_directions
    rib_z = [float(nodes[list(e), 2].mean()) for e, s in zip(
        part.elements, part.surface, strict=True) if s == "rib"]  # type: ignore[attr-defined]

    def uz(case: Any) -> np.ndarray:
        d = case.displacements
        return np.array([float(np.asarray(d[int(i) + 1])[2]) for i in wall_idx])

    u = [uz(c) for c in run.cases]
    xyz = nodes[wall_idx]

    def slopes(w: np.ndarray, z: float) -> np.ndarray:
        sel = np.abs(xyz[:, 2] - z) <= 1e-8
        a = np.column_stack([np.ones(int(sel.sum())), xyz[sel, 0], xyz[sel, 1]])
        coef, *_ = np.linalg.lstsq(a, w[sel], rcond=None)
        return coef[1:]

    rows = []
    for k in range(2, stations.size - 2):
        z0, z, z1 = stations[k - 1], stations[k], stations[k + 1]
        if any(min(abs(z0 - r), abs(z - r), abs(z1 - r)) < 1e-6 for r in rib_z):
            continue
        # column j: curvature (d slope / dz) under moment case j
        kap = np.column_stack([(slopes(w, z1) - slopes(w, z0)) / (z1 - z0) for w in u])
        c = chord(np.array([z]))[0, :2]
        n = np.array([-c[1], c[0]])
        # moment about direction m: (mx, my) = M0 * m; curvature about m is kap @ m / M0
        # projected on m (slope gradient rotated by 90 deg gives the rotation axis)
        rows.append({"z": float(z),
                     "flap": float(_about(kap, c) / M0),
                     "edge": float(_about(kap, n) / M0)})
    return rows


def _tip_compliance(model: BladeModel, run: Any) -> dict[str, float]:
    """Tip rotation and deflection per unit tip moment, tip chord frame (rigid fit at the tip).

    Under the moment about the tip chord c, "flap" is the rotation about c and the
    deflection along the normal n; "edge" is the same about n, deflecting along c.
    """
    nodes = np.asarray(model.kernel_shell.nodes)  # type: ignore[attr-defined]
    tip_z = float(nodes[:, 2].max())
    tip, length = tip_edge(model.kernel_shell)
    r = nodes[tip] - np.average(nodes[tip], axis=0, weights=length)
    root_w = np.repeat(np.sqrt(length), 3)
    # u_i = t + theta x r_i, least squares over the tip's walls
    a = np.zeros((3 * tip.size, 6))
    a[0::3, 0] = a[1::3, 1] = a[2::3, 2] = 1.0
    a[0::3, 4], a[0::3, 5] = r[:, 2], -r[:, 1]
    a[1::3, 3], a[1::3, 5] = -r[:, 2], r[:, 0]
    a[2::3, 3], a[2::3, 4] = r[:, 1], -r[:, 0]
    rot = np.zeros((2, 2))
    disp = np.zeros((2, 2))
    for j, case in enumerate(run.cases):
        d = case.displacements
        u = np.concatenate([np.asarray(d[int(i) + 1], dtype=np.float64)[:3] for i in tip])
        x, *_ = np.linalg.lstsq(a * root_w[:, None], u * root_w, rcond=None)
        disp[:, j], rot[:, j] = x[:2] / M0, x[3:5] / M0
    c = KernelShellGeometry(model.kernel_blade).chord_directions(np.array([tip_z]))[0, :2]
    n = np.array([-c[1], c[0]])
    return {"rot_flap": float(abs(c @ rot @ c)), "rot_edge": float(abs(n @ rot @ n)),
            "defl_flap": float(abs(n @ disp @ c)), "defl_edge": float(abs(c @ disp @ n))}


def _about(kap: np.ndarray, m: np.ndarray) -> float:
    """Bending curvature about unit axis ``m`` per moment about ``m``.

    ``kap[:, j]`` is d(grad uz)/dz under unit-direction moment j (x, then y). A
    rotation about axis (ax, ay) tilts uz with gradient (ay, -ax) up to sign.
    """
    grad = kap @ m
    return float(abs(grad @ np.array([m[1], -m[0]])))


def run_case(name: str, h: float, params: ModelParams | None = None) -> dict[str, Any]:
    from shell_fem import BoundaryConditions, vibration_modes

    t0 = time.perf_counter()
    model = create_builder(workers=1).build(case_params(h) if params is None else params)
    t1 = time.perf_counter()
    run = ShellFemRunner().solve(model, _tip_moments(model))
    t2 = time.perf_counter()
    rows = _curvatures(model, run)
    tip = _tip_compliance(model, run)
    blade = run.blade
    del run
    gc.collect()
    modes = vibration_modes(blade, BoundaryConditions().clamp(blade.nodes("root")),  # type: ignore[attr-defined]
                            n_modes=N_MODES)
    t3 = time.perf_counter()
    from shell_fem.processing.diagnostics import mesh_size
    h_rep = mesh_size(blade.mesh)  # type: ignore[attr-defined]
    part = model.kernel_shell
    return {
        "name": name,
        "mesher": "partition",
        "solver": "shell-fem",
        "h": h,
        "n_elements": len(part.elements),  # type: ignore[attr-defined]
        "n_triangles": int(sum(len(e) == 3 for e in part.elements)),  # type: ignore[attr-defined]
        "n_nodes": len(part.nodes),  # type: ignore[attr-defined]
        "n_stations": len(part.stations),  # type: ignore[attr-defined]
        "h_rep": float(h_rep),
        "tip": tip,
        "mass": float((model.mesh.areas() * model.properties.element_areal_mass).sum()),
        "frequencies_hz": [float(f) for f in modes.frequencies_hz],
        "participation": np.asarray(modes.participation).tolist(),
        "span": rows,
        "time_s": {"build": t1 - t0, "static": t2 - t1, "modes": t3 - t2},
    }


def _freq_change(a: dict[str, Any], b: dict[str, Any], n: int = 4) -> list[float]:
    return [fb / fa - 1.0 for fa, fb in zip(a["frequencies_hz"][:n], b["frequencies_hz"][:n],
                                            strict=True)]


def _compliance_change(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    az = np.array([r["z"] for r in a["span"]], dtype=np.float64)
    out: dict[str, float] = {"n": 0}
    pairs = []
    for row in b["span"]:
        if az.size == 0:
            break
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
        out[f"{key}_max_root"] = float(np.max(np.abs(rel[root]))) if root.any() else float("nan")
        out[f"{key}_max_outboard"] = (
            float(np.max(np.abs(rel[outer]))) if outer.any() else float("nan"))
        out[f"{key}_n_over"] = int(np.sum(np.abs(rel) >= THRESHOLD))
    return out


def gci_table(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """GCI and Richardson extrapolation of the integral parameters on three meshes."""
    from shell_fem.processing.diagnostics import grid_convergence_index

    if len(cases) != 3:
        return {}
    h = [c["h_rep"] for c in cases]
    quantities: dict[str, list[float]] = {
        **{f"f{k + 1}_hz": [c["frequencies_hz"][k] for c in cases] for k in range(4)},
        "mass_kg": [c["mass"] for c in cases],
        **{f"tip_{key}": [c["tip"][key] for c in cases]
           for key in ("rot_flap", "rot_edge", "defl_flap", "defl_edge")},
    }
    out = {}
    for name, values in quantities.items():
        obs = grid_convergence_index(h, values)
        two = grid_convergence_index(h, values, order=2.0, safety_factor=3.0)
        out[name] = {
            "values_fine_first": list(obs.values), "h_fine_first": list(obs.h),
            "order": obs.order, "oscillatory": obs.oscillatory,
            "extrapolated": obs.extrapolated, "gci_fine": obs.gci,
            "asymptotic_ratio": obs.asymptotic_ratio,
            "extrapolated_p2": two.extrapolated, "gci_fine_p2": two.gci,
        }
    return out


def evaluate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("flap_median", "edge_median", "flap_max_root", "edge_max_root",
            "flap_max_outboard", "edge_max_outboard")
    steps = []
    for a, b in pairwise(cases):
        f = _freq_change(a, b)
        c = _compliance_change(a, b)
        steps.append({
            "from": a["name"], "to": b["name"],
            "freq_change": f, "compliance": c,
            "mass_change": b["mass"] / a["mass"] - 1.0,
            "freq_within": all(abs(v) < THRESHOLD for v in f),
            "compliance_within": all(abs(c[k]) < THRESHOLD for k in keys
                                     if k in c and np.isfinite(c[k])),
        })
    last = steps[-1] if steps else None
    return {
        "gci": gci_table(cases),
        "threshold": THRESHOLD,
        "steps": steps,
        "freq_gate": "not run" if last is None else ("met" if last["freq_within"] else "not met"),
        "compliance_gate": "not run" if last is None else (
            "met" if last["compliance_within"] else "not met"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/partition_convergence")
    ap.add_argument("--target-h", type=float, default=TARGET_H)
    ap.add_argument("--factors", nargs="+", type=float, default=list(FACTORS))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    cases = []
    for factor in args.factors:
        name = f"x{factor:g}"
        h = args.target_h * factor
        path = out / "cases" / f"{name}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            print(f"running {name} h={h:.4f}", flush=True)
            row = run_case(name, h)
            path.write_text(json.dumps(row, indent=1))
        print(f"  {name}: {row['n_elements']} el, {row['n_stations']} stations, "
              f"mass {row['mass']:.2f} kg, f {[round(f, 4) for f in row['frequencies_hz'][:4]]}, "
              f"{ {k: round(v) for k, v in row['time_s'].items()} }", flush=True)
        cases.append(row)
    report = evaluate(cases)
    summary = {"target_h_m": args.target_h, "factors": args.factors,
               "mesher": "partition", "solver": "shell-fem", "cases": cases, "gate": report}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
