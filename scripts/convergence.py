"""Mesh convergence of the blade stiffness and modes (plan Step 1).

Each case scales the chordwise and spanwise element sizes of the solver-report blade
(``conftest.small_params``) by a factor and/or forces extra zone boundaries, runs the
pure-tip-moment static case and the modal case in MYSTRAN, and records

* the shell / beam bending compliance along the span (``solver_report.span_compliance``);
* the first ten natural frequencies, typed by tip motion (``solver_report.classify_modes``).

Usage::

    python scripts/convergence.py --out runs/convergence --cases x1 x0.7 x0.5 x1-shift

Results are cached per case in ``<out>/cases/<name>.json``; delete a file to rerun it.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from solver_report import blade_runs, classify_modes, span_compliance
from visualize import INK2, SERIES, save

from tidalshell.app import BladeModel, create_builder
from tidalshell.params import ModelParams

#: zone boundaries forced in the "-shift" cases: inside the 2.23-4.0 m zone of the x1 mesh,
#: so the 2.4-3.9 m compliance hump either follows the boundaries (mesh) or stays (model)
SHIFT_BOUNDARIES = (3.0,)


def case_params(name: str) -> ModelParams:
    """``x<f>`` scales both element sizes by f; a ``-shift`` suffix forces extra zone
    boundaries."""
    from conftest import small_params

    p = small_params()
    parts = name.split("-")
    f = float(parts[0].lstrip("x"))
    m = replace(p.mesh, chord_element_size=p.mesh.chord_element_size * f,
                span_element_size=p.mesh.span_element_size * f)
    for extra in parts[1:]:
        if extra == "shift":
            m = replace(m, zone_boundaries=SHIFT_BOUNDARIES)
        else:
            raise ValueError(f"unknown case modifier {extra!r}")
    return replace(p, mesh=m)


def run_case(name: str, work: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    model: BladeModel = create_builder(workers=4).build(case_params(name))
    t1 = time.perf_counter()
    runs = blade_runs(model, work / name)
    t2 = time.perf_counter()
    rows = span_compliance(model, runs["moments"])
    modes = classify_modes(model, runs["modal"], n=10)
    st = model.mesh.stations
    return {
        "name": name,
        "n_elements": model.mesh.n_elements,
        "n_nodes": model.mesh.n_nodes,
        "zones": [[float(st[z.first]), float(st[z.last])] for z in model.topology.zones],
        "span": rows,
        "modes": modes,
        "mass": float((model.mesh.areas() * model.properties.element_areal_mass).sum()),
        "time_s": {"build": t1 - t0, "solve": t2 - t1},
    }


def load_or_run(name: str, out: Path, work: Path) -> dict[str, Any]:
    path = out / "cases" / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    res = run_case(name, work)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def on_grid(res: dict[str, Any], key: str, z: np.ndarray) -> np.ndarray:
    zz = np.array([r["z"] for r in res["span"]])
    return np.interp(z, zz, [r[key] for r in res["span"]], left=np.nan, right=np.nan)


def fig_compliance(cases: list[dict[str, Any]], out: Path, tag: str) -> str:
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, key in zip(axs, ("flap", "edge"), strict=True):
        for j, res in enumerate(cases):
            z = [r["z"] for r in res["span"]]
            ax.plot(z, [r[key] for r in res["span"]], color=SERIES[j % len(SERIES)],
                    marker="o", ms=2.5, lw=1.2,
                    label=f"{res['name']} ({res['n_elements']:,} elements)")
            for a, _ in res["zones"][1:]:
                ax.axvline(a, color=SERIES[j % len(SERIES)], lw=0.6, ls=":")
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_ylabel(f"{key}wise shell / beam")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("z [m]")
    axs[0].set_title("Bending compliance ratio along the span (dotted: zone starts per mesh)")
    fig.tight_layout()
    return save(fig, out, f"convergence_compliance_{tag}")


def fig_modes(cases: list[dict[str, Any]], out: Path, tag: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    n = np.array([c["n_elements"] for c in cases])
    for k in range(6):
        f = [c["modes"][k]["f"] for c in cases]
        ax.plot(n, f, marker="o", color=SERIES[k % len(SERIES)],
                label=f"mode {k + 1} ({cases[-1]['modes'][k]['kind']})")
    ax.set_xscale("log")
    ax.set_xlabel("elements")
    ax.set_ylabel("frequency [Hz]")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Natural frequencies against mesh size (MYSTRAN)")
    fig.tight_layout()
    return save(fig, out, f"convergence_modes_{tag}")


def summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Change between consecutive cases: frequencies (first four) and compliance ratio on a
    common z grid (max over the root region z < 4 m and over z >= 4 m)."""
    out = []
    z = np.linspace(0.3, 11.7, 300)
    for a, b in pairwise(cases):
        df = [b["modes"][k]["f"] / a["modes"][k]["f"] - 1 for k in range(4)]
        row: dict[str, Any] = {"from": a["name"], "to": b["name"], "freq_change": df}
        for key in ("flap", "edge"):
            r = on_grid(b, key, z) / on_grid(a, key, z) - 1
            row[f"{key}_change_root"] = float(np.nanmax(np.abs(r[z < 4.0])))
            row[f"{key}_change_outboard"] = float(np.nanmax(np.abs(r[z >= 4.0])))
        out.append(row)
    return {"steps": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/convergence")
    ap.add_argument("--work", default=None)
    ap.add_argument("--cases", nargs="+", default=["x1", "x0.7", "x0.5"])
    ap.add_argument("--tag", default="refine")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "work"
    cases = [load_or_run(c, out, work) for c in args.cases]
    for c in cases:
        print(f"{c['name']:>12}: {c['n_elements']:>7,} el, mass {c['mass']:.2f} kg, "
              f"f = {[round(m['f'], 3) for m in c['modes'][:6]]} "
              f"{[m['kind'] for m in c['modes'][:6]]}, {c['time_s']}", flush=True)
    s = summary(cases)
    print(json.dumps(s, indent=1))
    (out / f"summary_{args.tag}.json").write_text(json.dumps(s, indent=1))
    fig_compliance(cases, out, args.tag)
    fig_modes(cases, out, args.tag)


if __name__ == "__main__":
    main()
