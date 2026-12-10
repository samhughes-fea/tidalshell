"""Why the frequencies converge slowly: where each element takes its laminate.

The kernel partition mesh is solved by shell-fem on three meshes (h = 0.16, 0.08 and
0.04 m) and the integral parameters are judged by the grid convergence index with
Richardson extrapolation to h -> 0 (Celik et al. 2008; shell-fem's
``grid_convergence_index``). Three cases:

* ``root``: production. Each skin or web element takes the laminate of its bay's
  root station, so the stepped laminate lags every ply drop by up to one bay.
* ``mid``: the same mesh with each element's laminate taken at its bay's mid-span
  (``MeshParams.laminate_station = "mid"``).
* ``const``: spanwise-constant layups (no ply drops), root-station sampling. The
  laminate then does not depend on h at all; it is a different blade, a control.

For each case the script writes the first four frequencies and the mass on each mesh,
the observed order p, the extrapolated value and GCI_fine, plus a figure of each
frequency's change from its extrapolated value against h. Each case solves three
meshes (about 15 minutes, up to 6 GB); finished meshes are reused from ``--out``.

Usage::

    python examples/laminate_sampling_gci.py [--cases root mid const]
        [--out runs/examples/laminate_sampling_gci]
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import partition_convergence as series

from tidalshell.params import LayupSpec, ModelParams, PlyGroupSpec

SIZES = (0.16, 0.08, 0.04)

#: spanwise-constant layups for the control: the default blade's mid-span stacks held
#: from root to tip
CONSTANT_LAYUPS = (
    LayupSpec("skin", (PlyGroupSpec("triax_glass", 0.0012, 0.0, 8, 0.0, 1e3),)),
    LayupSpec("spar_cap", (PlyGroupSpec("ud_glass", 0.001, 0.0, 18, 0.0, 1e3),), base="skin"),
    LayupSpec("web", (
        PlyGroupSpec("biax_glass", 0.001, 45.0, 2, 0.0, 1e3),
        PlyGroupSpec("foam", 0.015, 0.0, 1, 0.0, 1e3),
        PlyGroupSpec("biax_glass", 0.001, -45.0, 2, 0.0, 1e3),
    )),
    LayupSpec("rib", (PlyGroupSpec("biax_glass", 0.001, 45.0, 8, 0.0, 1e3),)),
)


def case_params(case: str, h: float) -> ModelParams:
    p = series.case_params(h)
    if case == "mid":
        return replace(p, mesh=replace(p.mesh, laminate_station="mid"))
    if case == "const":
        return replace(p, layups=CONSTANT_LAYUPS)
    return p


def run(case: str, out: Path) -> dict[str, Any]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in SIZES:
        path = folder / f"h{h:g}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            print(f"{case}: solving h = {h:g} m", flush=True)
            row = series.run_case(f"h{h:g}", h, case_params(case, h))
            path.write_text(json.dumps(row, indent=1))
            gc.collect()
        rows.append(row)
    return {"cases": rows, "gci": series.gci_table(rows)}


def figure(results: dict[str, dict[str, Any]], out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for k, ax in enumerate(axes):
        name = f"f{k + 1}_hz"
        for case, res in results.items():
            g = res["gci"][name]
            h = np.array(g["h_fine_first"])
            v = np.array(g["values_fine_first"])
            ref = g["extrapolated_p2"]
            ax.plot(h, 100.0 * (v / ref - 1.0), "o-",
                    label=f"{case}: p = {g['order']:.2f}")
        ax.set_title(f"mode {k + 1}")
        ax.set_xlabel("representative h (m)")
        ax.set_xlim(left=0.0)
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("change from the p = 2 extrapolation (%)")
    fig.tight_layout()
    fig.savefig(out / "frequency_convergence.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["root", "mid", "const"],
                    choices=["root", "mid", "const"])
    ap.add_argument("--out", default=str(ROOT / "runs" / "examples" / "laminate_sampling_gci"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {case: run(case, out) for case in args.cases}
    (out / "summary.json").write_text(json.dumps(results, indent=1))
    figure(results, out)
    for case, res in results.items():
        for name, g in res["gci"].items():
            print(f"{case:5s} {name:14s} p = {g['order']:5.2f}  GCI = {100 * g['gci_fine']:6.3f} %"
                  f"  (p = 2: {100 * g['gci_fine_p2']:6.3f} %)")


if __name__ == "__main__":
    main()
