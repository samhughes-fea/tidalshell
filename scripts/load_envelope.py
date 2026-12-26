"""Root load envelope of the design load cases (plan Step 4).

Sweeps every DNV-ST-0164 template row on the placeholder site file over azimuth
(rotating cases trace closed loops in the flap-edge plane; parked cases give one point per
parked azimuth). Hydrodynamic section
forces are the one bem load case from the design loop. Gravity, hydrostatic pressure and
centrifugal load still follow the azimuth and the placeholder site. Root loads are the
statics of those applied loads. Critical states are the extremes along directions in the
(flap, edge) plane and in (flap, edge, torsion) space.

**PLACEHOLDER** site data (30 m depth) and no partial safety factors. The adapted section
polar returns Cm = 0; that coefficient is a placeholder.

Usage::

    python scripts/load_envelope.py --case x2 [--params laminate.json] --out runs/envelope
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import INK2, SERIES, save

from tidalshell.app import BladeModel
from tidalshell.design_loop import CM_PLACEHOLDER
from tidalshell.loads.envelope import (
    AXES,
    CriticalState,
    LoadPoint,
    critical_states,
    directions_2d,
    directions_3d,
    hull_2d,
)
from tidalshell.loads.tidal import (
    PLACEHOLDER,
    SECTION_FORCES,
    CaseLoads,
    DesignLoadBuilder,
    DesignLoadCase,
    Site,
    azimuth_sweep,
    placeholder_design_cases,
)


def sweep(model: BladeModel, builder: DesignLoadBuilder, cases: list[DesignLoadCase],
          step_deg: float = 15.0, *, section_load: object
          ) -> tuple[list[LoadPoint], dict[str, CaseLoads]]:
    """``section_load`` is the bem load case shared by every azimuth and sea state."""
    points: list[LoadPoint] = []
    loads: dict[str, CaseLoads] = {}
    for case in azimuth_sweep(cases, step_deg):
        cl = builder.build(model, case, section_load=section_load)
        rl = builder.root_loads(model, cl)
        points.append(LoadPoint(case.label, case.name, case.azimuth_deg, rl.vector(), rl.force))
        loads[case.label] = cl
    return points, loads


def select(points: list[LoadPoint], n_2d: int = 12, torsion: bool = True
           ) -> list[CriticalState]:
    """Critical states for the 2D directions plus (optionally) the 3D ones, de-duplicated."""
    dirs = directions_2d(n_2d)
    if torsion:
        dirs = np.vstack([dirs, directions_3d()])
    return critical_states(points, dirs)


def fig_loops(points: list[LoadPoint], crit: list[CriticalState], out: Path, tag: str) -> str:
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    names = list(dict.fromkeys(p.case for p in points))
    pairs = ((0, 1), (0, 2), (1, 2))
    for ax, (i, j) in zip(axs, pairs, strict=True):
        for k, name in enumerate(names):
            pts = sorted((p for p in points if p.case == name), key=lambda p: p.azimuth_deg)
            xy = np.vstack([p.moments[[i, j]] for p in pts]) / 1e6
            ring = np.vstack([xy, xy[:1]])
            ax.plot(ring[:, 0], ring[:, 1], color=SERIES[k % len(SERIES)], lw=1.4,
                    marker="o", ms=2.5, label=name)
            ax.annotate("0°", xy[0], fontsize=6, color=SERIES[k % len(SERIES)])
        if (i, j) == (0, 1):
            h = hull_2d(points) / 1e6
            ax.plot(h[:, 0], h[:, 1], color=INK2, lw=1, ls="--", label="envelope (hull)")
        for c in crit:
            v = c.point.moments[[i, j]] / 1e6
            ax.plot(*v, marker="*", ms=9, color="black", ls="none")
            if (i, j) == (0, 1):
                ax.annotate(c.point.label, v, fontsize=6, xytext=(3, 3),
                            textcoords="offset points")
        ax.axhline(0, color=INK2, lw=0.5)
        ax.axvline(0, color=INK2, lw=0.5)
        ax.set_xlabel(f"M_{AXES[i]} [MN m]")
        ax.set_ylabel(f"M_{AXES[j]} [MN m]")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Blade root load envelope over azimuth, {tag} (* critical states) - "
                 f"{PLACEHOLDER}, no safety factors", fontsize=9)
    fig.tight_layout()
    return save(fig, out, f"root_envelope_{tag}")


def report(points: list[LoadPoint], crit: list[CriticalState],
           loads: dict[str, CaseLoads]) -> dict[str, Any]:
    return {
        "placeholder": PLACEHOLDER + "; no partial safety factors",
        "section_forces": SECTION_FORCES,
        "pitch_moment_coefficient": CM_PLACEHOLDER,
        "site_depth_m": Site().depth,
        "convention": "blade frame at the root centre: flap = -Mx (thrust positive), "
                      "edge = -My (in-plane load in the direction of rotation positive), "
                      "torsion = Mz; moments of the applied loads (root reaction = minus)",
        "points": [{"label": p.label, "case": p.case, "azimuth_deg": p.azimuth_deg,
                    "flap_Nm": float(p.moments[0]), "edge_Nm": float(p.moments[1]),
                    "torsion_Nm": float(p.moments[2]), "force_N": p.force.round(1).tolist(),
                    "thrust_this_blade_N": loads[p.label].summary["thrust_this_blade_N"]}
                   for p in points],
        "critical": [{"label": c.point.label, "directions": [list(d) for d in c.directions]}
                     for c in crit],
    }


def main() -> None:
    from design_cases import loop_section_load, model_params

    from tidalshell.app import create_builder

    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x2")
    ap.add_argument("--params", default=None)
    ap.add_argument("--out", default="runs/envelope")
    ap.add_argument("--polars", choices=["xfoil", "analytic"], default="xfoil")
    ap.add_argument("--step", type=float, default=15.0, help="azimuth step [deg]")
    ap.add_argument("--no-hydrostatic", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = model_params(args.case, args.params)
    model = create_builder(workers=4).build(params)
    section = loop_section_load(model, args.polars)
    builder = DesignLoadBuilder(None, Site())
    from tidal_benchmark_loads import reference_root

    cases, _ = placeholder_design_cases(reference_root(), hydrostatic=not args.no_hydrostatic)
    points, loads = sweep(model, builder, cases, args.step, section_load=section)
    crit = select(points)
    tag = f"{params.name}_{args.case}" + ("_flooded" if args.no_hydrostatic else "")
    fig_loops(points, crit, out, tag)
    (out / f"envelope_{tag}.json").write_text(json.dumps(report(points, crit, loads), indent=1))
    for c in crit:
        m = c.point.moments / 1e6
        print(f"critical {c.point.label:>24}: flap {m[0]:7.3f} edge {m[1]:7.3f} torsion "
              f"{m[2]:7.3f} MN m  ({len(c.directions)} directions)")


if __name__ == "__main__":
    main()
