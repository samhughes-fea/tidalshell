"""Run the design load case matrix (plan Step 4) and evaluate ply failure per case.

For each DNV-ST-0164 template row on the placeholder site file
(:func:`tidalshell.loads.tidal.placeholder_design_cases`): one MYSTRAN static deck.
Hydrodynamic section forces are the one bem load case from the design loop (kernel
outer shape, one operating point, one section polar). Hydrostatic pressure, gravity
and centrifugal load still follow the placeholder site and the azimuth. Ply stresses
are recovered for the combined subcase (Tsai-Wu, Tsai-Hill, Hashin and maximum stress),
and the envelope is taken over the critical states.

**Every result is a PLACEHOLDER** (generic site data, 30 m depth, no partial safety
factors). The adapted section polar returns Cm = 0; that coefficient is a placeholder.

Usage::

    python scripts/design_cases.py --case x2 --params my_laminate.json --out runs/design
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bem.xfoil import XfoilAnalysis, XfoilCache, XfoilRunner
from convergence import case_params
from ply_failure import fig_map, fig_span, mystran_check, summarise

from tidalshell.aero.polars import PolarSource, StalledAnalyticPolarSource, XfoilPolarSource
from tidalshell.app import BladeModel, create_builder, create_exporter, transverse_chord
from tidalshell.design_loop import (
    CM_PLACEHOLDER,
    blade_load_case,
    operating_point_from_params,
    outer_shape,
    section_polar,
)
from tidalshell.loads.tidal import (
    PLACEHOLDER,
    SECTION_FORCES,
    DesignLoadBuilder,
    DesignLoadCase,
    Site,
    placeholder_design_cases,
)
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.params import ModelParams
from tidalshell.solvers.runner import MYSTRAN_DIALECT, MystranRunner
from tidalshell.strength import (
    FailureEvaluator,
    FailureResults,
    PlyStressRecovery,
    nodal_displacements,
)

COMBINED_SUBCASE = 4
#: one XFOIL cache for every run (polars depend on the section and Reynolds number only)
XFOIL_CACHE = Path(__file__).resolve().parents[1] / "runs" / "xfoil_cache"


def polar_source(kind: str, cache: Path) -> PolarSource:
    if kind == "xfoil":
        bundled = Path(__file__).resolve().parents[1] / "tools" / "xfoil" / "xfoil.exe"
        runner = XfoilRunner(str(bundled) if bundled.exists() else None)
        return XfoilPolarSource(XfoilAnalysis(runner, cache=XfoilCache(cache)))
    return StalledAnalyticPolarSource()


def model_params(case: str, params_json: str | None) -> ModelParams:
    """Mesh settings of the convergence ``case``; structure/materials from ``params_json``."""
    p = case_params(case)
    if params_json:
        q = ModelParams.from_json(params_json)
        p = replace(q, mesh=p.mesh, name=q.name)
    return p


def loop_section_load(model: BladeModel, polars: str) -> Any:
    """The one bem load case the design loop solves, for this model's kernel blade.

    ``polars`` selects the internal Cl, Cd source (``analytic`` or ``xfoil``).
    Cm is 0 (:data:`tidalshell.design_loop.CM_PLACEHOLDER`).
    """
    shape = outer_shape(model)
    point = operating_point_from_params(model.params)
    radii = np.asarray(shape.z_m, dtype=np.float64)
    z = radii - model.blade.hub_radius
    chord = np.asarray(shape.chord_m, dtype=np.float64)
    aero = model.params.aero
    omega = point.rotor_speed_rad_s
    speed = point.inflow.speed_m_s
    w_est = np.hypot(speed * (2.0 / 3.0 if omega > 0.0 else 1.0), omega * radii)
    re = aero.rho * w_est * chord / aero.mu
    provider = polar_source(polars, XFOIL_CACHE).build(model.blade, aero, z, re)
    return blade_load_case(model, point, section_polar(provider, shape))


def run_case(model: BladeModel, builder: DesignLoadBuilder, case: DesignLoadCase, work: Path,
             evaluator: FailureEvaluator, recovery: PlyStressRecovery,
             solver_check: bool = False, section_load: object | None = None
             ) -> tuple[dict[str, Any], FailureResults]:
    """Ply stresses and failure indices always come from the recovery
    (:mod:`tidalshell.strength`, from the solved displacements and rotations). With
    ``solver_check`` the deck also requests MYSTRAN's own ply stresses and the report
    compares them with the recovery for this state (a gate for the final design); without
    it the deck writes displacements and reactions only (fast, for sizing iterations)."""
    cl = builder.build(model, case, section_load=section_load)
    deck_dir = work / case.label.replace("@", "_az")
    exporter = create_exporter(MYSTRAN_DIALECT)
    exporter.deck = replace(exporter.deck, element_output=solver_check)
    exporter.export(model, deck_dir, list(cl.loads))
    res = MystranRunner().run(deck_dir / "model_static.bdf", timeout=7200).raise_on_failure()
    disp = res.read_op2().displacements
    d = nodal_displacements(disp[COMBINED_SUBCASE], model.mesh.n_nodes)
    fr = evaluator.evaluate(recovery.recover(d))
    m = model.mesh
    tip = np.isclose(m.xyz[:, 2], m.stations[-1])
    entry = {"loads": cl.summary,
             "tip_deflection_m": float(np.linalg.norm(d[tip, :3], axis=1).max()),
             "tip_flap_m": float(d[tip, 1].mean()),
             "criteria": summarise(model, fr)}
    if solver_check:
        entry["recovery_vs_mystran"] = mystran_check(model, res, fr, COMBINED_SUBCASE)
    return entry, fr


def envelope(model: BladeModel, results: dict[str, FailureResults]) -> dict[str, Any]:
    """Per criterion: the governing case and value per element, and its maximum."""
    n = model.mesh.n_elements
    out: dict[str, Any] = {}
    names = list(results)
    for crit in next(iter(results.values())).indices:
        stack = np.vstack([results[c].envelope(crit, n).index for c in names])
        if not np.isfinite(stack).any():
            out[crit] = {"max": float("nan"), "unrated": True}
            continue
        idx = np.nan_to_num(stack, nan=-1.0)
        gov = np.argmax(idx, axis=0)
        val = np.nanmax(stack, axis=0)
        k = int(np.nanargmax(val))
        out[crit] = {"max": float(val[k]), "case": names[gov[k]], "element": k + 1,
                     "governing_case_counts": {c: int((gov == i)[np.isfinite(val)].sum())
                                               for i, c in enumerate(names)}}
    return out


def run_matrix(params: ModelParams, mesh_case: str, out: Path, polars: str = "xfoil",
               hydrostatic: bool = True, only: list[str] | None = None, figures: bool = True,
               step_deg: float = 15.0, solver_check: bool = False
               ) -> tuple[BladeModel, dict[str, Any], dict[str, FailureResults]]:
    """Build ``params``; sweep every environment over azimuth, select the critical root load
    states of the envelope (flap-edge plane and flap-edge-torsion space), run FE and ply
    failure for those states. Returns the model, the report and per-state results."""
    from load_envelope import fig_loops, select, sweep
    from load_envelope import report as envelope_report

    out.mkdir(parents=True, exist_ok=True)
    model = create_builder(workers=4).build(params)
    section = loop_section_load(model, polars)
    builder = DesignLoadBuilder(None, Site())
    axes = MaterialAxisCalculator(model.geometry, model.dag.table,
                                  transverse_chord(model)).compute(model.mesh)
    recovery = PlyStressRecovery(model.mesh, model.properties, axes)
    evaluator = FailureEvaluator([c.material for c in model.properties.materials])
    mass = float((model.mesh.areas() * model.properties.element_areal_mass).sum())
    tag = f"{params.name}_{mesh_case}" + ("" if hydrostatic else "_flooded")
    report: dict[str, Any] = {"placeholder": PLACEHOLDER + "; no partial safety factors",
                              "section_forces": SECTION_FORCES,
                              "pitch_moment_coefficient": CM_PLACEHOLDER,
                              "site_depth_m": Site().depth,
                              "model": params.name, "mesh_case": mesh_case, "polars": polars,
                              "hydrostatic": hydrostatic, "shell_mass_kg": mass, "cases": {}}
    results: dict[str, FailureResults] = {}
    from tidal_benchmark_loads import reference_root

    cases, not_represented = placeholder_design_cases(reference_root(), hydrostatic=hydrostatic)
    report["not_represented"] = [{"dlc": m.dlc, "inflow": m.inflow, "reason": m.reason}
                                 for m in not_represented]
    envs = [c for c in cases if not only or c.name in only]
    points, sweep_loads = sweep(model, builder, envs, step_deg, section_load=section)
    crit = select(points)
    report["envelope_points"] = envelope_report(points, crit, sweep_loads)
    if figures:
        fig_loops(points, crit, out, tag)
    for c in crit:
        case = sweep_loads[c.point.label].case
        entry, fr = run_case(model, builder, case, out / "work" / tag, evaluator, recovery,
                             solver_check, section_load=section)
        entry["root_moments_MNm"] = (c.point.moments / 1e6).round(4).tolist()
        results[case.label] = fr
        report["cases"][case.label] = entry
        tw = entry["criteria"]["tsai_wu"]
        print(f"[{case.label}] tip {entry['tip_deflection_m']:.3f} m; Tsai-Wu max "
              f"{tw['max']:.3f} ({tw['feature']} z={tw['xyz'][2]:.2f}, ply {tw['ply']}, "
              f"{tw['mode']}); per feature " + ", ".join(
                  f"{f}={v['max']:.2f}" for f, v in tw["per_feature"].items()), flush=True)
        if figures:
            fig_span(model, fr, out, f"{tag}_{case.label.replace('@', '_az')}")
    report["envelope"] = envelope(model, results)
    (out / f"design_{tag}.json").write_text(json.dumps(report, indent=1))
    if figures and results:
        worst = max(results, key=lambda c: report["cases"][c]["criteria"]["tsai_wu"]["max"])
        fig_map(model, results[worst], out, f"{tag}_{worst}")
    return model, report, results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x2", help="mesh case, as in convergence.py")
    ap.add_argument("--params", default=None, help="laminate/structure JSON (default model)")
    ap.add_argument("--out", default="runs/design")
    ap.add_argument("--polars", choices=["xfoil", "analytic"], default="xfoil")
    ap.add_argument("--no-hydrostatic", action="store_true",
                    help="flooded blade: no hydrostatic pressure difference across the skin")
    ap.add_argument("--only", nargs="*", default=None, help="case names to run")
    ap.add_argument("--solver-check", action="store_true",
                    help="also request MYSTRAN ply stresses and compare with the recovery")
    args = ap.parse_args()
    _, report, _ = run_matrix(model_params(args.case, args.params), args.case, Path(args.out),
                              args.polars, not args.no_hydrostatic, args.only,
                              solver_check=args.solver_check)
    checks = [v["recovery_vs_mystran"] for v in report["cases"].values()
              if "recovery_vs_mystran" in v]
    if checks:
        worst = max(c["max"] for c in checks if c)
        print(f"recovery vs MYSTRAN ply stresses: worst deviation {worst:.2e} of the peak "
              f"over {len(checks)} states")
    print("envelope:", json.dumps(report["envelope"], indent=1))


if __name__ == "__main__":
    main()
