"""Command line: ``python -m tidalshell {build,run,schema,example} ...``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .app import (
    MESH_PRESETS,
    CcxExporter,
    apply_preset,
    create_builder,
    create_exporter,
    create_solver,
    default_loads,
)
from .params import ModelParams, json_schema
from .results.record import (
    ResultRecord,
    from_calculix,
    from_mystran,
    from_nastran,
    from_shell_fem,
)

if TYPE_CHECKING:
    from .aero.pipeline import HydroLoadResult
    from .app import BladeModel
    from .solvers.runner import SolverRunner


def _params(path: str | None, preset: str) -> ModelParams:
    p = ModelParams.from_json(path) if path else ModelParams()
    return apply_preset(p, preset)


def _hydro(model: BladeModel, use_xfoil: bool, cache: Path | None) -> HydroLoadResult:
    from bem import ThinAerofoilCpProvider
    from bem.xfoil import XfoilAnalysis, XfoilCache, XfoilRunner

    from .aero.pipeline import HydroLoadPipeline
    from .aero.polars import AnalyticPolarSource, XfoilPolarSource
    from .aero.pressure_map import XfoilCpSource

    m = model
    if use_xfoil:
        analysis = XfoilAnalysis(XfoilRunner(), cache=XfoilCache(cache))
        pipeline = HydroLoadPipeline(XfoilPolarSource(analysis),
                                     XfoilCpSource(analysis))
    else:
        pipeline = HydroLoadPipeline(AnalyticPolarSource(), ThinAerofoilCpProvider())
    return pipeline.run(m.blade, m.dag.table, m.mesh, m.params.aero)


def _runner(name: str) -> SolverRunner | None:
    from .solvers.runner import MystranRunner, NastranRunner

    if name == "mystran":
        return MystranRunner()
    if name == "nastran":
        return NastranRunner()
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tidalshell", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the shell model and export the Nastran deck")
    b.add_argument("params", nargs="?", help="parameter JSON (default: synthetic 12 m blade)")
    b.add_argument("-o", "--out", default="out")
    b.add_argument("--preset", choices=list(MESH_PRESETS), default="default")
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    b.add_argument("--cache", default=".tidalshell_cache", help="mesh cache dir ('' = off)")
    b.add_argument("--loads", choices=["none", "analytic", "xfoil"], default="none",
                   help="hydrodynamic PLOAD4 subcase source")
    b.add_argument("--msh", help="also write the Gmsh mesh to this .msh file")
    b.add_argument("--solve", choices=["none", "shell-fem", "mystran", "nastran", "calculix"],
                   default="none",
                   help="shell-fem is the production solver for the kernel mesh (static, "
                        "the same PCOMP assignment including cap offset). MYSTRAN, Nastran "
                        "and CalculiX stay the benchmark set and also run the modal deck "
                        "(MYSTRAN: tools/mystran or MYSTRAN_PATH; Nastran: NASTRAN_PATH; "
                        "CalculiX: tools/calculix or CCX_PATH)")
    b.add_argument("-v", "--verbose", action="store_true")
    r = sub.add_parser(
        "run", help="run one named load case through the design loop and write results.json")
    r.add_argument("params", nargs="?", help="parameter JSON (default: synthetic 12 m blade)")
    r.add_argument("--case", required=True, help="name of the one aerodynamic load case")
    r.add_argument("-o", "--out", default="out")
    r.add_argument("--preset", choices=list(MESH_PRESETS), default="default")
    r.add_argument("--modal", required=True,
                   help="blade modal model JSON (frequencies, mode shapes, mass). "
                        "The loop does not recompute modes")
    r.add_argument("--hub", required=True, help="hub and shaft JSON")
    r.add_argument("--polar", required=True,
                   help="section polar JSON: alpha_deg, cl, cd, cm, strictly increasing alpha")
    r.add_argument("--speed", type=float, default=None,
                   help="axial inflow [m/s] (default: the parameter file's aero.velocity)")
    r.add_argument("--density", type=float, default=None,
                   help="fluid density [kg/m^3] (default: aero.rho)")
    r.add_argument("--omega", type=float, default=None,
                   help="rotor speed [rad/s] (default: TSR * speed / tip radius)")
    r.add_argument("--pitch", type=float, default=None,
                   help="collective pitch [deg] (default: aero.pitch_deg)")
    r.add_argument("--blades", type=int, default=None,
                   help="blade count (default: aero.n_blades)")
    r.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("schema", help="print the parameter JSON schema")
    s.add_argument("-o", "--out")
    e = sub.add_parser("example", help="write the default parameter file")
    e.add_argument("path")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(args, "verbose", False) else
                        logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "schema":
        text = json.dumps(json_schema(), indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    if args.cmd == "example":
        ModelParams().to_json(args.path)
        print(f"wrote {args.path}")
        return 0
    if args.cmd == "run":
        return _run(args)

    params = _params(args.params, args.preset)
    if args.msh:
        raise SystemExit(
            "the station-network Gmsh mesh is gone; Gmsh remains the comparison remesher")
    builder = create_builder(args.cache or None, args.workers)
    model = builder.build(params)
    print(f"mesh: {model.mesh.n_nodes} nodes, {model.mesh.n_elements} elements "
          f"({int(model.mesh.is_tri.sum())} tri), {len(model.mesh.stations)} stations, "
          f"{len(model.properties.properties)} properties"
          f"{' [cached mesh]' if model.from_cache else ''}")
    extra = []
    hydro_summary = None
    if args.loads != "none":
        hydro = _hydro(model, args.loads == "xfoil", Path(args.out) / "xfoil_cache")
        extra.extend(hydro.load_cases())
        hydro_summary = hydro.summary()
        print(f"hydro: thrust {hydro.bem.thrust / 1e3:.1f} kN, power {hydro.bem.power / 1e3:.1f}"
              f" kW, Cp {hydro.bem.cp:.3f}, Ct {hydro.bem.ct:.3f}")
    runner = _runner(args.solve)
    exporter = create_exporter(runner.dialect) if runner else create_exporter()
    loads = default_loads(model, extra)
    written = exporter.export(model, args.out, loads)
    if args.solve == "calculix":
        written["model.inp"] = CcxExporter().export(model, args.out, loads)
    if hydro_summary is not None:
        (Path(args.out) / "hydro.json").write_text(json.dumps(hydro_summary, indent=2))
    q = model.quality.failures()
    print(f"quality failures (AR>10, warp>10deg, J<0.5): {q}")
    print("timings [s]: " + ", ".join(f"{k}={v:.2f}" for k, v in model.timings.items()))
    for name, path in written.items():
        print(f"  {name}: {path}")
    if args.solve == "shell-fem":
        solved = create_solver().solve(model, loads)
        for case in solved.cases:
            tip = case.translation(solved.blade.nodes("tip"))  # type: ignore[attr-defined]
            print(f"solved {case.name} with shell-fem: tip translation "
                  f"[{tip[0]:.4g}, {tip[1]:.4g}, {tip[2]:.4g}] m")
        first = solved.cases[0]
        book = ResultRecord(params.name, first.name)
        book.write(from_shell_fem(model, solved, first.name))
        _save_record(book, Path(args.out))
    if runner is not None:
        static_res = None
        modal_res = None
        for deck in ("model_static.bdf", "model_modal.bdf"):
            res = runner.run(Path(args.out) / deck).raise_on_failure()
            print(f"solved {deck}: {res.f06}")
            if deck == "model_modal.bdf":
                freqs = ", ".join(f"{f:.3f}" for f in res.eigenfrequencies()[:6])
                print(f"  first frequencies [Hz]: {freqs}")
                modal_res = res
            else:
                static_res = res
        load = loads[0].subcases()[0]
        if static_res is None or modal_res is None:
            raise RuntimeError("the benchmark solve did not return both decks")
        write = from_nastran if runner.dialect.name == "nastran" else from_mystran
        book = ResultRecord(params.name, load.label)
        book.write(write(model, static_res, modal_res, load.label, load.id))
        _save_record(book, Path(args.out))
    if args.solve == "calculix":
        from .solvers.runner import CcxRunner

        ccx = CcxRunner().run(written["model.inp"]).raise_on_failure()
        freqs = ", ".join(f"{f:.3f}" for f in ccx.eigenfrequencies()[:6])
        print(f"solved model.inp: {ccx.dat}")
        print(f"  first frequencies [Hz]: {freqs}")
        load = loads[0].subcases()[0]
        book = ResultRecord(params.name, load.label)
        book.write(from_calculix(model, ccx, load.label))
        _save_record(book, Path(args.out))
    return 0


def _run(args: argparse.Namespace) -> int:
    """One named load case: :func:`tidalshell.design_loop.run`, then ``results.json``."""
    from .design_loop import operating_point_from_params, run

    params = _params(args.params, args.preset)
    point = operating_point_from_params(
        params, speed_m_s=args.speed, density_kg_m3=args.density,
        rotor_speed_rad_s=args.omega, pitch_deg=args.pitch, n_blades=args.blades)
    run(params, args.case, point, _section_polar(args.polar), _modal_model(args.modal),
        _hub_shaft(args.hub), out_dir=args.out)
    print(f"  results: {Path(args.out) / 'results.json'}")
    return 0


def _section_polar(path: str):  # type: ignore[no-untyped-def]
    """Section polar table. The same Cl, Cd, Cm apply at every aerofoil name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    alpha = np.radians(np.asarray(data["alpha_deg"], dtype=np.float64))
    cl = np.asarray(data["cl"], dtype=np.float64)
    cd = np.asarray(data["cd"], dtype=np.float64)
    cm = np.asarray(data["cm"], dtype=np.float64)
    same = alpha.shape == cl.shape == cd.shape == cm.shape
    if alpha.ndim != 1 or not same:
        raise ValueError("alpha_deg, cl, cd and cm must be lists of the same length")
    if alpha.size < 2 or np.any(np.diff(alpha) <= 0.0):
        raise ValueError("alpha_deg must be strictly increasing")

    def polar(aerofoil: str, alpha_rad: float) -> tuple[float, float, float]:
        if not isinstance(aerofoil, str) or not aerofoil.strip():
            raise ValueError("each aerofoil must be a non-empty string")
        a = float(alpha_rad)
        return (float(np.interp(a, alpha, cl)), float(np.interp(a, alpha, cd)),
                float(np.interp(a, alpha, cm)))

    return polar


def _modal_model(path: str):  # type: ignore[no-untyped-def]
    """Caller-supplied blade modes. This does not solve an eigenproblem."""
    from rotor_dynamics import BladeModalModel

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return BladeModalModel(
        frequencies_hz=np.asarray(data["frequencies_hz"], dtype=np.float64),
        mode_shapes=np.asarray(data["mode_shapes"], dtype=np.float64),
        mass=np.asarray(data["mass"], dtype=np.float64))


def _hub_shaft(path: str):  # type: ignore[no-untyped-def]
    from rotor_dynamics import HubShaft

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    azimuth = data.get("azimuth_rad")
    return HubShaft(
        hub_mass_kg=float(data["hub_mass_kg"]),
        hub_inertia_kg_m2=float(data["hub_inertia_kg_m2"]),
        shaft_stiffness_nm_per_rad=float(data["shaft_stiffness_nm_per_rad"]),
        azimuth_rad=None if azimuth is None else np.asarray(azimuth, dtype=np.float64))


def _save_record(record: ResultRecord, out: Path) -> None:
    path = record.dump(out / "results.json")
    print(f"  results: {path}")


if __name__ == "__main__":
    sys.exit(main())
