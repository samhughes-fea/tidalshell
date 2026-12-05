"""CalculiX full-blade cross-check against MYSTRAN (plan Step 2).

One model, two solvers, the same load sources: centrifugal, hydrodynamic (BEM pressure),
gravity and their combination, the pure tip moments of the stiffness runs, and the modes.

Compared quantities:

* total mass;
* support reactions against the applied loads (both solvers);
* mean tip translation per load case and the section rotation under the moments (applied
  as nodal force couples, no rigid fixture);
* the shell / beam bending compliance along the span;
* the first ten natural frequencies and their mode types.

CalculiX reports RF as the internal force at the supports, so load that its consistent
load vector puts directly on the clamped root nodes is not in RF (MYSTRAN's SPC forces include
it). That share is integrated here with the S8R shape functions over the root elements, so
the reaction check is exact rather than approximate.

The reference-rotor benchmark reads a stored comparison for one reference blade when
that solver's binary has started and the stored result names that blade. Tip translation
is copied only when that result names the same load case. This script does not build or
solve the reference blade.

Usage::

    python scripts/ccx_crosscheck.py --case x1 --out runs/crosscheck
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from convergence import case_params
from solver_report import M0, classify_shapes, span_compliance_u
from visualize import INK2, SERIES, save

from tidalshell.app import BladeModel, CcxExporter, create_builder, create_exporter, default_loads
from tidalshell.composite.materials import Ply
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.export.bdf import node_masses
from tidalshell.export.ccx import ccx_load_cases, to_s8r
from tidalshell.loads.cards import (
    SID_TRACTION,
    CentrifugalLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
)
from tidalshell.solvers.runner import MYSTRAN_DIALECT, CcxRunner, MystranRunner

STATIC = ["CENTRIFUGAL", "HYDRODYNAMIC", "HYDRODYNAMIC TRACTION", "GRAVITY", "COMBINED"]
N_MODES = 10


# ----------------------------------------------------------------------------- loads
def hydro_load(model: BladeModel, xfoil: bool) -> list[Any]:
    from bem import ThinAerofoilCpProvider
    from bem.xfoil import XfoilAnalysis, XfoilRunner

    from tidalshell.aero.pipeline import HydroLoadPipeline
    from tidalshell.aero.polars import AnalyticPolarSource, XfoilPolarSource
    from tidalshell.aero.pressure_map import XfoilCpSource

    if xfoil:
        analysis = XfoilAnalysis(XfoilRunner())
        pipe = HydroLoadPipeline(XfoilPolarSource(analysis),
                                 XfoilCpSource(analysis))
    else:
        pipe = HydroLoadPipeline(AnalyticPolarSource(), ThinAerofoilCpProvider())
    return pipe.run(model.geometry, model.dag.table, model.mesh,
                    model.params.aero).load_cases()


def uniform_laminate(model: BladeModel, thickness: float = 0.0036) -> BladeModel:
    """Diagnostic: the model with one triax laminate of one thickness everywhere, so
    CalculiX forms knots only at geometric kinks (TE, web and rib junctions), not at ply
    drops (a knot forms wherever the elements meeting at a node differ in thickness)."""
    n = model.mesh.n_elements
    mat = model.library.material("triax_glass")
    props = ElementProperties(np.ones(n, np.int32), model.properties.element_theta,
                              np.full(n, thickness), np.full(n, mat.rho * thickness),
                              (ShellProperty(1, "uniform", (Ply(mat.name, thickness, 0.0),)),),
                              (MaterialCard(1, mat),))
    return replace(model, properties=props)


def applied_totals(model: BladeModel, loads: list[Any]) -> dict[str, np.ndarray]:
    """Resultant applied force of each static case (lumped masses, exact for the totals)."""
    m = model.mesh
    masses = node_masses(m, model.properties)
    out: dict[str, np.ndarray] = {}
    for src in loads:
        if isinstance(src, CentrifugalLoad):
            r = m.xyz - np.asarray(model.hub_center)
            r[:, 1] = 0.0  # rotor axis along y through the hub
            out["CENTRIFUGAL"] = (masses[:, None] * src.omega**2 * r).sum(0)
        elif isinstance(src, PressureLoad):
            e = np.asarray(src.element_ids) - 1
            out["HYDRODYNAMIC"] = (-np.asarray(src.gauge_pressure)[:, None] * m.normals()[e]
                                   * m.areas()[e][:, None]).sum(0)
        elif isinstance(src, GravityLoad):
            out["GRAVITY"] = masses.sum() * src.g * np.asarray(src.direction)
        elif isinstance(src, NodalForceLoad) and src.load_set == SID_TRACTION:
            out[src.label] = np.asarray(src.forces).sum(0)
    out["COMBINED"] = sum((out[k] for k in STATIC[:-1]), np.zeros(3))
    return out


def _s8r_shape(xi: float, eta: float) -> np.ndarray:
    """Serendipity shape functions, node order of S8R (corners, then mid-sides 12 23 34 41)."""
    c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    n = [0.25 * (1 + xi * a) * (1 + eta * b) * (xi * a + eta * b - 1) for a, b in c]
    n += [0.5 * (1 - xi**2) * (1 - eta), 0.5 * (1 + xi) * (1 - eta**2),
          0.5 * (1 - xi**2) * (1 + eta), 0.5 * (1 - xi) * (1 - eta**2)]
    return np.asarray(n)


def root_share(model: BladeModel, loads: list[Any]) -> dict[str, np.ndarray]:
    """Consistent (S8R) load on the clamped root nodes per static case: the part of the
    applied load that CalculiX's RF does not contain. 3x3 Gauss is exact for the gravity and
    pressure integrands on straight-edged elements and converged for the centrifugal one."""
    m = model.mesh
    qm = to_s8r(m)
    root = np.abs(qm.xyz[:, 2] - m.stations[0]) < 1e-9
    elems = np.nonzero(root[qm.s8r].any(axis=1))[0]
    gp, gw = np.polynomial.legendre.leggauss(3)
    areal = model.properties.element_areal_mass
    hub = np.asarray(model.hub_center)
    pressure = np.zeros(m.n_elements)
    out = {k: np.zeros(3) for k in STATIC}
    for src in loads:
        if isinstance(src, PressureLoad):
            pressure[np.asarray(src.element_ids) - 1] = -np.asarray(src.gauge_pressure)
        elif isinstance(src, NodalForceLoad) and src.load_set == SID_TRACTION:
            # nodal forces on clamped nodes go straight into the support
            on = np.abs(m.xyz[np.asarray(src.nodes), 2] - m.stations[0]) < 1e-9
            out[src.label] += np.asarray(src.forces)[on].sum(0)
    srcs = {type(s).__name__: s for s in loads}
    cen, grav = srcs["CentrifugalLoad"], srcs["GravityLoad"]
    for e in elems:
        nodes = qm.s8r[e]
        x = qm.xyz[nodes]
        on_root = root[nodes]
        for xi, wx in zip(gp, gw, strict=True):
            for eta, wy in zip(gp, gw, strict=True):
                n = _s8r_shape(xi, eta)
                d = 1e-7
                dxi = (_s8r_shape(xi + d, eta) - _s8r_shape(xi - d, eta)) @ x / (2 * d)
                deta = (_s8r_shape(xi, eta + d) - _s8r_shape(xi, eta - d)) @ x / (2 * d)
                normal = np.cross(dxi, deta)
                da = np.linalg.norm(normal) * wx * wy
                w_root = float(n[on_root].sum())
                p = n @ x
                r = p - hub
                r[1] = 0.0
                out["CENTRIFUGAL"] += w_root * areal[e] * cen.omega**2 * r * da
                out["GRAVITY"] += (w_root * areal[e] * grav.g * np.asarray(grav.direction)
                                   * da)
                # shell P acts along the element normal, as PLOAD4
                out["HYDRODYNAMIC"] += w_root * pressure[e] * normal / np.linalg.norm(
                    normal) * da
    out["COMBINED"] = sum((out[k] for k in STATIC[:-1]), np.zeros(3))
    return out


# ----------------------------------------------------------------------------- runs
def tip_moments(model: BladeModel) -> list[NodalForceLoad]:
    """Pure tip moments M0 about x and y as nodal force couples on the tip nodes (no rigid
    fixture: CalculiX has no working one on shell nodes, see tidalshell.export.ccx)."""
    m = model.mesh
    tip = np.nonzero(np.isclose(m.xyz[:, 2], model.geometry.span))[0]
    return [NodalForceLoad(tip, NodalForceLoad.pure_moment(m.xyz, tip, M0, 0.0), 201, "MX", 6),
            NodalForceLoad(tip, NodalForceLoad.pure_moment(m.xyz, tip, 0.0, M0), 202, "MY", 7)]


def run_mystran(model: BladeModel, loads: list[Any], work: Path) -> dict[str, Any]:
    runner = MystranRunner()
    d = work / "mystran"
    create_exporter(MYSTRAN_DIALECT).export(model, d, loads)
    res: dict[str, Any] = {}
    for name, deck in (("static", "model_static.bdf"), ("modal", "model_modal.bdf")):
        t = time.perf_counter()
        res[name] = runner.run(d / deck).raise_on_failure()
        res[f"{name}_time_s"] = time.perf_counter() - t
    return res


def run_calculix(model: BladeModel, loads: list[Any], work: Path) -> dict[str, Any]:
    m = model.mesh
    near_tip = np.nonzero(np.abs(m.xyz[:, 2] - model.geometry.span) < 0.15)[0]
    deck = CcxExporter().export(model, work / "calculix", loads,
                                print_nodes=np.arange(m.n_nodes).tolist(),
                                modal_print_nodes=near_tip.tolist())
    t = time.perf_counter()
    res = CcxRunner(threads=os.cpu_count() or 4).run(deck).raise_on_failure()
    return {"result": res, "near_tip": near_tip, "time_s": time.perf_counter() - t}


def section_rotation(xyz: np.ndarray, u: np.ndarray, z: float) -> list[float]:
    """Rotations about global x and y of station z: least-squares plane of u_z."""
    sel = np.isclose(xyz[:, 2], z)
    a = np.column_stack([np.ones(sel.sum()), xyz[sel, 0], xyz[sel, 1]])
    coef, *_ = np.linalg.lstsq(a, u[sel, 2], rcond=None)
    return [float(coef[2]), float(-coef[1])]  # u_z = theta_x y - theta_y x


# ----------------------------------------------------------------------------- compare
def compare(model: BladeModel, loads: list[Any], my: dict[str, Any], cx: dict[str, Any]
            ) -> dict[str, Any]:
    m = model.mesh
    tip = np.nonzero(np.isclose(m.xyz[:, 2], model.geometry.span))[0]
    applied = applied_totals(model, loads)
    share = root_share(model, loads)
    ccx = cx["result"]
    out: dict[str, Any] = {"n_elements": m.n_elements, "n_nodes": m.n_nodes}

    out["mass"] = {"model": float(node_masses(m, model.properties).sum()),
                   "calculix": ccx.total_mass()}

    # static load cases
    op2 = my["static"].read_op2()
    rf = ccx.reaction_totals()
    blocks = ccx.displacements()
    statics = {}
    ccx_step = [c.name for c in ccx_load_cases(loads, model.hub_center)]
    subcase = {sc.label: sc.id for src in loads for sc in src.subcases()}
    for name in STATIC:
        k, sc = ccx_step.index(name), subcase[name]
        nid = op2.spc_forces[sc].node_gridtype[:, 0]
        r_my = op2.spc_forces[sc].data[0, :, :3].astype(np.float64)[nid <= m.n_nodes].sum(0)
        dnid = op2.displacements[sc].node_gridtype[:, 0]
        u_my = op2.displacements[sc].data[0][:, :3]
        row = {n: i for i, n in enumerate(dnid)}
        tip_my = np.mean([u_my[row[i + 1]] for i in tip], axis=0)
        tip_cx = np.mean([blocks[k][i + 1] for i in tip], axis=0)
        statics[name] = {
            "applied": applied[name].tolist(),
            "reaction_mystran": r_my.tolist(),
            "reaction_calculix": list(rf[k]),
            "root_share": share[name].tolist(),
            # residuals relative to the applied resultant
            "res_mystran": float(np.linalg.norm(r_my + applied[name])
                                 / np.linalg.norm(applied[name])),
            "res_calculix": float(np.linalg.norm(np.asarray(rf[k]) + applied[name]
                                                 - share[name])
                                  / np.linalg.norm(applied[name])),
            "res_calculix_raw": float(np.linalg.norm(np.asarray(rf[k]) + applied[name])
                                      / np.linalg.norm(applied[name])),
            "tip_mystran": tip_my.tolist(),
            "tip_calculix": tip_cx.tolist(),
            "tip_diff": float(np.linalg.norm(tip_cx - tip_my) / np.linalg.norm(tip_my)),
        }
    out["static"] = statics

    # tip moments: section rotation two stations below the loaded tip, span compliance
    disp = op2.displacements
    nid = disp[subcase["MX"]].node_gridtype[:, 0]
    valid = nid <= m.n_nodes
    xyz_my = m.xyz[nid[valid] - 1]
    u_my = {k: disp[subcase[k]].data[0][valid, :3] for k in ("MX", "MY")}
    ids = np.arange(m.n_nodes)
    u_cx = {k: np.array([blocks[ccx_step.index(k)][i + 1] for i in ids]) for k in ("MX", "MY")}
    z_rot = float(m.stations[-3])
    out["tip_rotation"] = {"z": z_rot,
                           "mystran": {k: section_rotation(xyz_my, u, z_rot)
                                       for k, u in u_my.items()},
                           "calculix": {k: section_rotation(m.xyz, u, z_rot)
                                        for k, u in u_cx.items()}}
    out["span_mystran"] = span_compliance_u(model, xyz_my, u_my["MX"], u_my["MY"])
    out["span_calculix"] = span_compliance_u(model, m.xyz, u_cx["MX"], u_cx["MY"])

    # modes
    f_my = my["modal"].eigenfrequencies()
    ev = my["modal"].read_op2().eigenvectors[1]
    enid = ev.node_gridtype[:, 0]
    keep = enid <= m.n_nodes
    shapes_my = [ev.data[k][keep, :3] for k in range(N_MODES)]
    modes_my = classify_shapes(model, m.xyz[enid[keep] - 1], shapes_my, f_my)
    f_cx = ccx.eigenfrequencies()
    near = cx["near_tip"]
    mode_blocks = blocks[len(ccx_step):]
    shapes_cx = [np.array([mb[i + 1] for i in near]) for mb in mode_blocks[:N_MODES]]
    modes_cx = classify_shapes(model, m.xyz[near], shapes_cx, f_cx)
    out["modes"] = [{"mode": k + 1, "mystran": modes_my[k], "calculix": modes_cx[k],
                     "diff": f_cx[k] / f_my[k] - 1} for k in range(N_MODES)]
    out["time_s"] = {"mystran": {k: v for k, v in my.items() if k.endswith("time_s")},
                     "calculix": cx["time_s"]}
    return out


# ----------------------------------------------------------------------------- figures
def fig_span(res: dict[str, Any], out: Path, tag: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for j, (solver, key) in enumerate((("MYSTRAN", "span_mystran"),
                                       ("CalculiX", "span_calculix"))):
        z = [r["z"] for r in res[key]]
        for kind, ls in (("flap", "-"), ("edge", "--")):
            ax.plot(z, [r[kind] for r in res[key]], color=SERIES[j], ls=ls, marker="o",
                    ms=2.5, label=f"{solver} {kind}wise")
    ax.axhline(1.0, color=INK2, lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("shell / beam compliance")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Bending compliance along the span: MYSTRAN (CQUAD4) vs CalculiX (S8R)")
    fig.tight_layout()
    return save(fig, out, f"crosscheck_span_{tag}")


def fig_modes(res: dict[str, Any], out: Path, tag: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    k = np.arange(1, N_MODES + 1)
    w = 0.38
    ax.bar(k - w / 2, [r["mystran"]["f"] for r in res["modes"]], w * 0.95, color=SERIES[0],
           label="MYSTRAN (CQUAD4)")
    ax.bar(k + w / 2, [r["calculix"]["f"] for r in res["modes"]], w * 0.95, color=SERIES[1],
           label="CalculiX (S8R)")
    for r in res["modes"]:
        top = max(r["mystran"]["f"], r["calculix"]["f"])
        ax.annotate(f"{r['diff'] * 100:+.1f}%\n{r['mystran']['kind']}", (r["mode"], top),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7,
                    color=INK2)
    ax.set_xticks(k)
    ax.set_xlabel("mode")
    ax.set_ylabel("frequency [Hz]")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Blade modes: two solvers (labels: CalculiX vs MYSTRAN, MYSTRAN mode type)")
    fig.tight_layout()
    return save(fig, out, f"crosscheck_modes_{tag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x1", help="mesh case, as in convergence.py")
    ap.add_argument("--out", default="runs/crosscheck")
    ap.add_argument("--xfoil", action="store_true", help="XFOIL loads (default: analytic)")
    ap.add_argument("--uniform", action="store_true",
                    help="one laminate thickness everywhere (diagnostic)")
    args = ap.parse_args()
    out = Path(args.out)
    tag = args.case + ("-uniform" if args.uniform else "")
    work = out / "work" / tag
    model = create_builder(workers=4).build(case_params(args.case))
    if args.uniform:
        model = uniform_laminate(model)
    loads = [*default_loads(model, hydro_load(model, args.xfoil)), *tip_moments(model)]
    my = run_mystran(model, loads, work)
    cx = run_calculix(model, loads, work)
    res = compare(model, loads, my, cx)
    res["case"] = tag
    (out / f"crosscheck_{tag}.json").write_text(json.dumps(res, indent=1))
    fig_span(res, out, tag)
    fig_modes(res, out, tag)
    brief = {k: v for k, v in res.items() if not k.startswith("span_")}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
