"""Solver validation figures: strips vs theory (MYSTRAN, CalculiX), blade stiffness along the
span (pure tip moments), tip rotations and modes vs the section-property beam.

Usage::

    python scripts/solver_report.py --out runs/solver_report

Everything is computed from one in-process build so node numbering always matches.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from visualize import CRITICAL, INK2, SERIES, WARNING, save

from tidalshell.app import BladeModel, create_builder, create_exporter, default_loads
from tidalshell.core.interfaces import LoadCaseSource, Subcase
from tidalshell.export.fields import small_card
from tidalshell.section.beam import cantilever_frequencies
from tidalshell.solvers.runner import MYSTRAN_DIALECT, CcxRunner, MystranRunner

M0 = 1.0e4


@dataclass(frozen=True)
class TipMoments(LoadCaseSource):
    centre: int
    centre_xyz: tuple[float, float, float]
    tip_ids: tuple[int, ...]
    rbe_eid: int

    def subcases(self):  # type: ignore[no-untyped-def]
        return [Subcase(1, "MX", 201), Subcase(2, "MY", 202)]

    def bulk_lines(self):  # type: ignore[no-untyped-def]
        out = small_card(["GRID", self.centre, None, *self.centre_xyz])
        out += small_card(["RBE2", self.rbe_eid, self.centre, 123456, *self.tip_ids])
        out += small_card(["MOMENT", 201, self.centre, 0, M0, 1.0, 0.0, 0.0])
        out += small_card(["MOMENT", 202, self.centre, 0, M0, 0.0, 1.0, 0.0])
        return out


# ----------------------------------------------------------------------------- strips
def strip_cases(tmp: Path) -> dict[str, dict[str, float]]:
    import test_ccx as tc
    import test_solver as ts

    from tidalshell.composite.materials import IsotropicMaterial

    out: dict[str, dict[str, float]] = {}
    iso = IsotropicMaterial("m", 70e9, 0.0, 2700.0)
    # MYSTRAN: tip load (CQUAD4)
    d = ts.run_strip(tmp / "m_iso", ts.strip_mesh(), iso, 0.0, MYSTRAN_DIALECT)
    out["isotropic"] = {"MYSTRAN": d / (ts.P * ts.L**3 / (3 * 70e9 * ts.B * ts.T**3 / 12))}
    for ang in (0.0, 90.0):
        d = ts.run_strip(tmp / f"m_ud{int(ang)}", ts.strip_mesh(across=True), ts.UD, ang,
                         MYSTRAN_DIALECT)
        out[f"UD {int(ang)} deg"] = {"MYSTRAN": d / ts._strip_flexibility(ang)}
    # CalculiX: uniform pressure (S8R)
    q = 100.0
    if CcxRunner().available:
        (tmp / "c").mkdir(parents=True, exist_ok=True)
        d = tc.run_udl(tmp / "c", tc.strip(), iso, 0.0, q)
        exp = q * tc.B * tc.L**4 / (8 * 70e9 * tc.B * tc.T**3 / 12)
        out["isotropic"]["CalculiX"] = abs(d) / exp
        for ang in (0.0, 90.0):
            d = tc.run_udl(tmp / "c", tc.strip(across=True), tc.UD, ang, q)
            from tidalshell.composite.materials import CLT, LayupLibrary, Ply

            lam = CLT(LayupLibrary({"m": tc.UD}, {})).laminate([Ply("m", tc.T, ang)])
            exp = q * tc.B * tc.L**4 / (8 * tc.B / np.linalg.inv(lam.d)[0, 0])
            out[f"UD {int(ang)} deg"]["CalculiX"] = abs(d) / exp
    return out


def fig_strips(res: dict[str, dict[str, float]], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cases = list(res)
    solvers = ["MYSTRAN", "CalculiX"]
    width = 0.36
    for j, sol in enumerate(solvers):
        vals = [res[c].get(sol, np.nan) for c in cases]
        xs = np.arange(len(cases)) + (j - 0.5) * width
        ax.bar(xs, [v - 1.0 for v in vals], width * 0.9, color=SERIES[j], label=sol)
        for x, v in zip(xs, vals, strict=True):
            if np.isfinite(v):
                ax.annotate(f"{(v - 1) * 100:+.2f}%", (x, v - 1), xytext=(0, 3 if v >= 1 else -10),
                            textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(np.arange(len(cases)), cases)
    ax.set_ylabel("deflection error vs theory")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(fontsize=8)
    ax.set_title("Cantilever strips: two independent solvers against beam theory / CLT")
    fig.tight_layout()
    return save(fig, out, "solver_strips")


# ----------------------------------------------------------------------------- blade
def blade_runs(model: BladeModel, tmp: Path) -> dict[str, Any]:
    m, g = model.mesh, model.geometry
    tip = np.nonzero(np.isclose(m.xyz[:, 2], g.span))[0]
    centre = m.n_nodes + 2
    c = m.xyz[tip].mean(0)
    loads = [TipMoments(centre, (float(c[0]), float(c[1]), float(c[2])),
                        tuple(int(i) + 1 for i in tip), m.n_elements + 10_000)]
    runner = MystranRunner()
    create_exporter(MYSTRAN_DIALECT).export(model, tmp / "moments", loads, only=None)
    st = runner.run(tmp / "moments" / "model_static.bdf").raise_on_failure().read_op2()
    create_exporter(MYSTRAN_DIALECT).export(model, tmp / "modal", default_loads(model))
    modal = runner.run(tmp / "modal" / "model_modal.bdf").raise_on_failure()
    return {"moments": st, "modal": modal, "centre": centre}


def span_compliance(model: BladeModel, op2: Any) -> list[dict[str, float]]:
    """Shell / beam bending compliance along the span from the MYSTRAN tip-moment OP2."""
    disp = op2.displacements
    nid = disp[1].node_gridtype[:, 0]
    valid = nid <= model.mesh.n_nodes
    return span_compliance_u(model, model.mesh.xyz[nid[valid] - 1],
                             disp[1].data[0][valid, :3], disp[2].data[0][valid, :3])


def span_compliance_u(model: BladeModel, xyz: np.ndarray, u_mx: np.ndarray,
                      u_my: np.ndarray) -> list[dict[str, float]]:
    """Shell / beam compliance ratio per station from nodal translations under the tip
    moments M0 about x (``u_mx``) and y (``u_my``); ``xyz`` are those nodes' positions.

    The section rotation at a station is the least-squares plane of the spanwise
    displacement over the station's nodes; the curvature is its central difference."""
    m, g = model.mesh, model.geometry
    path = g.path()
    sp = {round(s.z, 6): s for s in model.section_properties()}
    ribs = [r.z for r in model.dag.ribs]
    st = m.stations
    rows = []

    def slopes(u: np.ndarray, z: float) -> np.ndarray:
        sel = np.isclose(xyz[:, 2], z)
        loc = path.to_local(xyz[sel])
        a = np.column_stack([np.ones(sel.sum()), loc[:, 0], loc[:, 1]])
        coef, *_ = np.linalg.lstsq(a, u[sel, 2], rcond=None)
        return coef[1:]

    for k in range(2, len(st) - 2):
        if any(abs(st[j] - r) < 1e-6 for j in (k - 1, k, k + 1) for r in ribs):
            continue
        s = sp.get(round(float(st[k]), 6))
        if s is None:
            continue
        ang = g.twist_rad().scalar(float(st[k]))
        cs, sn = np.cos(ang), np.sin(ang)
        rad = 0.5 * (s.ei_1 - s.ei_2)
        ixy = -rad * np.sin(2 * np.radians(s.principal_angle_deg))
        kmat = np.array([[s.ei_edge, ixy], [ixy, s.ei_flap]])
        cm, cg = [], []
        for u, mg in ((u_mx, (M0, 0.0)), (u_my, (0.0, M0))):
            mloc = np.array([cs * mg[0] + sn * mg[1], -sn * mg[0] + cs * mg[1]])
            cm.append(np.array([-mloc[1], mloc[0]]))
            cg.append((slopes(u, st[k + 1]) - slopes(u, st[k - 1])) / (st[k + 1] - st[k - 1]))
        c_shell = np.column_stack(cg) @ np.linalg.inv(np.column_stack(cm))
        w, v = np.linalg.eigh(np.linalg.inv(kmat))
        rows.append({"z": float(st[k]),
                     "flap": float(v[:, 1] @ c_shell @ v[:, 1] / w[1]),
                     "edge": float(v[:, 0] @ c_shell @ v[:, 0] / w[0])})
    return rows


def fig_span(rows: list[dict[str, float]], model: BladeModel, out: Path) -> str:
    z = np.array([r["z"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    topo, st = model.topology, model.mesh.stations
    for zn in topo.zones[1:]:
        ax.axvspan(st[zn.first - 1], st[zn.first], color=WARNING, alpha=0.22, lw=0)
    ax.axvspan(model.geometry.root_cylinder_end, model.geometry.transition_end, color=INK2,
               alpha=0.07, lw=0)
    ax.plot(z, [r["flap"] for r in rows], color=SERIES[0], label="flapwise", marker="o", ms=3)
    ax.plot(z, [r["edge"] for r in rows], color=SERIES[1], label="edgewise", marker="o", ms=3)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("shell / beam compliance")
    ax.legend(fontsize=8)
    ax.set_title("Bending compliance of the shell (MYSTRAN, pure tip moments) relative to the "
                 "section integrator; grey = root transition, amber = zone transitions")
    fig.tight_layout()
    return save(fig, out, "solver_span_compliance")


def classify_modes(model: BladeModel, modal: Any, n: int = 6) -> list[dict[str, Any]]:
    """Mode types of the MYSTRAN modal run (see :func:`classify_shapes`)."""
    op2 = modal.read_op2()
    ev = op2.eigenvectors[1]
    nid = ev.node_gridtype[:, 0]
    keep = nid <= model.mesh.n_nodes
    shapes = [ev.data[k][keep, :3] for k in range(min(n, ev.data.shape[0]))]
    return classify_shapes(model, model.mesh.xyz[nid[keep] - 1], shapes,
                           modal.eigenfrequencies())


def classify_shapes(model: BladeModel, xyz: np.ndarray, shapes: list[np.ndarray],
                    freqs: list[float]) -> list[dict[str, Any]]:
    """Flap / edge / torsion type of each mode from the mean tip motion (nodes within
    0.15 m of the tip, at positions ``xyz``) in the tip chord frame."""
    g = model.geometry
    sel = np.abs(xyz[:, 2] - g.span) < 0.15
    ang = g.twist_rad().scalar(g.span)
    c, s = np.cos(ang), np.sin(ang)
    p = xyz[sel, :2] - xyz[sel, :2].mean(0)
    out = []
    for k, u in enumerate(shapes):
        edge = float(np.mean(c * u[sel, 0] + s * u[sel, 1]))
        flap = float(np.mean(-s * u[sel, 0] + c * u[sel, 1]))
        twist = float(np.sum(p[:, 0] * u[sel, 1] - p[:, 1] * u[sel, 0])
                      / np.sum(p[:, 0] ** 2 + p[:, 1] ** 2)) * g.chord.scalar(g.span) / 2
        kind = max((("flap", abs(flap)), ("edge", abs(edge)), ("torsion", abs(twist))),
                   key=lambda t: t[1])[0]
        out.append({"mode": k + 1, "f": freqs[k], "kind": kind})
    return out


def fig_modes(modes: list[dict[str, Any]], beam: dict[str, list[float]], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    color = {"flap": SERIES[0], "edge": SERIES[1], "torsion": SERIES[2]}
    for md in modes:
        ax.bar(md["mode"], md["f"], 0.6, color=color[md["kind"]])
        ax.annotate(f"{md['f']:.2f} Hz\n{md['kind']}", (md["mode"], md["f"]), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7, color=INK2)
    flaps = [md for md in modes if md["kind"] == "flap"]
    edges = [md for md in modes if md["kind"] == "edge"]
    for lst, b in ((flaps, beam["flap"]), (edges, beam["edge"])):
        for md, fb in zip(lst, b, strict=False):
            ax.plot([md["mode"] - 0.35, md["mode"] + 0.35], [fb, fb], color=CRITICAL, lw=2)
    ax.plot([], [], color=CRITICAL, lw=2, label="Euler-Bernoulli beam (section properties)")
    ax.set_xlabel("MYSTRAN mode")
    ax.set_ylabel("frequency [Hz]")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Blade modes: shell (bars, coloured by mode type) vs beam estimates (red)")
    fig.tight_layout()
    return save(fig, out, "solver_modes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/solver_report")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "solver_work"
    work.mkdir(parents=True, exist_ok=True)
    from conftest import small_params

    info: dict[str, Any] = {}
    strips = strip_cases(work / "strips")
    info["strips"] = strips
    fig_strips(strips, out)
    model = create_builder(workers=1).build(small_params())
    runs = blade_runs(model, work / "blade")
    rows = span_compliance(model, runs["moments"])
    info["span"] = rows
    fig_span(rows, model, out)
    cr = runs["moments"].displacements
    nid = cr[1].node_gridtype[:, 0]
    row = int(np.nonzero(nid == runs["centre"])[0][0])
    info["tip_rotation_shell"] = {"Mx": cr[1].data[0][row, 3:5].tolist(),
                                  "My": cr[2].data[0][row, 3:5].tolist()}
    sp = model.section_properties()
    zs, mass = [s.z for s in sp], [s.mass_per_length for s in sp]
    beam = {"flap": cantilever_frequencies(zs, [s.ei_2 for s in sp], mass, 3).tolist(),
            "edge": cantilever_frequencies(zs, [s.ei_1 for s in sp], mass, 3).tolist()}
    modes = classify_modes(model, runs["modal"])
    info["modes"], info["beam"] = modes, beam
    fig_modes(modes, beam, out)
    (out / "solver_report.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1)[:3000])


if __name__ == "__main__":
    main()
