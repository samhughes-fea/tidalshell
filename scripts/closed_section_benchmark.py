"""Closed-section shell cantilevers in MYSTRAN and CalculiX against beam theory.

Two isotropic sections, extruded along z and clamped at z = 0:

* ``tube`` — thin circular tube (smooth, no junctions);
* ``box``  — rectangular box with a central web (90 deg corners and T-junctions, like the
  blade's skin/web joints).

Cases: gravity along -y, pure tip moments about x and y (nodal force couples, no fixture;
rotation from the plane of u_z two stations below the tip), uniform pressure on the y > 0 half
(exactly known resultant) and the first modes. Theory: Timoshenko cantilever deflection,
M z / (E I) rotation, Euler-Bernoulli frequencies (slender sections, L / h > 30).

Usage::

    python scripts/closed_section_benchmark.py --out runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blade_cases import M0

from tidalshell.composite.materials import IsotropicMaterial, Ply
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.core.features import FeatureTable
from tidalshell.export.bdf import BdfDeck, ExportModel, node_masses
from tidalshell.export.ccx import CcxDeckWriter, ccx_load_cases
from tidalshell.loads.cards import GravityLoad, NodalForceLoad, PressureLoad
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.mesh.shell import ShellMesh
from tidalshell.solvers.runner import MYSTRAN_DIALECT, CcxRunner, MystranRunner

E, NU, RHO, T = 70e9, 0.3, 2700.0, 0.004
G = E / (2 * (1 + NU))
L = 10.0
NZ = 80
MAT = IsotropicMaterial("al", E, NU, RHO)
BETA = (1.8751040687, 4.6940911330)  # cantilever eigenvalues beta_n L


@dataclass(frozen=True)
class Section:
    name: str
    xy: np.ndarray  # (n, 2) section nodes
    edges: list[tuple[int, int]]  # wall segments (direction sets the element normal)
    ixx: float  # about x (bending in y)
    iyy: float  # about y (bending in x)
    area: float
    shear_area_y: float  # effective shear area for load along y


def tube(r: float = 0.15, n: int = 32) -> Section:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.column_stack([r * np.cos(th), r * np.sin(th)])
    edges = [(i, (i + 1) % n) for i in range(n)]  # CCW: normals outward
    i = np.pi * r**3 * T
    a = 2 * np.pi * r * T
    return Section("tube", xy, edges, i, i, a, a / 2)


def box(b: float = 0.30, h: float = 0.15, nb: int = 12, nh: int = 8) -> Section:
    """Midline rectangle b x h, CCW from (-b/2, -h/2), with a web at x = 0."""
    pts: list[tuple[float, float]] = []
    for s in np.linspace(0, 1, nb, endpoint=False):  # bottom, left -> right
        pts.append((-b / 2 + s * b, -h / 2))
    for s in np.linspace(0, 1, nh, endpoint=False):  # right, up
        pts.append((b / 2, -h / 2 + s * h))
    for s in np.linspace(0, 1, nb, endpoint=False):  # top, right -> left
        pts.append((b / 2 - s * b, h / 2))
    for s in np.linspace(0, 1, nh, endpoint=False):  # left, down
        pts.append((-b / 2, h / 2 - s * h))
    n = len(pts)
    edges = [(i, (i + 1) % n) for i in range(n)]
    bot, top = nb // 2, nb + nh + nb // 2  # web ends on the bottom and top walls at x = 0
    web = [bot]
    for s in np.linspace(0, 1, nh + 1)[1:-1]:
        pts.append((0.0, -h / 2 + s * h))
        web.append(len(pts) - 1)
    web.append(top)
    edges += list(pairwise(web))
    xy = np.asarray(pts)
    ixx = 2 * b * T * (h / 2) ** 2 + 3 * T * h**3 / 12
    iyy = 2 * T * b**3 / 12 + 2 * h * T * (b / 2) ** 2
    a = 2 * b * T + 3 * h * T
    return Section("box", xy, edges, ixx, iyy, a, 3 * h * T)  # vertical walls carry V_y


def extrude(sec: Section) -> ShellMesh:
    zs = np.linspace(0.0, L, NZ + 1)
    n = len(sec.xy)
    xyz = np.array([[x, y, z] for z in zs for x, y in sec.xy])
    quads = [[k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i]
             for k in range(NZ) for i, j in sec.edges]
    q = np.asarray(quads)
    ne = len(q)
    zeros = np.zeros(ne, np.int32)
    return ShellMesh(xyz, q, zeros, zeros, zeros, np.full(ne, -1, np.int8), zs,
                     np.arange(n, dtype=np.int32))


def properties(mesh: ShellMesh) -> tuple[ElementProperties, Any]:
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(mesh)  # type: ignore[arg-type]
    n = mesh.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T),
                              np.full(n, RHO * T),
                              (ShellProperty(1, "wall", (Ply("al", T, 0.0),), True),),
                              (MaterialCard(1, MAT),))
    return props, axes


def theory(sec: Section, z_rot: float) -> dict[str, Any]:
    w = RHO * sec.area * 9.81
    m = RHO * sec.area
    return {
        "gravity_tip_y": -(w * L**4 / (8 * E * sec.ixx) + w * L**2 / (2 * G * sec.shear_area_y)),
        "rot_mx": M0 * z_rot / (E * sec.ixx),
        "rot_my": M0 * z_rot / (E * sec.iyy),
        "f_bend_y": [b**2 / (2 * np.pi * L**2) * np.sqrt(E * sec.ixx / m) for b in BETA],
        "f_bend_x": [b**2 / (2 * np.pi * L**2) * np.sqrt(E * sec.iyy / m) for b in BETA],
        "mass": m * L,
    }


def tip_rotation(xyz: np.ndarray, u: np.ndarray, z: float) -> tuple[float, float]:
    """Section rotations (about x, about y) at station z: least-squares plane of u_z."""
    sel = np.isclose(xyz[:, 2], z)
    a = np.column_stack([np.ones(sel.sum()), xyz[sel, 0], xyz[sel, 1]])
    coef, *_ = np.linalg.lstsq(a, u[sel, 2], rcond=None)
    return float(coef[2]), float(-coef[1])  # u_z = theta_x y - theta_y x


def run(sec: Section, work: Path) -> dict[str, Any]:
    mesh = extrude(sec)
    props, axes = properties(mesh)
    tip = np.nonzero(np.isclose(mesh.xyz[:, 2], L))[0]
    half = np.nonzero(mesh.centroids()[:, 1] > 0)[0]
    p = 1000.0
    loads = [GravityLoad(9.81, (0.0, -1.0, 0.0)),
             PressureLoad(half + 1, np.full(half.size, p)),
             NodalForceLoad(tip, NodalForceLoad.pure_moment(mesh.xyz, tip, M0, 0.0), 201, "MX",
                            5),
             NodalForceLoad(tip, NodalForceLoad.pure_moment(mesh.xyz, tip, 0.0, M0), 202, "MY",
                            6)]
    z_rot = float(mesh.stations[-3])  # two stations below the loaded tip
    out: dict[str, Any] = {"n_elements": mesh.n_elements, "theory": theory(sec, z_rot)}
    applied_p = (-p * mesh.normals()[half] * mesh.areas()[half][:, None]).sum(0)
    out["pressure_resultant"] = applied_p.tolist()

    # MYSTRAN
    my = MystranRunner()
    deck = BdfDeck(extra_params=MYSTRAN_DIALECT.extra_params)
    d = work / sec.name / "mystran"
    deck.write(ExportModel(mesh, props), d, loads)
    st = my.run(d / "model_static.bdf").raise_on_failure().read_op2()
    modal = my.run(d / "model_modal.bdf").raise_on_failure()
    disp = st.displacements
    nid = disp[3].node_gridtype[:, 0]
    keep = nid <= mesh.n_nodes
    xyz = mesh.xyz[nid[keep] - 1]
    rows = np.searchsorted(nid, tip + 1)
    rf = st.spc_forces[2].data[0, :, :3].astype(np.float64)
    rnid = st.spc_forces[2].node_gridtype[:, 0]
    out["mystran"] = {
        "gravity_tip_y": float(disp[3].data[0][rows, 1].mean()),
        "pressure_reaction": rf[rnid <= mesh.n_nodes].sum(0).tolist(),
        "rot_mx": tip_rotation(xyz, disp[5].data[0][keep, :3], z_rot)[0],
        "rot_my": tip_rotation(xyz, disp[6].data[0][keep, :3], z_rot)[1],
        "freqs": modal.eigenfrequencies()[:6],
        "mass": float(node_masses(mesh, props).sum()),
    }

    # CalculiX
    cdir = work / sec.name / "calculix"
    cdir.mkdir(parents=True, exist_ok=True)
    inp = CcxDeckWriter(n_modes=6).write(cdir / "model.inp", mesh, props, axes,
                                         ccx_load_cases(loads, (0.0, 0.0, 0.0)),
                                         print_nodes=np.arange(mesh.n_nodes).tolist())
    res = CcxRunner().run(inp).raise_on_failure()
    blocks = res.displacements()
    rf_c = res.reaction_totals()
    u = [np.array([b[i + 1] for i in range(mesh.n_nodes)]) for b in blocks[:4]]
    out["calculix"] = {
        "gravity_tip_y": float(u[0][tip, 1].mean()),
        "pressure_reaction": list(rf_c[1]),
        "rot_mx": tip_rotation(mesh.xyz, u[2], z_rot)[0],
        "rot_my": tip_rotation(mesh.xyz, u[3], z_rot)[1],
        "freqs": res.eigenfrequencies()[:6],
        "mass": res.total_mass(),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/benchmark")
    ap.add_argument("--sections", nargs="+", default=["tube", "box"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    makers = {"tube": tube, "box": box}
    res = {name: run(makers[name](), out / "work") for name in args.sections}
    (out / "benchmark.json").write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        th = r["theory"]
        print(f"== {name} ({r['n_elements']} elements)")
        for s in ("mystran", "calculix"):
            v = r[s]
            print(f"  {s:9s} gravity tip / theory {v['gravity_tip_y'] / th['gravity_tip_y']:.4f}"
                  f"  rot_mx / theory {v['rot_mx'] / th['rot_mx']:.4f}"
                  f"  rot_my / theory {v['rot_my'] / th['rot_my']:.4f}"
                  f"  mass / theory {v['mass'] / th['mass']:.4f}")
            print(f"            pressure reaction {np.round(v['pressure_reaction'], 2)} vs "
                  f"-applied {np.round(-np.asarray(r['pressure_resultant']), 2)}")
            print(f"            freqs {np.round(v['freqs'], 3)}")
        print(f"  theory freqs y {np.round(th['f_bend_y'], 3)}  x {np.round(th['f_bend_x'], 3)}")


if __name__ == "__main__":
    main()
