"""The wall laminate as ply footprints: thickness, ply drops, stacks and their stiffness.

A wall is a base laminate (the skin) plus partitions (the spar caps) that add their own
plies inside a footprint (``tidalshell.composite.laminate.WallLaminate``). Every ply has an
extent along the span (its ``PlyRun``: spanwise ply drops) and across the wall (a staggered
footprint: each own ply of a cap starts ``ramp_ratio x t_ply`` further in than the one
below it). The continuous thickness field places the wall reference surface; the discrete
stack at a point gives the element's properties, and classical lamination theory
(``tidalshell.composite.materials.CLT``) its ABD stiffness.

Everything here is evaluated on points of the outer mould line, unrolled to arc position
against span. No mesh is built.

Usage::

    python examples/laminate_plies.py [--z 4.0] [--out runs/examples/laminate_plies]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from visualize import INK, INK2, SEQUENTIAL, SERIES, save

from tidalshell.blade import BladeDagAssembler
from tidalshell.composite.materials import CLT, Ply
from tidalshell.factories import geometry_from_params, library_from_params
from tidalshell.params import ModelParams


def unrolled(dag: Any, zs: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """OML points at ``n`` equal arc steps per station (polygon order: upper trailing edge,
    leading edge, lower trailing edge) and each station's leading-edge arc fraction."""
    pts = np.empty((zs.size, n, 3))
    le = np.empty(zs.size)
    s = np.linspace(0.0, 1.0, n)
    for i, z in enumerate(zs):
        poly = dag.geometry.section_polygon(float(z))
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum()
        pts[i, :, 0] = np.interp(s, arc, poly[:, 0])
        pts[i, :, 1] = np.interp(s, arc, poly[:, 1])
        pts[i, :, 2] = z
        te = 0.5 * (poly[0] + poly[-1])
        le[i] = arc[int(np.argmax(np.linalg.norm(poly - te, axis=1)))]
    return pts, le


def fig_map(dag: Any, pts: np.ndarray, le: np.ndarray, picks: dict[str, tuple[int, int]],
            out: Path) -> tuple[str, dict[str, Any]]:
    zs, s = pts[:, 0, 2], np.linspace(0.0, 1.0, pts.shape[1])
    flat = pts.reshape(-1, 3)
    t = dag.laminate.thickness(flat).reshape(pts.shape[:2]) * 1e3
    count = np.array([len(st) for st in dag.laminate.stacks(flat)]).reshape(pts.shape[:2])
    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    im = ax.pcolormesh(zs, s, t.T, cmap=SEQUENTIAL, shading="nearest")
    ax.contour(zs, s, count.T, levels=np.arange(0.5, count.max() + 1.0), colors=INK,
               linewidths=0.25, alpha=0.6)
    ax.plot(zs, le, color=SERIES[1], lw=1.2, ls="--", label="leading edge")
    for j, (label, (i, k)) in enumerate(picks.items()):
        ax.plot(zs[i], s[k], "o", ms=7, mfc=SERIES[2 + j], mec=INK, label=label)
    ax.set_xlabel("z [m]")
    ax.set_ylabel("arc fraction (0: TE upper side, 1: TE lower side)")
    ax.grid(False)
    ax.legend(fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax, label="laminate thickness [mm]")
    ax.set_title("Wall laminate unrolled: thickness, with a line wherever the ply count "
                 "changes (spanwise ply drops and the caps' chordwise stagger)", fontsize=9)
    return save(fig, out, "laminate_plies_map"), {"max_thickness_mm": float(t.max()),
                                                   "max_plies": int(count.max())}


def fig_stacks(lib: Any, dag: Any, pts: np.ndarray, picks: dict[str, tuple[int, int]],
               out: Path) -> tuple[str, dict[str, Any]]:
    clt = CLT(lib)
    span = dag.geometry.span
    zz = np.linspace(0.0, span, 400)
    fig = plt.figure(figsize=(12, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, :2])
    for j, (name, layup) in enumerate(lib.layups.items()):
        ax.plot(zz, layup.thickness(zz) * 1e3, color=SERIES[j], label=name)
    ax.set_xlabel("z [m]")
    ax.set_ylabel("thickness [mm]")
    ax.legend(fontsize=8)
    ax.set_title("Each layup's thickness along the span (steps: ply drops)", fontsize=9)
    stacks: dict[str, tuple[Ply, ...]] = {
        label: dag.laminate.stack(pts[i, k]) for label, (i, k) in picks.items()}
    mats = sorted({q.material for st in stacks.values() for q in st})
    mcol = {m: SERIES[3 + i] for i, m in enumerate(mats)}
    ax = fig.add_subplot(gs[0, 2])
    info: dict[str, Any] = {}
    for j, (label, (i, k)) in enumerate(picks.items()):
        p, st = pts[i, k], stacks[label]
        top = 0.0
        for ply in st:
            ax.bar(j, -ply.thickness * 1e3, bottom=top, color=mcol[ply.material],
                   edgecolor="white", linewidth=0.3, width=0.6)
            top -= ply.thickness * 1e3
        ax.annotate(f"{len(st)} plies", (j, top), xytext=(0, -10), textcoords="offset points",
                    ha="center", fontsize=7, color=INK2)
        info[label] = {"z": float(p[2]), "plies": [[q.material, q.thickness, q.angle]
                                                   for q in st]}
    ax.set_xticks(range(len(picks)), list(picks), fontsize=7)
    ax.set_ylabel("depth from the OML [mm]")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in mcol.values()], list(mcol),
              fontsize=7, loc="lower right")
    ax.set_title("Ply stacks at the marked points (outer face at 0)", fontsize=9)
    for j, label in enumerate(picks):
        lam = clt.laminate(stacks[label])
        ax = fig.add_subplot(gs[1, j])
        abd = np.block([[lam.a, lam.b], [lam.b, lam.d]])
        shown = abd.copy()
        shown[:3, :3] /= 1e6
        shown[:3, 3:] /= 1e3
        shown[3:, :3] /= 1e3
        mag = np.log10(np.abs(abd) + 1e-30)
        ax.imshow(np.where(np.abs(abd) > 1e-9 * np.abs(abd).max(), mag, np.nan),
                  cmap=SEQUENTIAL)
        for (r, c), v in np.ndenumerate(shown):
            ax.text(c, r, f"{v:.3g}" if abs(abd[r, c]) > 1e-9 * np.abs(abd).max() else "0",
                    ha="center", va="center", fontsize=6.5, color=INK)
        ax.axhline(2.5, color=INK, lw=0.8)
        ax.axvline(2.5, color=INK, lw=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{label}: ABD (A MN/m, B kN, D N m)\nh {lam.thickness * 1e3:.1f} mm, "
                     f"E_x {lam.e_x / 1e9:.1f} GPa, G_xy {lam.g_xy / 1e9:.1f} GPa, "
                     f"{lam.areal_mass:.1f} kg/m²", fontsize=7.5)
        info[label].update({"thickness_mm": lam.thickness * 1e3, "e_x_gpa": lam.e_x / 1e9,
                            "g_xy_gpa": lam.g_xy / 1e9, "areal_mass": lam.areal_mass,
                            "abd": abd.tolist()})
    fig.suptitle("Layups, stacks and their classical-lamination stiffness", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold")
    return save(fig, out, "laminate_plies_stacks"), info


def pick_points(dag: Any, pts: np.ndarray, z: float) -> dict[str, tuple[int, int]]:
    """Three points at the station nearest ``z``: the thickest (cap centre), the cap edge
    (half-way up its stagger) and the bare skin aft."""
    i = int(np.argmin(np.abs(pts[:, 0, 2] - z)))
    t = dag.laminate.thickness(pts[i])
    k_cap = int(np.argmax(t))
    base = float(np.median(t))
    half = base + 0.5 * (t[k_cap] - base)
    k = k_cap
    while k > 0 and t[k] > half:
        k -= 1
    return {"cap centre": (i, k_cap), "cap edge": (i, k), "skin": (i, int(0.05 * t.size))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=4.0, help="station of the marked points [m]")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "examples" / "laminate_plies")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = ModelParams()
    lib = library_from_params(p)
    dag = BladeDagAssembler().assemble(geometry_from_params(p.blade), lib, p.structure)
    zs = np.linspace(0.0, dag.geometry.span, 241)[:-1]
    pts, le = unrolled(dag, zs, 600)
    picks = pick_points(dag, pts, args.z)
    f1, summary = fig_map(dag, pts, le, picks, args.out)
    f2, stacks = fig_stacks(lib, dag, pts, picks, args.out)
    info = {"map": summary, "points": stacks, "figures": [f1, f2]}
    (args.out / "laminate_plies.json").write_text(json.dumps(info, indent=1))
    print(f"max {summary['max_thickness_mm']:.1f} mm, {summary['max_plies']} plies; "
          + ", ".join(f"{k}: {len(v['plies'])} plies" for k, v in stacks.items())
          + f"; figures in {args.out}")


if __name__ == "__main__":
    main()
