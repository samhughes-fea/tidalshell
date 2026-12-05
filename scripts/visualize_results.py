"""Root-region geometry and solver results drawn on the model.

* ``station_strip``  — the implicit section (DAG regions and mesh nodes) at
  stations from the root cylinder through the transition, all at one scale;
* ``plane_sections`` — the spanwise displacement of every station under the pure tip moments
  minus its best-fit plane: the warping that Euler-Bernoulli beam theory leaves out;
* ``strain_root``    — spanwise membrane strain on the shell mesh under both moments;
* ``modes``          — the first mode shapes on the mesh.

Results come from the MYSTRAN runs of ``scripts/convergence.py`` (the mesh is rebuilt
bit-identically, so node numbers match)::

    python scripts/visualize_results.py --case x1 --out runs/viz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from convergence import case_params
from solver_report import M0
from visualize import (
    DIVERGING,
    INK,
    INK2,
    SEQUENTIAL,
    SERIES,
    feature_colors,
    save,
)

from tidalshell.app import BladeModel, create_builder

STRIP_Z = (0.5, 1.0, 1.25, 1.5, 1.75, 2.25, 3.0, 4.0)


# ----------------------------------------------------------------------------- inputs
def load_results(out_conv: Path, case: str) -> tuple[Any, Any]:
    from pyNastran.op2.op2 import read_op2

    work = out_conv / "work" / case
    st = read_op2(str(work / "moments" / "model_static.OP2"), debug=None, mode="nx")
    md = read_op2(str(work / "modal" / "model_modal.OP2"), debug=None, mode="nx")
    return st, md


def node_field(model: BladeModel, table: Any, k: int = 0) -> np.ndarray:
    """(n_nodes, 3) translations of table entry k, in mesh node order."""
    nid = table.node_gridtype[:, 0]
    keep = nid <= model.mesh.n_nodes
    u = np.zeros((model.mesh.n_nodes, 3))
    u[nid[keep] - 1] = table.data[k][keep, :3]
    return u


def nearest_station(model: BladeModel, z: float) -> int:
    ribs = [r.z for r in model.dag.ribs]
    st = model.mesh.stations
    ok = [i for i, s in enumerate(st) if all(abs(s - r) > 1e-6 for r in ribs)]
    return min(ok, key=lambda i: abs(st[i] - z))


# ----------------------------------------------------------------------------- strip
def fig_station_strip(model: BladeModel, conv: dict[str, Any] | None, out: Path) -> str:
    dag, g = model.dag, model.geometry
    colors = feature_colors(model)
    names = {sp.id: sp.name for sp in dag.table}
    ks = [nearest_station(model, z) for z in STRIP_Z]
    polys = [dag.geometry.section_polygon(float(model.mesh.stations[k])) for k in ks]
    half_w = max(np.ptp(p[:, 0]) for p in polys) / 2 + 0.05
    half_h = max(np.ptp(p[:, 1]) for p in polys) / 2 + 0.05
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.2))
    present: set[int] = set()
    for ax, k, poly in zip(axes.ravel(), ks, polys, strict=True):
        z = float(model.mesh.stations[k])
        c = 0.5 * (poly.min(0) + poly.max(0))
        half = np.array([half_w, half_h])
        lo, hi = c - half, c + half
        nx = 420
        ny = int(nx * half_h / half_w)
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
        s = dag.structure.evaluate(np.column_stack([gx.ravel(), gy.ravel(),
                                                    np.full(gx.size, z)]))
        meta = np.where(s.phi < 0, s.meta, -1).reshape(gx.shape)
        rgb = np.ones((*meta.shape, 3)) * np.array([0.99, 0.99, 0.985])
        for f in np.unique(meta):
            if f >= 0:
                rgb[meta == f] = matplotlib.colors.to_rgb(colors.get(int(f), "#c3c2b7"))
                present.add(int(f))
        ax.imshow(rgb, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), alpha=0.4,
                  interpolation="nearest")
        ax.plot(*np.vstack([poly, poly[:1]]).T, color=INK2, lw=0.8)
        xy = model.mesh.xyz[np.abs(model.mesh.xyz[:, 2] - z) < 1e-9]
        ax.plot(xy[:, 0], xy[:, 1], ".", ms=1.6, color=INK2)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        tc = g.thickness_ratio.scalar(z) if hasattr(g.thickness_ratio, "scalar") else np.nan
        label = (f"z = {z:.2f} m   chord {g.chord.scalar(z):.2f} m   t/c {tc:.2f}   "
                 f"twist {np.degrees(g.twist_rad().scalar(z)):.1f}°")
        line2 = "shell/beam compliance: no converged station nearby"
        if conv is not None:
            zz = np.array([r["z"] for r in conv["span"]])
            j = int(np.argmin(np.abs(zz - z)))
            if abs(zz[j] - z) < 0.06:
                r = conv["span"][j]
                # next to a transition band the central difference spans the unstructured
                # band: the compliance there is not a converged quantity
                ends = {round(v, 3) for zone in conv["zones"] for v in zone} - {0.0, g.span}
                near_band = any(abs(zz[j] - e) < 1e-3 for e in ends)
                line2 = (f"shell/beam compliance  flap {r['flap']:.2f}×  edge {r['edge']:.2f}×"
                         + ("  [zone end]" if near_band else ""))
        ax.set_title(f"{label}\n{line2}", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f], alpha=0.5) for f in sorted(present)]
    fig.legend(handles, [names[f] for f in sorted(present)], loc="lower center",
               ncol=len(handles), fontsize=8, title="material region (implicit DAG)",
               title_fontsize=8)
    side = 2 * half_w
    fig.suptitle(f"Root cylinder to airfoil: implicit sections at one scale (each panel "
                 f"{side:.2f} m wide), mid-surface network in black, mesh nodes grey; "
                 f"[zone end] = compliance not converged there",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=3.0)
    return save(fig, out, "station_strip")


# ----------------------------------------------------------------------------- warping
def plane_residual(xyz: np.ndarray, uz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.column_stack([np.ones(len(xyz)), xyz[:, 0], xyz[:, 1]])
    coef, *_ = np.linalg.lstsq(a, uz, rcond=None)
    plane = a @ coef
    return uz - plane, plane - coef[0]


def fig_plane_sections(model: BladeModel, st: Any, out: Path) -> tuple[str, dict[str, Any]]:
    m = model.mesh
    u = {"Mx": node_field(model, st.displacements[1]), "My": node_field(model, st.displacements[2])}
    ribs = [r.z for r in model.dag.ribs]
    zs = [float(z) for z in m.stations if 0 < z < 6.0 and all(abs(z - r) > 1e-6 for r in ribs)]
    ratio: dict[str, list[float]] = {k: [] for k in u}
    for z in zs:
        sel = np.abs(m.xyz[:, 2] - z) < 1e-9
        for key, uu in u.items():
            res, lin = plane_residual(m.xyz[sel], uu[sel, 2])
            ratio[key].append(float(np.sqrt(np.mean(res**2)) / np.sqrt(np.mean(lin**2))))
    show = [1.0, 1.5, 3.0, 5.0]
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1])
    ax0 = fig.add_subplot(gs[0, :])
    for j, key in enumerate(u):
        ax0.plot(zs, ratio[key], color=SERIES[j], marker="o", ms=2.5,
                 label=f"tip moment {key}")
    g = model.geometry
    ax0.axvspan(g.root_cylinder_end, g.transition_end, color=INK2, alpha=0.07, lw=0)
    for z in show:
        ax0.axvline(z, color=INK2, lw=0.6, ls=":")
    ax0.set_yscale("log")
    ax0.set_xlabel("z [m]")
    ax0.set_ylabel("RMS warping / RMS plane part")
    ax0.set_title("Departure from plane sections under pure tip moments (MYSTRAN): the "
                  "spanwise displacement minus its best-fit plane, per station "
                  "(grey = root transition)")
    ax0.legend(fontsize=8)
    for row, key in enumerate(u):
        for col, z in enumerate(show):
            k = nearest_station(model, z)
            zk = float(m.stations[k])
            sel = np.abs(m.xyz[:, 2] - zk) < 1e-9
            res, lin = plane_residual(m.xyz[sel], u[key][sel, 2])
            scale = np.abs(lin).max()
            ax = fig.add_subplot(gs[row + 1, col])
            lim = max(np.abs(res).max() / scale, 1e-3)
            sc = ax.scatter(m.xyz[sel, 0], m.xyz[sel, 1], c=res / scale, s=6, cmap=DIVERGING,
                            norm=TwoSlopeNorm(0.0, -lim, lim))
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{key}, z = {zk:.2f} m", fontsize=8)
            cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
            cb.ax.tick_params(labelsize=6)
            if col == 3:
                cb.set_label("warping / max plane", fontsize=7)
    fig.tight_layout()
    stats = {key: {f"{z:.2f}": r for z, r in zip(zs, ratio[key], strict=True)} for key in u}
    return save(fig, out, "plane_sections"), stats


# ----------------------------------------------------------------------------- strain
def spanwise_strain(model: BladeModel, u: np.ndarray) -> np.ndarray:
    """Membrane strain along the in-plane projection of the span axis, per element (centroid,
    least-squares gradient of the projected displacement over the element's corners)."""
    m = model.mesh
    c = m.corners()
    nrm = m.normals()
    ez = np.array([0.0, 0.0, 1.0])
    s = ez - (nrm @ ez)[:, None] * nrm
    s /= np.maximum(np.linalg.norm(s, axis=1), 1e-12)[:, None]
    t = np.cross(nrm, s)
    q = np.where(m.quads < 0, m.quads[:, 2:3], m.quads)
    us = np.einsum("ekj,ej->ek", u[q], s)  # displacement along s at the corners
    rel = c - c.mean(1, keepdims=True)
    a = np.stack([np.einsum("ekj,ej->ek", rel, s), np.einsum("ekj,ej->ek", rel, t)], axis=-1)
    ata = np.einsum("eki,ekj->eij", a, a)
    atb = np.einsum("eki,ek->ei", a, us)
    sol = np.linalg.solve(ata + 1e-18 * np.eye(2), atb[..., None])[..., 0]
    return sol[:, 0]


def _mesh_ax(fig: Any, pos: Any, model: BladeModel, sel: np.ndarray, values: np.ndarray,
             cmap: Any, norm: Any, title: str, disp: np.ndarray | None = None,
             zlim: tuple[float, float] | None = None, zoom: float = 2.4) -> Any:
    m = model.mesh
    ax = fig.add_subplot(*pos, projection="3d")
    xyz = m.xyz if disp is None else m.xyz + disp
    q = np.where(m.quads < 0, m.quads[:, 2:3], m.quads)
    verts = xyz[q[sel]][:, :, [2, 0, 1]]
    pc = Poly3DCollection(verts, facecolors=cmap(norm(values[sel])), edgecolors="none")
    ax.add_collection3d(pc)
    box = xyz[np.unique(q[sel])]
    z0, z1 = zlim if zlim else (box[:, 2].min(), box[:, 2].max())
    ax.set_xlim(z0, z1)
    ax.set_ylim(box[:, 0].min(), box[:, 0].max())
    ax.set_zlim(box[:, 1].min(), box[:, 1].max())
    ax.set_box_aspect((z1 - z0, np.ptp(box[:, 0]), np.ptp(box[:, 1])), zoom=zoom)
    ax.view_init(elev=24, azim=-68)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=9)
    return ax


def fig_strain(model: BladeModel, st: Any, out: Path) -> str:
    m = model.mesh
    skin = model.dag.table.by_name("skin").id
    cap_ss = model.dag.table.by_name("cap_ss").id
    cen = m.centroids()[:, 2]
    fig = plt.figure(figsize=(14, 8.2))
    for row, (sc, key) in enumerate(((1, "Mx"), (2, "My"))):
        eps = spanwise_strain(model, node_field(model, st.displacements[sc]))
        sel_all = (cen <= 5.0) & (m.branch >= 0)
        lim = np.percentile(np.abs(eps[sel_all]), 99)
        norm = TwoSlopeNorm(0.0, -lim, lim)
        outer = sel_all
        inner = sel_all & ~(((m.feature == skin) | (m.feature == cap_ss)) & (m.upper == 1))
        _mesh_ax(fig, (2, 2, 2 * row + 1), model, outer, eps, DIVERGING, norm,
                 f"{key} = {M0:.0e} N·m: spanwise strain, outside (0-5 m)")
        _mesh_ax(fig, (2, 2, 2 * row + 2), model, inner, eps, DIVERGING, norm,
                 f"{key}: suction skin and cap removed (webs, pressure side inside)")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
        cax = fig.add_axes((0.95, 0.56 - 0.48 * row, 0.012, 0.3))
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"ε_span [-] ({key})")
    fig.suptitle("Spanwise membrane strain under pure tip moments (MYSTRAN): beam theory "
                 "would make it linear across each section", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    fig.subplots_adjust(left=0.0, right=0.93, top=0.93, bottom=0.0, wspace=0.0, hspace=0.05)
    return save(fig, out, "strain_root")


def fig_modes(model: BladeModel, md: Any, out: Path, n: int = 4) -> str:
    m = model.mesh
    ev = md.eigenvectors[1]
    # eigenvalues are omega^2 (pyNastran's mode_cycles holds omega here, not Hz)
    freqs = np.sqrt(np.abs(np.asarray(ev.eigns, dtype=float))) / (2 * np.pi)
    fig = plt.figure(figsize=(14, 7.6))
    sel = m.branch >= 0  # shells of the outer surface and webs; ribs hidden
    for k in range(n):
        u = node_field(model, ev, k)
        mag = np.linalg.norm(u, axis=1)
        scale = 0.12 * model.geometry.span / mag.max()
        q = np.where(m.quads < 0, m.quads[:, 2:3], m.quads)
        emag = mag[q].mean(1) / mag.max()
        _mesh_ax(fig, (2, 2, k + 1), model, sel, emag, SEQUENTIAL, Normalize(0, 1),
                 f"mode {k + 1}: {float(freqs[k]):.2f} Hz", disp=scale * u,
                 zlim=(0.0, model.geometry.span))
    sm = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=SEQUENTIAL)
    fig.colorbar(sm, cax=fig.add_axes((0.95, 0.3, 0.012, 0.4)), label="|u| / max |u|")
    fig.suptitle("First mode shapes (MYSTRAN, deformation exaggerated to 12 % of the span); "
                 "mode 4 is a suction-skin panel mode at z = 4.1 m (tip moves 19 % of its "
                 "peak)", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    fig.subplots_adjust(left=0.0, right=0.92, top=0.93, bottom=0.0, wspace=0.0, hspace=0.05)
    return save(fig, out, "modes")


# ----------------------------------------------------------------------------- laminate
def drop_edges(model: BladeModel, sel: np.ndarray) -> tuple[np.ndarray, int]:
    """Edges between two selected elements of different laminate thickness (ply drops), as
    (n, 2) node pairs, and the number of nodes on any thickness change in the whole mesh
    (where CalculiX's shell expansion forms a knot)."""
    m = model.mesh
    t = model.properties.element_thickness
    q = m.quads
    quad = ~m.is_tri
    e_idx = np.repeat(np.arange(m.n_elements)[quad], 4)
    a = q[quad].ravel()
    b = np.roll(q[quad], -1, axis=1).ravel()
    key = np.sort(np.column_stack([a, b]), axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, e_idx = key[order], e_idx[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    i = np.nonzero(same)[0]
    e1, e2 = e_idx[i], e_idx[i + 1]
    differ = ~np.isclose(t[e1], t[e2], rtol=1e-6)
    shown = differ & sel[e1] & sel[e2]
    # knot nodes: any node whose elements do not all share one thickness
    tmin = np.full(m.n_nodes, np.inf)
    tmax = np.full(m.n_nodes, -np.inf)
    for c in range(4):
        nodes = np.where(q[:, c] < 0, q[:, 2], q[:, c])
        np.minimum.at(tmin, nodes, t)
        np.maximum.at(tmax, nodes, t)
    knots = int(np.sum(~np.isclose(tmin, tmax, rtol=1e-6)))
    return key[i][shown], knots


def fig_laminate_map(model: BladeModel, out: Path) -> tuple[str, dict[str, Any]]:
    from matplotlib.collections import LineCollection, PolyCollection

    m = model.mesh
    tab = model.dag.table
    path = model.geometry.path()
    loc = path.to_local(m.xyz)  # (x chordwise, y flapwise) in the twisted section frame
    t_mm = model.properties.element_thickness * 1e3
    shell = m.branch >= 0
    surfaces = [
        ("suction side (skin + cap_ss)", shell & (m.upper == 1), 0),
        ("pressure side (skin + cap_ps)", shell & (m.upper == 0), 0),
        ("web_fore", shell & (m.feature == tab.by_name("web_fore").id), 1),
        ("web_aft", shell & (m.feature == tab.by_name("web_aft").id), 1),
    ]
    # log scale: the 3.6-15 mm skin drops would vanish next to the 45 mm root cap
    norm = LogNorm(t_mm[shell].min(), t_mm[shell].max())
    fig, axes = plt.subplots(4, 1, figsize=(13, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1, 1]})
    _, knots = drop_edges(model, shell)
    for ax, (title, sel, coord) in zip(axes, surfaces, strict=True):
        q = np.where(m.quads < 0, m.quads[:, 2:3], m.quads)[sel]
        verts = np.stack([m.xyz[q][..., 2], loc[q][..., coord]], axis=-1)
        pc = PolyCollection(verts, facecolors=SEQUENTIAL(norm(t_mm[sel])), edgecolors="none")
        ax.add_collection(pc)
        edges, _ = drop_edges(model, sel)
        seg = np.stack([np.column_stack([m.xyz[edges[:, j], 2], loc[edges[:, j], coord]])
                        for j in (0, 1)], axis=1)
        ax.add_collection(LineCollection(seg, colors=INK, linewidths=0.5))
        ax.autoscale()
        ax.set_ylabel("chordwise x [m]" if coord == 0 else "flapwise y [m]")
        ax.set_title(f"{title}: {len(edges):,} ply-drop edges", fontsize=9)
        ax.grid(False)
    axes[-1].set_xlabel("z [m]")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQUENTIAL)
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01, label="laminate thickness [mm]")
    cb.set_ticks([4, 6, 10, 15, 20, 30, 45])
    cb.set_ticklabels(["4", "6", "10", "15", "20", "30", "45"])
    fig.suptitle(f"Laminate map: every surface unwrapped to span × chord, coloured by thickness; "
                 f"black = ply drops. {knots:,} of {m.n_nodes:,} nodes sit on a thickness "
                 f"change (CalculiX knots)", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    return save(fig, out, "laminate_map"), {"knot_nodes": knots, "nodes": m.n_nodes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x1")
    ap.add_argument("--conv", default="runs/convergence")
    ap.add_argument("--out", default="runs/viz")
    ap.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conv_dir = Path(args.conv)
    model = create_builder(workers=4).build(case_params(args.case))
    finest = conv_dir / "cases" / "x0.5.json"
    conv = json.loads(finest.read_text()) if finest.exists() else None
    info_path = out / "viz.json"
    info: dict[str, Any] = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "strip" in args.only:
        info["strip"] = fig_station_strip(model, conv, out)
    if "laminate" in args.only:
        info["laminate"] = fig_laminate_map(model, out)[1]
    if {"plane_sections", "strain", "modes"} & set(args.only):
        st, md = load_results(conv_dir, args.case)
        if "plane_sections" in args.only:
            info["plane_sections"] = fig_plane_sections(model, st, out)[1]
        if "strain" in args.only:
            info["strain"] = fig_strain(model, st, out)
        if "modes" in args.only:
            info["modes"] = fig_modes(model, md, out)
    info_path.write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "plane_sections"}, indent=1))


FIGURES = ("strip", "laminate", "plane_sections", "strain", "modes")


if __name__ == "__main__":
    main()
