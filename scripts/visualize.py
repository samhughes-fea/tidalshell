"""Figures of the working pipeline and close-ups of the remaining weak spots.

Usage::

    python scripts/visualize.py --out runs/visualize [--preset default] [--workers 8]

Writes PNGs (and ``figures.json`` with the numbers quoted in captions). Must run under
``if __name__ == "__main__"`` because station extraction uses worker processes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bem import ThinAerofoilCpProvider
from bem.xfoil import XfoilAnalysis, XfoilRunner
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from tidalshell.aero.pipeline import HydroLoadPipeline
from tidalshell.aero.polars import AnalyticPolarSource, XfoilPolarSource
from tidalshell.aero.pressure_map import XfoilCpSource
from tidalshell.app import BladeModel, apply_preset, create_builder
from tidalshell.kernel.bvh import SegmentBVH
from tidalshell.mesh.quality import quality
from tidalshell.mesh.shell import RIB_BRANCH
from tidalshell.params import ModelParams

# reference palette (dataviz skill): categorical slots in fixed order, status, diverging
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
          "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CRITICAL, WARNING, GOOD = "#d03b3b", "#fab219", "#0ca30c"
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#104281", "#3987e5", "#f0efec", "#e66767", "#9e2a2a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#1c5cab",
                                                         "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2.0,
})


BONDLINE_GREY = "#8a8984"


def feature_colors(model: BladeModel) -> dict[int, str]:
    """Meshed features take the categorical slots in order; volume-only features (bondline
    regions, which are DAG metadata but carry no elements) share one neutral grey."""
    ids = sorted({int(f) for f in np.unique(model.mesh.feature)})
    if len(ids) > len(SERIES):
        raise ValueError("more meshed features than categorical slots; fold into 'other'")
    colors = {f: SERIES[i] for i, f in enumerate(ids)}
    for spec in model.dag.table:
        colors.setdefault(spec.id, BONDLINE_GREY)
    return colors


def save(fig: plt.Figure, out: Path, name: str) -> str:
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path.name


def local(model: BladeModel, pts: np.ndarray) -> np.ndarray:
    return model.geometry.path().to_local(pts)


def element_kind(model: BladeModel) -> np.ndarray:
    m, topo = model.mesh, model.topology
    trans = np.array([topo.is_transition(int(k)) if k < len(m.stations) - 1 else False
                      for k in m.station])
    return np.where(m.branch == RIB_BRANCH, "rib", np.where(trans, "transition", "strip"))


# ----------------------------------------------------------------------------- figures
def fig_section(model: BladeModel, out: Path, z: float) -> tuple[str, dict[str, Any]]:
    dag = model.dag
    rib_z = [r.z for r in dag.ribs]
    candidates = [i for i, zz in enumerate(model.mesh.stations)
                  if all(abs(zz - r) > 1e-6 for r in rib_z)]
    k = min(candidates, key=lambda i: abs(model.mesh.stations[i] - z))
    z = float(model.mesh.stations[k])
    nw = model.networks[k]
    poly = dag.geometry.section_polygon(z)
    lo, hi = poly.min(0) - 0.03, poly.max(0) + 0.03
    nx = 900
    ny = int(nx * (hi[1] - lo[1]) / (hi[0] - lo[0]))
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    s = dag.structure.evaluate(pts)
    meta = np.where(s.phi < 0, s.meta, -1).reshape(gx.shape)
    colors = feature_colors(model)
    names = {sp.id: sp.name for sp in dag.table}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), gridspec_kw={"height_ratios": [3, 2]})
    for ax, zoom in zip(axes, (None, "te"), strict=True):
        rgb = np.ones((*meta.shape, 3)) * np.array([0.99, 0.99, 0.985])
        present = [f for f in np.unique(meta) if f >= 0]
        for f in present:
            c = colors.get(int(f), "#c3c2b7")
            rgb[meta == f] = matplotlib.colors.to_rgb(c)
        ax.imshow(rgb, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), alpha=0.35,
                  interpolation="nearest")
        ax.plot(*np.vstack([poly, poly[:1]]).T, color=INK2, lw=1.0, label="OML (explicit leaf)")
        loop = np.vstack([nw.loop, nw.loop[:1]])
        ax.plot(*loop.T, color=INK, lw=1.4, label="wall mid-surface (field zero set)")
        for br in nw.branches:
            ax.plot(*br.points.T, color=INK, lw=1.4)
        tpl = model.topology.template_at(k)
        xy = model.mesh.xyz[np.abs(model.mesh.xyz[:, 2] - z) < 1e-9]
        ax.plot(xy[:, 0], xy[:, 1], ".", ms=2.2, color=INK2, label="mesh nodes")
        for kp in nw.keys:
            ax.plot(*kp.xy, "o", ms=6, mfc=SURFACE, mec=INK, mew=1.4)
        if zoom is None:
            for kp in nw.keys:
                label = kp.kind.replace("junction:", "").replace("wall:", "")
                ax.annotate(label, kp.xy, xytext=(4, 6), textcoords="offset points",
                            fontsize=6.5, color=INK2)
            handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f], alpha=0.5)
                       for f in present]
            leg1 = ax.legend(handles, [names[int(f)] for f in present], loc="upper left",
                             bbox_to_anchor=(1.01, 1.0), fontsize=7,
                             title="material region\n(DAG metadata)", title_fontsize=7)
            ax.add_artist(leg1)
            ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=7)
            ax.set_title(f"Station z = {z:.2f} m: implicit DAG regions, extracted mid-surface "
                         f"network, {len(tpl.signature)} key points")
        else:
            te = nw.keys[0].xy
            ax.set_xlim(te[0] - 0.12, te[0] + 0.02)
            ax.set_ylim(te[1] - 0.04, te[1] + 0.03)
            ax.set_title("Trailing-edge close-up: the mid-surface loop closes on the medial "
                         "axis where the section is thinner than the laminate")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m] (blade frame)")
        ax.set_ylabel("y [m]")
    fig.tight_layout()
    return save(fig, out, "section_network"), {"z": z, "keys": len(nw.keys)}


def fig_field(model: BladeModel, out: Path, z: float) -> str:
    dag = model.dag
    poly = dag.geometry.section_polygon(z)
    lo, hi = poly.min(0) - 0.05, poly.max(0) + 0.05
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 700),
                         np.linspace(lo[1], hi[1], int(700 * (hi[1] - lo[1]) / (hi[0] - lo[0]))))
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, node, title in ((axes[0], dag.oml, "phi_OML: exact BVH polygon distance"),
                            (axes[1], dag.wall_mid, "phi_mid = (phi_OML + phi_cavity) / 2")):
        phi = node.evaluate(pts).phi.reshape(gx.shape) * 1e3
        lim = np.percentile(np.abs(phi), 98)
        im = ax.imshow(phi, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]),
                       cmap=DIVERGING, vmin=-lim, vmax=lim)
        ax.contour(gx, gy, phi, levels=[0.0], colors=INK, linewidths=1.2)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8, label="signed distance [mm]")
    fig.suptitle(f"Signed-distance fields at z = {z:.2f} m (zero set in black)", x=0.01,
                 ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout()
    return save(fig, out, "fields")


def _poly3d(ax: Any, model: BladeModel, sel: np.ndarray, colors: np.ndarray,
            edge: str = "#ffffff", lw: float = 0.05) -> None:
    c = model.mesh.corners()[sel]
    verts = c[:, :, [2, 0, 1]]  # span horizontal
    pc = Poly3DCollection(verts, facecolors=colors, edgecolors=edge, linewidths=lw)
    ax.add_collection3d(pc)


def fig_blade3d(model: BladeModel, out: Path) -> str:
    m = model.mesh
    colors = feature_colors(model)
    fc = np.array([colors[int(f)] for f in m.feature])
    fig = plt.figure(figsize=(11, 7.6))
    views = ((fig.add_subplot(2, 1, 1, projection="3d"), (0, 12.0), "Full blade"),
             (fig.add_subplot(2, 2, 3, projection="3d"), (0.0, 2.6), "Root cylinder to airfoil"),
             (fig.add_subplot(2, 2, 4, projection="3d"), (5.6, 6.4), "Mid-span rib at z = 6 m"))
    xyz = m.xyz
    for ax, (z0, z1), title in views:
        cen = m.centroids()[:, 2]
        sel = (cen >= z0) & (cen <= z1)
        upper_cut = ~((m.feature == model.dag.table.by_name("skin").id) | np.isin(
            m.feature, [model.dag.table.by_name("cap_ss").id])) | (m.upper != 1)
        if title != "Full blade":
            sel &= upper_cut  # remove suction skin to see inside
        _poly3d(ax, model, sel, fc[sel], edge="#ffffff" if title == "Full blade" else INK,
                lw=0.02 if title == "Full blade" else 0.15)
        box = xyz[(xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)]
        ax.set_xlim(z0, z1)
        ax.set_ylim(box[:, 0].min(), box[:, 0].max())
        ax.set_zlim(box[:, 1].min(), box[:, 1].max())
        span = z1 - z0
        full = title == "Full blade"
        ax.set_box_aspect((span, np.ptp(box[:, 0]), np.ptp(box[:, 1])),
                          zoom=2.2 if full else 1.0)
        ax.view_init(elev=22 if full else 28, azim=-75 if full else -62)
        ax.set_title(title, loc="left")
        ax.set_axis_off()
    names = {sp.id: sp.name for sp in model.dag.table}
    meshed = sorted({int(f) for f in np.unique(m.feature)})
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in meshed]
    fig.legend(handles, [names[f] for f in meshed], loc="upper right", ncol=4, fontsize=8)
    fig.suptitle(f"Gmsh shell mesh: {m.n_elements:,} CQUAD4, {m.n_nodes:,} nodes, "
                 f"{len(model.topology.zones)} spanwise zones (suction skin hidden in close-ups)",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    return save(fig, out, "blade_mesh")


def fig_zones(model: BladeModel, out: Path) -> str:
    topo, m = model.topology, model.mesh
    z = m.stations
    show = ["web_fore", *[b.name for b in topo.zones[0].template.branches
                          if b.kind == "loop"][:3]]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    for j, name in enumerate(show):
        zz, nn = [], []
        for zn in topo.zones:
            bi = zn.template.branch_index(name)
            if bi is None:
                continue
            zz += [z[zn.first], z[zn.last]]
            nn += [zn.template.branches[bi].n * 2] * 2
        if not zz:
            continue
        axes[0].plot(zz, nn, color=SERIES[j], label=name.replace("loop:", "skin "))
        axes[0].annotate(name.replace("loop:", "skin "), (zz[-1], nn[-1]),
                         xytext=(4, 0), textcoords="offset points", fontsize=7,
                         color=INK2, va="center")
    for zn in topo.zones[1:]:
        for ax in axes:
            ax.axvspan(z[zn.first - 1], z[zn.first], color=WARNING, alpha=0.25, lw=0)
    axes[0].set_ylabel("elements across branch")
    axes[0].set_title("Per-zone element counts (after subdivision); transition bands shaded")
    axes[0].legend(fontsize=7, ncol=4, loc="upper right")
    dz = np.diff(z)
    axes[1].step(z[:-1], dz * 1e3 / 2, where="post", color=SERIES[0])
    axes[1].set_ylabel("element length along span [mm]")
    axes[1].set_xlabel("z [m]")
    axes[1].set_title("Spanwise element length: shrinks with the zone so aspect ratio stays "
                      "bounded")
    fig.tight_layout()
    return save(fig, out, "zones")


def fig_quality(model: BladeModel, unzoned: BladeModel | None, out: Path
                ) -> tuple[str, dict[str, Any]]:
    q = model.quality
    kind = element_kind(model)[~model.mesh.is_tri]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    stats: dict[str, Any] = {}
    for ax, (vals, label, thr, better) in zip(axes, (
            (q.aspect_ratio, "aspect ratio", 10.0, "lower"),
            (q.warping_deg, "warping [deg]", 10.0, "lower"),
            (q.scaled_jacobian, "scaled Jacobian", 0.5, "higher")), strict=True):
        bins = np.linspace(vals.min(), vals.max(), 50)
        for j, kd in enumerate(("strip", "transition", "rib")):
            sel = kind == kd
            ax.hist(vals[sel], bins=bins, color=SERIES[j], alpha=0.85, label=kd,
                    histtype="stepfilled", edgecolor=SURFACE, linewidth=0.5)
            fail = (vals[sel] > thr) if better == "lower" else (vals[sel] < thr)
            stats[f"{label}:{kd}"] = int(fail.sum())
        ax.axvline(thr, color=CRITICAL, lw=1.2, ls="--")
        ax.set_yscale("log")
        ax.set_title(label)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Element quality ({model.mesh.n_elements:,} elements, all quads); "
                 "dashed = acceptance threshold", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    fig.tight_layout()
    name = save(fig, out, "quality")
    if unzoned is not None:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        for j, (mod, label) in enumerate(((unzoned, "single topology (before)"),
                                          (model, "spanwise zones (after)"))):
            web = np.isin(mod.mesh.feature, [s.id for s in mod.dag.table
                                             if s.name.startswith("web")])
            qq = quality(mod.mesh)
            cen = mod.mesh.centroids()[~mod.mesh.is_tri][web[~mod.mesh.is_tri], 2]
            ar = qq.aspect_ratio[web[~mod.mesh.is_tri]]
            ax.plot(cen, ar, ".", ms=1.5, color=[CRITICAL, SERIES[0]][j], label=label,
                    alpha=0.6)
            stats[f"web AR max {label}"] = float(ar.max())
        ax.axhline(10, color=INK2, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("z [m]")
        ax.set_ylabel("web element aspect ratio")
        ax.legend(markerscale=6, fontsize=8)
        ax.set_title("Root-cause fix 1: fixed counts + 14x web taper gave AR up to "
                     f"{stats['web AR max single topology (before)']:.0f}; zoning bounds it")
        fig.tight_layout()
        save(fig, out, "fix_zoning")
    return name, stats


def fig_section_props(model: BladeModel, out: Path) -> str:
    sp = model.section_properties()
    z = np.array([s.z for s in sp])
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True)
    for ax, (key, label, unit) in zip(axes.ravel(), (
            ("ea", "Axial stiffness EA", "N"),
            ("ei_flap", "Flapwise EI", "N m^2"),
            ("gj", "Torsional stiffness GJ (multi-cell Bredt)", "N m^2"),
            ("mass_per_length", "Mass per length", "kg/m")), strict=True):
        v = np.array([getattr(s, key) for s in sp])
        ax.plot(z, v, color=SERIES[0])
        if key == "ei_flap":
            ax.plot(z, [s.ei_edge for s in sp], color=SERIES[1])
            ax.annotate("edgewise", (z[-1], sp[-1].ei_edge), xytext=(-40, 8),
                        textcoords="offset points", fontsize=7, color=INK2)
            ax.annotate("flapwise", (z[-1], v[-1]), xytext=(-40, -12),
                        textcoords="offset points", fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_title(f"{label} [{unit}]")
    for ax in axes[1]:
        ax.set_xlabel("z [m]")
    fig.suptitle("Thin-walled section properties from the extracted mid-surface network "
                 "(CLT laminates)",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout()
    return save(fig, out, "section_properties")


def fig_hydro(model: BladeModel, out: Path) -> tuple[str, dict[str, Any]]:
    runner = XfoilRunner()
    if runner.available:
        xa = XfoilAnalysis(runner)
        pipe = HydroLoadPipeline(XfoilPolarSource(xa),
                                 XfoilCpSource(xa))
        src = "XFOIL 6.99 polars + Cp"
    else:
        pipe = HydroLoadPipeline(AnalyticPolarSource(), ThinAerofoilCpProvider())
        src = "analytic polars + thin-airfoil Cp"
    res = pipe.run(model.geometry, model.dag.table, model.mesh, model.params.aero)
    b = res.bem
    fig = plt.figure(figsize=(11, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(b.r, np.degrees(b.alpha), color=SERIES[0])
    ax.set_title("Angle of attack [deg]")
    ax.set_xlabel("r [m]")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(b.r, b.dfn_dr / 1e3, color=SERIES[0], label="dFn/dr (thrust)")
    ax.plot(b.r, b.dft_dr / 1e3, color=SERIES[1], label="dFt/dr (torque)")
    ax.legend(fontsize=7)
    ax.set_title("BEM section loads per blade [kN/m]")
    ax.set_xlabel("r [m]")
    ax = fig.add_subplot(gs[0, 2])
    for j, i in enumerate((1, len(res.curves) // 2, len(res.curves) - 2)):
        c = res.curves[i]
        ax.plot(c.x_upper, -c.cp_upper, color=SERIES[j], label=f"r = {b.r[i]:.1f} m")
        ax.plot(c.x_lower, -c.cp_lower, color=SERIES[j], ls="--", lw=1.2)
    ax.set_title("-Cp at BEM alpha (solid suction, dashed pressure)")
    ax.set_xlabel("x/c")
    ax.legend(fontsize=7)
    m = model.mesh
    e = res.pressure.element_ids - 1
    p = res.pressure.gauge_pressure / 1e3
    g = model.geometry
    lim = float(np.percentile(np.abs(p), 99))
    corners = m.corners()[e]
    cz = corners[:, :, 2]
    cl = local(model, corners.reshape(-1, 3)).reshape(-1, 4, 3)
    cxc = cl[:, :, 0] / g.chord(cz) + g.pitch_axis(cz)
    for j, (side, label) in enumerate(((1, "suction side"), (0, "pressure side"))):
        ax = fig.add_subplot(gs[1, j * 3 // 2: (j + 1) * 3 // 2 if j == 0 else 3])
        sel = m.upper[e] == side
        # stroke each polygon in its own fill colour: unstroked neighbours leave hairline
        # anti-aliasing seams that read as dark blocks at page scale
        sc = PolyCollection(np.stack([cz[sel], cxc[sel]], axis=-1), array=p[sel],
                            cmap=DIVERGING, clim=(-lim, lim), edgecolors="face",
                            linewidths=0.3)
        ax.add_collection(sc)
        ax.set_xlim(cz.min(), cz.max())
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("z [m]")
        ax.set_ylabel("x/c")
        ax.set_title(f"PLOAD4 gauge pressure, {label} [kPa]")
    fig.colorbar(sc, ax=fig.axes[-2:], shrink=0.9, label="gauge pressure [kPa]")
    s = res.summary()
    fig.suptitle(f"Hydrodynamic loads ({src}): V = {res.operating_point.velocity} m/s, "
                 f"TSR {model.params.aero.tsr}, thrust {b.thrust / 1e3:.0f} kN, "
                 f"power {b.power / 1e3:.0f} kW, Cp {b.cp:.3f}",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    return save(fig, out, "hydro"), {k: v for k, v in s.items() if k != "stations"}


def fig_axes(model: BladeModel, out: Path) -> str:
    sp = [s for s in model.section_properties() if s.z >= model.geometry.transition_end]
    z = np.array([s.z for s in sp])
    c = np.array([s.chord for s in sp])
    pa = np.array([s.pitch_axis_fraction for s in sp])
    series = (("shear_center", "elastic axis (shear centre)"),
              ("elastic_center", "tension centre / neutral axis"),
              ("mass_center", "mass centre"),
              ("hydrodynamic_center", "hydrodynamic centre (c/4)"),
              ("buoyancy_center_sealed", "buoyancy, sealed cavity"),
              ("buoyancy_center_flooded", "buoyancy, flooded cavity"),
              ("added_mass_center", "added-mass centre (c/2)"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    ax.axhline(0.3, color=INK2, lw=1, ls=":")
    ax.annotate("pitch / reference axis", (z[-1], 0.3), xytext=(-110, 5),
                textcoords="offset points", fontsize=7, color=INK2)
    for j, (f, label) in enumerate(series):
        x = np.array([getattr(s, f)[0] for s in sp]) / c + pa
        ax.plot(z, x, color=SERIES[j], label=label, lw=1.8)
    ax.set_xlabel("z [m]")
    ax.set_ylabel("chordwise position x/c")
    ax.invert_yaxis()
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Blade axes along the span (LE at the top)")
    # one section with all centres
    s = min(sp, key=lambda s: abs(s.z - 6.3))
    k = int(np.argmin(np.abs(model.mesh.stations - s.z)))
    ax = axes[1]
    poly = model.geometry.local_section(s.z)
    ax.fill(poly[:, 0], poly[:, 1], color="#ecebe7", lw=0)
    nw = model.networks[k]
    loop = local(model, np.column_stack([nw.loop, np.full(len(nw.loop), nw.z)]))
    ax.plot(*np.vstack([loop[:, :2], loop[:1, :2]]).T, color=INK2, lw=1)
    for br in nw.branches:
        pts = local(model, np.column_stack([br.points, np.full(len(br.points), nw.z)]))
        ax.plot(pts[:, 0], pts[:, 1], color=INK2, lw=1)
    ax.plot(0, 0, "+", color=INK, ms=10, mew=1.5)
    for j, (f, _) in enumerate(series):
        x, y = getattr(s, f)
        ax.plot(x, y, "o", ms=7, color=SERIES[j], mec=SURFACE, mew=1.2)
    ax.set_aspect("equal")
    ax.set_title(f"Centres at z = {s.z:.2f} m (+ = pitch axis)")
    ax.set_xlabel("x local [m]")
    fig.tight_layout()
    return save(fig, out, "blade_axes")


def fig_fix_lofted(model: BladeModel, out: Path) -> tuple[str, dict[str, Any]]:
    """Root-cause fix 2: interpolating SDF slices between twisted sections."""
    g = model.geometry
    z = 1.13  # between two of the old 48 interpolation slices, inside the root transition
    slices = np.linspace(0, 12, 48)
    j = int(np.searchsorted(slices, z) - 1)
    w = (z - slices[j]) / (slices[j + 1] - slices[j])
    poly = g.section_polygon(z)
    lo, hi = poly.min(0) - 0.05, poly.max(0) + 0.05
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 600),
                         np.linspace(lo[1], hi[1], int(600 * (hi[1] - lo[1]) / (hi[0] - lo[0]))))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    exact = SegmentBVH(poly).signed_distance(pts)
    old = ((1 - w) * SegmentBVH(g.section_polygon(slices[j])).signed_distance(pts)
           + w * SegmentBVH(g.section_polygon(slices[j + 1])).signed_distance(pts))
    err = (old - exact).reshape(gx.shape) * 1e3
    fig, ax = plt.subplots(figsize=(10, 3.6))
    lim = np.percentile(np.abs(err), 99.5)
    im = ax.imshow(err, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), cmap=DIVERGING,
                   vmin=-lim, vmax=lim)
    ax.plot(*np.vstack([poly, poly[:1]]).T, color=INK, lw=1)
    ax.set_aspect("equal")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label="interpolated - exact phi [mm]")
    ax.set_title(f"Root-cause fix 2: the old OML leaf interpolated phi between slices; at "
                 f"z = {z} m the error reaches {np.abs(err).max():.0f} mm (now exact per z)")
    fig.tight_layout()
    return save(fig, out, "fix_lofted_oml"), {"max_error_mm": float(np.abs(err).max())}


def fig_issue_rib(model: BladeModel, out: Path) -> tuple[str, dict[str, Any]]:
    m = model.mesh
    q = quality(m)
    jac = np.full(m.n_elements, np.nan)
    jac[~m.is_tri] = q.scaled_jacobian
    rib = model.dag.table.by_name("rib_mid").id
    sel = np.nonzero(m.feature == rib)[0]
    c = local(model, m.corners()[sel].reshape(-1, 3)).reshape(-1, 4, 3)[:, :, :2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    bad = jac[sel] < 0.5
    for ax in axes:
        pc = PolyCollection(c, array=jac[sel], cmap=SEQUENTIAL.reversed(), clim=(0.0, 1.0),
                            edgecolors=INK2, linewidths=0.2)
        ax.add_collection(pc)
        ax.add_collection(PolyCollection(c[bad], facecolors="none", edgecolors=CRITICAL,
                                         linewidths=1.4))
        ax.set_aspect("equal")
        ax.autoscale_view()
    te = c[:, :, 0].max()
    axes[1].set_xlim(te - 0.10, te + 0.005)
    ycut = c[c[:, :, 0] > te - 0.1][:, 1]
    axes[1].set_ylim(ycut.min() - 0.005, ycut.max() + 0.005)
    fig.colorbar(pc, ax=axes, shrink=0.8, label="scaled Jacobian")
    axes[0].set_title(f"Open issue: rib at z = 6 m, {int(bad.sum())} elements below J = 0.5 "
                      "(outlined red)")
    axes[1].set_title("TE corner close-up")
    for ax in axes:
        ax.set_xlabel("x local [m]")
    return save(fig, out, "issue_rib_te"), {"rib_bad": int(bad.sum()),
                                            "rib_min_j": float(np.nanmin(jac[sel]))}


def fig_issue_transition(model: BladeModel, out: Path) -> tuple[str, dict[str, Any]]:
    m, topo = model.mesh, model.topology
    q = quality(m)
    warp = np.full(m.n_elements, np.nan)
    jac = np.full(m.n_elements, np.nan)
    warp[~m.is_tri] = q.warping_deg
    jac[~m.is_tri] = q.scaled_jacobian
    kind = element_kind(model)
    bad = (kind == "transition") & ((warp > 10) | (jac < 0.5))
    # the transition band holding most flagged elements
    bands = m.station[bad]
    k = int(np.bincount(bands).argmax()) if bad.any() else next(
        i for i in range(len(m.stations) - 1) if topo.is_transition(i))
    z0, z1 = m.stations[max(k - 3, 0)], m.stations[min(k + 4, len(m.stations) - 1)]
    cen = m.centroids()
    near = (cen[:, 2] >= z0) & (cen[:, 2] <= z1) & (m.branch >= 0)
    in_band = bad & (m.station == k)
    br = np.bincount(m.branch[in_band]).argmax() if in_band.any() else 0
    sel = np.nonzero(near & (m.branch == br))[0]
    cl = local(model, m.corners()[sel].reshape(-1, 3)).reshape(-1, 4, 3)
    # unwrap: chordwise local x (or local y for webs) against span
    name = topo.template_at(k).branches[br].name
    u = cl[:, :, 1] if name.startswith("web") else cl[:, :, 0]
    verts = np.stack([cl[:, :, 2], u], axis=-1)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    vals = warp[sel]
    pc = PolyCollection(verts, array=vals, cmap=SEQUENTIAL, clim=(0, 15), edgecolors=INK2,
                        linewidths=0.3)
    ax.add_collection(pc)
    flag = bad[sel]
    ax.add_collection(PolyCollection(verts[flag], facecolors="none", edgecolors=CRITICAL,
                                     linewidths=1.5))
    ax.axvspan(m.stations[k], m.stations[k + 1], color=WARNING, alpha=0.18, lw=0)
    ax.autoscale_view()
    ax.set_xlabel("z [m]")
    ax.set_ylabel("chordwise position [m]")
    fig.colorbar(pc, ax=ax, label="warping [deg]")
    ax.set_title(f"Open issue: zone transition at z = {m.stations[k]:.2f}-"
                 f"{m.stations[k + 1]:.2f} m on {name}; {int(flag.sum())} flagged here, "
                 f"{int(bad.sum())} in all transitions (outlined red)")
    fig.tight_layout()
    return save(fig, out, "issue_transition"), {
        "transition_flagged": int(bad.sum()), "band_z": float(m.stations[k]), "branch": name}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/visualize")
    ap.add_argument("--preset", default="default")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-before", action="store_true", help="skip the unzoned comparison")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = apply_preset(ModelParams(), args.preset)
    builder = create_builder(workers=args.workers)
    model = builder.build(params)
    unzoned = None
    if not args.no_before:
        # the pre-zoning behaviour: one topology for the whole span and plain spanwise
        # spacing (no aspect-ratio bound)
        flat = replace(params, mesh=replace(params.mesh, zone_length_ratio=1e9,
                                            max_aspect=1e9))
        unzoned = builder.build(flat)
    info: dict[str, Any] = {"elements": model.mesh.n_elements, "nodes": model.mesh.n_nodes,
                            "zones": len(model.topology.zones),
                            "stations": len(model.mesh.stations)}
    info["section"] = fig_section(model, out, 6.3)[1]
    fig_field(model, out, 6.0)
    fig_blade3d(model, out)
    fig_zones(model, out)
    info["quality"] = fig_quality(model, unzoned, out)[1]
    fig_section_props(model, out)
    fig_axes(model, out)
    info["hydro"] = fig_hydro(model, out)[1]
    info["fix_lofted"] = fig_fix_lofted(model, out)[1]
    info["issue_rib"] = fig_issue_rib(model, out)[1]
    info["issue_transition"] = fig_issue_transition(model, out)[1]
    (out / "figures.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
