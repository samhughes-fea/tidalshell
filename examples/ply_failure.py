"""Ply failure criteria: four envelopes and the failure index through a laminate.

``tidalshell.strength`` rates every ply stress state (sigma1, sigma2, tau12 in the ply axes)
with Tsai-Wu, Tsai-Hill, Hashin and maximum stress, each as a failure index FI = 1 / R
(R: the factor the stress state can be scaled by before the criterion is met), so FI = 1
is failure under every criterion and they compare directly. A missing strength leaves the
modes that need it unrated.

The first figure draws each criterion's FI = 1 envelope for two of the default library's
materials; the second loads a [0/45/-45/90]s laminate of unidirectional glass with a
prescribed mid-surface strain and curvature and follows the failure index through its
thickness, as the solver-independent recovery (``tidalshell.strength.recovery``) does at
every element: laminate strains eps0 + zeta kappa, rotated into each ply
(``rotate_strain``), stressed with the ply's reduced stiffness. No solver is run. The
allowables are the synthetic default blade's, not a design basis.

Usage::

    python examples/ply_failure.py [--out runs/examples/ply_failure]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from laminate_constitutive_model import integrate_abd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_style import GRID, INK, INK2, SERIES, save

from tidalshell.composite.laminates import laminate_of, reduced_stiffness
from tidalshell.composite.materials import OrthotropicMaterial, Ply
from tidalshell.factories import library_from_params
from tidalshell.params import ModelParams
from tidalshell.strength import (
    Allowables,
    FailureCriterion,
    Hashin,
    MaxStress,
    TsaiHill,
    TsaiWu,
    rotate_strain,
)

CRITERIA: tuple[FailureCriterion, ...] = (TsaiWu(), TsaiHill(), Hashin(), MaxStress())
COLOR = {c.name: SERIES[i] for i, c in enumerate(CRITERIA)}
STYLE = {"tsai_wu": "-", "tsai_hill": "-", "hashin": "-", "max_stress": (0, (4, 3))}
#: prescribed mid-surface strain (ex, ey, gxy) and curvature [1/m] of the stack
EPS0 = np.array([0.0024, -0.0008, 0.0016])
KAPPA = np.array([0.6, 0.0, 0.0])
ANGLE_COLOR = {0.0: SERIES[0], 45.0: SERIES[2], -45.0: SERIES[3], 90.0: SERIES[1]}
ANGLES = (0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0)
PLY_T = 0.001


def fig_envelopes(lib: Any, names: tuple[str, ...], out: Path) -> tuple[str, dict[str, Any]]:
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 4.4 * len(names)),
                             layout="constrained")
    info: dict[str, Any] = {}
    for row, name in zip(axes, names, strict=True):
        mat = lib.material(name)
        allow = Allowables.of(mat)
        assert allow is not None and allow.complete
        info[name] = {k: getattr(allow, k) / 1e6 for k in ("xt", "xc", "yt", "yc", "s")}
        planes = (("sigma1", "sigma2", (-1.25 * allow.xc, 1.25 * allow.xt),
                   (-1.25 * allow.yc, 1.25 * allow.yt), (0, 1)),
                  ("sigma2", "tau12", (-1.25 * allow.yc, 1.25 * allow.yt),
                   (-1.25 * allow.s, 1.25 * allow.s), (1, 2)))
        for ax, (xl, yl, xr, yr, (i, j)) in zip(row, planes, strict=True):
            gx, gy = np.meshgrid(np.linspace(*xr, 401), np.linspace(*yr, 401))
            stress = np.zeros((gx.size, 3))
            stress[:, i], stress[:, j] = gx.ravel(), gy.ravel()
            for c in CRITERIA:
                fi = c.index(stress, allow).reshape(gx.shape)
                ax.contour(gx / 1e6, gy / 1e6, fi, levels=[1.0], colors=COLOR[c.name],
                           linewidths=1.8, linestyles=[STYLE[c.name]])
                ax.plot([], [], color=COLOR[c.name], ls=STYLE[c.name], label=c.name)
            for v in (allow.xt, -allow.xc) if i == 0 else (allow.yt, -allow.yc):
                ax.axvline(v / 1e6, color=INK2, lw=0.6, ls=":")
            for v in (allow.yt, -allow.yc) if j == 1 else (allow.s, -allow.s):
                ax.axhline(v / 1e6, color=INK2, lw=0.6, ls=":")
            ax.axhline(0, color=GRID, lw=0.8)
            ax.axvline(0, color=GRID, lw=0.8)
            ax.set_xlabel(f"{xl} [MPa]")
            ax.set_ylabel(f"{yl} [MPa]")
            other = "tau12 = 0" if (i, j) == (0, 1) else "sigma1 = 0"
            ax.set_title(f"{name}, {other}", fontsize=9)
        row[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("FI = 1 envelopes of the four criteria (default library allowables; dotted: "
                 "the strengths). With tau12 = 0 Hashin's modes reduce to maximum stress",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    return save(fig, out, "ply_failure_envelopes"), info


def stack_results(lib: Any, plies: tuple[Ply, ...]) -> list[dict[str, Any]]:
    """Ply strains, stresses and failure indices at the bottom, middle and top of every
    ply (outer face first, as the library lists them; zeta from the mid-plane)."""
    h = sum(p.thickness for p in plies)
    zeta0 = 0.5 * h
    rows = []
    for k, p in enumerate(plies):
        mat = lib.material(p.material)
        assert isinstance(mat, OrthotropicMaterial)
        allow = Allowables.of(mat)
        assert allow is not None
        for frac in (0.0, 0.5, 1.0):
            zeta = zeta0 - frac * p.thickness
            e12 = rotate_strain((EPS0 + zeta * KAPPA)[None], p.angle)
            s12 = e12 @ reduced_stiffness(mat).T
            row = {"ply": k, "angle": p.angle, "zeta": zeta, "stress_mpa": (s12[0] / 1e6).tolist(),
                   "fi": {}, "mode": {}}
            for c in CRITERIA:
                modes = c.modes(s12, allow)
                row["fi"][c.name] = float(c.index(s12, allow)[0])
                row["mode"][c.name] = max(modes, key=lambda m: np.nan_to_num(modes[m][0]))
            rows.append(row)
        zeta0 -= p.thickness
    return rows


def fig_stack(lib: Any, out: Path) -> tuple[str, dict[str, Any]]:
    plies = tuple(Ply("ud_glass", PLY_T, a) for a in ANGLES)
    abd = integrate_abd(laminate_of(plies, lib.materials))
    nm = abd @ np.concatenate([EPS0, KAPPA])
    rows = stack_results(lib, plies)
    z = np.array([r["zeta"] for r in rows]) * 1e3
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.2, 1.2, 1.4]})
    for ax in axes:
        for k, p in enumerate(plies):
            top = (0.5 * len(plies) - k) * PLY_T * 1e3
            ax.axhspan(top - PLY_T * 1e3, top, color=ANGLE_COLOR[p.angle], alpha=0.10, lw=0)
            if ax is axes[0]:
                ax.annotate(f"{p.angle:.0f} deg", (0.0, top - 0.5 * PLY_T * 1e3),
                            xycoords=("axes fraction", "data"), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=7, color=INK2)
        ax.set_ylim(z.min(), z.max())
    lamstrain = np.array([EPS0 + r["zeta"] * KAPPA for r in rows]) * 1e3
    for j, label in enumerate(("ex", "ey", "gxy")):
        axes[0].plot(lamstrain[:, j], z, color=SERIES[j], label=label)
    axes[0].set_xlabel("laminate strain [1e-3] (continuous)")
    axes[0].set_ylabel("zeta [mm] from the mid-plane (outer face up)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Prescribed eps0 + zeta kappa", fontsize=9)
    s = np.array([r["stress_mpa"] for r in rows])
    for j, label in enumerate(("sigma1", "sigma2", "tau12")):
        axes[1].plot(s[:, j], z, color=SERIES[j], label=label)
    axes[1].set_xlabel("ply stress in ply axes [MPa] (jumps at ply interfaces)")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Ply stresses", fontsize=9)
    for c in CRITERIA:
        axes[2].plot([r["fi"][c.name] for r in rows], z, color=COLOR[c.name],
                     ls=STYLE[c.name], label=c.name)
    axes[2].axvline(1.0, color=INK, lw=1, ls="--")
    for k in range(len(plies)):
        mid = rows[3 * k + 1]
        worst = max(rows[3 * k: 3 * k + 3], key=lambda r: r["fi"]["hashin"])
        axes[2].annotate(worst["mode"]["hashin"].replace("_", " "),
                         (worst["fi"]["hashin"], mid["zeta"] * 1e3), xytext=(6, 0),
                         textcoords="offset points", fontsize=6.5, color=COLOR["hashin"],
                         va="center")
    axes[2].set_xlabel("failure index FI = 1 / R")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].set_title("Failure index per criterion (Hashin's governing mode labelled)",
                      fontsize=9)
    fig.suptitle(
        f"[0/45/-45/90]s ud_glass, {len(plies) * PLY_T * 1e3:g} mm: eps0 = "
        f"({', '.join(f'{v * 1e3:g}' for v in EPS0)}) 1e-3, kappa_x = {KAPPA[0]:g} 1/m; "
        f"from the ABD: Nx = {nm[0] / 1e3:.0f} kN/m, Nxy = {nm[2] / 1e3:.0f} kN/m, "
        f"Mx = {nm[3]:.0f} N m/m", x=0.01, ha="left", fontsize=10, fontweight="semibold")
    worst = {c.name: max(r["fi"][c.name] for r in rows) for c in CRITERIA}
    info = {"eps0": EPS0.tolist(), "kappa": KAPPA.tolist(), "angles": list(ANGLES),
            "resultants_N_per_m_and_Nm_per_m": nm.tolist(), "max_fi": worst, "rows": rows}
    return save(fig, out, "ply_failure_stack"), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "examples" / "ply_failure")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = library_from_params(ModelParams())
    f1, allow = fig_envelopes(lib, ("ud_glass", "triax_glass"), args.out)
    f2, stack = fig_stack(lib, args.out)
    info = {"allowables_mpa": allow, "stack": stack, "figures": [f1, f2]}
    (args.out / "ply_failure.json").write_text(json.dumps(info, indent=1))
    print("max FI through the stack: " + ", ".join(f"{k} {v:.2f}"
                                                   for k, v in stack["max_fi"].items())
          + f"; figures in {args.out}")


if __name__ == "__main__":
    main()
