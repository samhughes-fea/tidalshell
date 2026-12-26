"""Solver validation figure: cantilever strips against theory (MYSTRAN, CalculiX).

Usage::

    python scripts/solver_report.py --out runs/solver_report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from figure_style import INK2, SERIES, save

from tidalshell.solvers.runner import MYSTRAN_DIALECT, CcxRunner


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
            from laminate_constitutive_model import integrate_abd

            from tidalshell.composite.laminates import laminate_of
            from tidalshell.composite.materials import Ply

            abd = integrate_abd(laminate_of([Ply("m", tc.T, ang)], {"m": tc.UD}))
            exp = q * tc.B * tc.L**4 / (8 * tc.B / np.linalg.inv(abd[3:, 3:])[0, 0])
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
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(fontsize=8)
    ax.set_title("Cantilever strips: two independent solvers against beam theory / CLT")
    fig.tight_layout()
    return save(fig, out, "solver_strips")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/solver_report")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    strips = strip_cases(out / "solver_work" / "strips")
    fig_strips(strips, out)
    (out / "solver_report.json").write_text(json.dumps({"strips": strips}, indent=2))
    print(json.dumps(strips, indent=1))


if __name__ == "__main__":
    main()
