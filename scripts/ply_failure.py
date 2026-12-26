"""Ply-level failure indices on the blade (plan Step 3).

Builds the blade, runs the MYSTRAN static subcases of the default loads (centrifugal,
gravity, the bem load case's section forces, combined), recovers ply stresses with
:mod:`tidalshell.strength` and evaluates Tsai-Wu, Tsai-Hill, Hashin and maximum stress.
Cross-checks the recovery against MYSTRAN's own ply stresses (F06) on the blade mesh.

**Every result is a PLACEHOLDER**: section forces are the one bem load case from the
design loop. Site data and partial safety factors are not applied. The adapted polar's
pitch-moment coefficient is Cm = 0, a placeholder. The laminate follows a *wind*
reference blade; tidal dynamic pressure is ~50x higher (rho V^2: 1025 x 2.5^2 vs
1.225 x 10^2), so indices well above 1 mean the wind-sized structure is undersized for
tidal loads, not a defect of the recovery.

Usage::

    python scripts/ply_failure.py --case x1 --out runs/strength
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blade_cases import case_params
from figure_style import INK2, SERIES, save

from tidalshell.app import (
    BladeModel,
    create_builder,
    create_exporter,
    default_loads,
    transverse_chord,
)
from tidalshell.design_loop import CM_PLACEHOLDER, aerodynamic_load
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.solvers.runner import MYSTRAN_DIALECT, MystranRunner
from tidalshell.strength import (
    POSITIONS,
    FailureEvaluator,
    FailureResults,
    PlyStressRecovery,
    nodal_displacements,
)

PLACEHOLDER = (
    "PLACEHOLDER: bem load-case section forces on a WIND-sized reference laminate; "
    "site data and partial safety factors are placeholders, not a design result"
)


def run(model: BladeModel, work: Path, section_load: object) -> tuple[Any, Any, dict[int, str]]:
    """``section_load`` is the bem aerodynamic load case. It is not recomputed here."""
    nodal = aerodynamic_load(model, section_load, "operating")  # type: ignore[arg-type]
    loads = default_loads(model, [nodal])
    labels = {sc.id: sc.label for src in loads for sc in src.subcases()}
    create_exporter(MYSTRAN_DIALECT).export(model, work, loads)
    res = MystranRunner().run(work / "model_static.bdf", timeout=7200).raise_on_failure()
    return res, res.read_op2(), labels


def summarise(model: BladeModel, fr: FailureResults) -> dict[str, Any]:
    m = model.mesh
    cen = m.centroids()
    names = {s.id: s.name for s in model.features}
    out: dict[str, Any] = {}
    for crit in fr.indices:
        env = fr.envelope(crit, m.n_elements)
        if not np.isfinite(env.index).any():
            out[crit] = {"max": float("nan"), "unrated": True}  # no strengths for its modes
            continue
        e = int(np.nanargmax(env.index))
        per_feature = {}
        for fid in np.unique(m.feature):
            sel = (m.feature == fid) & np.isfinite(env.index)
            if sel.any():
                k = np.nonzero(sel)[0][np.argmax(env.index[sel])]
                per_feature[names[int(fid)]] = {"max": float(env.index[k]),
                                                "z": float(cen[k, 2]), "mode": env.mode[k]}
        r = np.nonzero((fr.plies.element == e) & (fr.plies.ply == env.ply[e])
                       & (fr.plies.position == env.position[e]))[0][0]
        out[crit] = {"max": float(env.index[e]), "element": e + 1,
                     "xyz": cen[e].round(4).tolist(), "feature": names[int(m.feature[e])],
                     "ply": int(env.ply[e]) + 1, "position": POSITIONS[env.position[e]],
                     "material": fr.plies.material_names[fr.plies.material[r]],
                     "mode": env.mode[e],
                     "stress_MPa": (fr.plies.stress[r] / 1e6).round(3).tolist(),
                     "per_feature": per_feature}
    return out


def mystran_check(model: BladeModel, res: Any, fr: FailureResults, subcase: int,
                  sample: int = 4000) -> dict[str, float]:
    """Recovered vs MYSTRAN mid-ply stresses on a sample of elements: deviation relative to
    the largest ply stress magnitude in the subcase, and the fraction of rows within 2 %."""
    ref = res.ply_stresses().get(subcase, {})
    if not ref:
        return {}
    p = fr.plies
    rows = np.nonzero(p.position == 1)[0]
    rng = np.random.default_rng(0)
    rows = rng.choice(rows, size=min(sample, len(rows)), replace=False)
    scale = float(np.abs(p.stress[p.position == 1]).max())
    dev = []
    for r in rows:
        s = ref.get((int(p.element[r]) + 1, int(p.ply[r]) + 1))
        if s is not None:
            dev.append(np.abs(p.stress[r] - np.asarray(s)).max() / scale)
    d = np.asarray(dev)
    return {"rows": len(d), "median": float(np.median(d)), "p99": float(np.quantile(d, 0.99)),
            "max": float(d.max()), "within_2pct": float((d <= 0.02).mean())}


def fig_span(model: BladeModel, fr: FailureResults, out: Path, tag: str) -> str:
    m = model.mesh
    z = m.centroids()[:, 2]
    bins = np.linspace(0.0, float(z.max()), 61)
    mid = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(figsize=(10, 4))
    for j, crit in enumerate(fr.indices):
        env = fr.envelope(crit, m.n_elements)
        k = np.digitize(z, bins) - 1
        peak = [np.nanmax(env.index[k == i]) if np.isfinite(env.index[k == i]).any()
                else np.nan for i in range(len(mid))]
        ax.plot(mid, peak, color=SERIES[j % len(SERIES)], lw=1.4, label=crit)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("max failure index in span bin")
    ax.set_title(f"Ply failure index along the span, {tag}\n{PLACEHOLDER}", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, out, f"failure_span_{tag}")


def fig_map(model: BladeModel, fr: FailureResults, out: Path, tag: str,
            crit: str = "tsai_wu") -> str:
    """Envelope on the unrolled shell: chordwise x against span z, one panel per side."""
    m = model.mesh
    cen = m.centroids()
    env = fr.envelope(crit, m.n_elements)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    vmax = float(np.nanmax(env.index))
    for ax, (name, sel) in zip(axs, (("y > 0 side", cen[:, 1] >= 0),
                                     ("y < 0 side", cen[:, 1] < 0)), strict=True):
        s = sel & np.isfinite(env.index)
        sc = ax.scatter(cen[s, 0], cen[s, 2], c=env.index[s], s=2, cmap="viridis",
                        vmin=0.0, vmax=vmax)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("x [m]")
    axs[0].set_ylabel("z [m]")
    fig.colorbar(sc, ax=axs, label=f"{crit} failure index")
    fig.suptitle(f"{crit} envelope over plies, {tag} - {PLACEHOLDER}", fontsize=9)
    return save(fig, out, f"failure_map_{crit}_{tag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x1", help="mesh case, as in blade_cases.py")
    ap.add_argument("--out", default="runs/strength")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = create_builder(workers=4).build(case_params(args.case))
    from design_cases import loop_section_load

    res, op2, labels = run(model, out / "work" / args.case,
                           loop_section_load(model, "analytic"))
    axes = MaterialAxisCalculator(model.geometry, model.features,
                                  transverse_chord(model)).compute(model.mesh)
    recovery = PlyStressRecovery(model.mesh, model.properties, axes)
    evaluator = FailureEvaluator([c.material for c in model.properties.materials])
    report: dict[str, Any] = {
        "placeholder": PLACEHOLDER,
        "pitch_moment_coefficient": CM_PLACEHOLDER,
        "case": args.case,
        "unrated_materials": list(evaluator.unrated()),
        "subcases": {},
    }
    for sc, table in sorted(op2.displacements.items()):
        label = labels.get(sc, str(sc))
        fr = evaluator.evaluate(recovery.recover(nodal_displacements(table, model.mesh.n_nodes)))
        entry = {"label": label, "criteria": summarise(model, fr),
                 "mystran_check": mystran_check(model, res, fr, sc)}
        report["subcases"][str(sc)] = entry
        print(f"[{sc} {label}] " + ", ".join(
            f"{k} {v['max']:.3f} ({v['feature']} z={v['xyz'][2]:.2f} ply {v['ply']} {v['mode']})"
            for k, v in entry["criteria"].items()), flush=True)
        print(f"   recovery vs MYSTRAN: {entry['mystran_check']}", flush=True)
        if label == "COMBINED":
            fig_span(model, fr, out, f"{args.case}_{label.lower()}")
            fig_map(model, fr, out, f"{args.case}_{label.lower()}")
    (out / f"failure_{args.case}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
