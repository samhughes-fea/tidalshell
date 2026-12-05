"""Size a monolithic tidal laminate against the design load cases (plan Step 4).

Fully stressed design over integer ply counts: every iteration runs the case matrix
(:mod:`design_cases`), takes the Tsai-Wu envelope over the cases in each design group's
region, and rescales that group's ply count by ``(FI / target) ** e`` (``e = 1`` for
membrane-dominated groups, ``1/2`` for bending-dominated skins), rounded up.

Design groups (monolithic, no sandwich panels):

* ``skin`` — continuous triax plies (skin outboard of the root build-up);
* ``skin_root`` — triax root build-up, dropping linearly to zero at ``root_end``;
* ``cap_root`` / ``cap_tip`` — UD cap plies at the root and the tip (linear drop between);
* ``web_face`` — +-45 biax plies on each face of the web (foam-cored webs kept).

**Tip deflection limit** (stiffness constraint, applied every iteration): the largest tip
displacement over all critical states must not exceed ``--tip-limit`` (default 10 %) of the
blade length (span). Deflection scales roughly as 1 / EI and the caps carry most of the
bending stiffness, so the cap groups take the larger of their strength-driven count and
``count * deflection / limit``. Converged = every group at FI <= target and the tip within
the limit. This is a heuristic (fully stressed design plus stiffness resizing), not a formal
mass optimiser: it finds a light feasible design, it does not prove a minimum.

**Every result is a PLACEHOLDER** (generic site data, 30 m depth, no partial safety factors).
Section forces are the one bem load case from the design loop, shared across the azimuth
and wave states. FI <= target here means "no ply reaches its strength under those
placeholder loads", not a certified design. The adapted polar's Cm = 0 is a placeholder.
The maximum is taken over every element (nothing is masked); the report states whether the
governing elements lie in elements that fail the mesh quality gates.

Usage::

    python scripts/size_laminate.py --case x2 --out runs/sizing [--no-hydrostatic]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convergence import case_params
from design_cases import run_matrix

from tidalshell.app import BladeModel
from tidalshell.params import LayupSpec, ModelParams, PlyGroupSpec
from tidalshell.strength import FailureResults

TRIAX, UD, BIAX = 0.0012, 0.001, 0.001


@dataclass(frozen=True)
class Design:
    skin: int = 3
    skin_root: int = 10
    root_end: float = 2.5
    cap_root: int = 30
    cap_tip: int = 6
    web_face: int = 2

    def params(self, base: ModelParams, name: str) -> ModelParams:
        span = base.blade.span
        skin_groups = [PlyGroupSpec("triax_glass", TRIAX, 0.0, self.skin, 0.0, 1e3)]
        if self.skin_root:
            skin_groups.append(PlyGroupSpec("triax_glass", TRIAX, 0.0, self.skin_root, 0.0,
                                            self.root_end, 0))
        layups = {lay.name: lay for lay in base.layups}
        layups["skin"] = LayupSpec("skin", tuple(skin_groups))
        layups["spar_cap"] = LayupSpec("spar_cap", (
            PlyGroupSpec("ud_glass", UD, 0.0, self.cap_root, 0.0, span + 1e-3, self.cap_tip),),
            base="skin")
        layups["web"] = LayupSpec("web", (
            PlyGroupSpec("biax_glass", BIAX, 45.0, self.web_face, 0.0, 1e3),
            PlyGroupSpec("foam", 0.015, 0.0, 1, 0.0, 1e3),
            PlyGroupSpec("biax_glass", BIAX, -45.0, self.web_face, 0.0, 1e3)))
        return replace(base, name=name, layups=tuple(layups.values()))


#: design group -> (exponent, minimum plies)
GROUPS = {"skin": (0.5, 2), "skin_root": (0.5, 0), "cap_root": (1.0, 4), "cap_tip": (1.0, 2),
          "web_face": (1.0, 1)}


def group_indices(model: BladeModel, results: dict[str, FailureResults], design: Design
                  ) -> dict[str, dict[str, Any]]:
    """Tsai-Wu envelope over the cases in each group's region, with the governing element."""
    m = model.mesh
    n = m.n_elements
    env = np.nanmax(np.vstack([r.envelope("tsai_wu", n).index for r in results.values()]),
                    axis=0)
    case_of = np.argmax(np.nan_to_num(np.vstack([r.envelope("tsai_wu", n).index
                                                 for r in results.values()]), nan=-1.0),
                        axis=0)
    names = list(results)
    z = m.centroids()[:, 2]
    t = model.dag.table
    skin = m.feature == t.by_name("skin").id
    caps = np.isin(m.feature, [s.id for s in t if s.name.startswith("cap")])
    webs = np.isin(m.feature, [s.id for s in t if s.name.startswith("web")])
    half = 0.5 * model.geometry.span
    q = model.quality
    poor = (q.warping_deg > 10.0) | (q.aspect_ratio > 10.0) | (q.scaled_jacobian < 0.5)
    regions = {"skin": skin & (z >= design.root_end), "skin_root": skin & (z < design.root_end),
               "cap_root": caps & (z < half), "cap_tip": caps & (z >= half), "web_face": webs}
    out = {}
    for g, sel in regions.items():
        sel = sel & np.isfinite(env)
        if not sel.any():
            out[g] = {"fi": 0.0}
            continue
        k = np.nonzero(sel)[0][np.argmax(env[sel])]
        out[g] = {"fi": float(env[k]), "z": float(z[k]), "case": names[case_of[k]],
                  "element": int(k) + 1, "poor_quality_element": bool(poor[k]),
                  "fi_excluding_poor_quality": float(np.max(env[sel & ~poor]))
                  if (sel & ~poor).any() else 0.0}
    return out


#: largest change of a group's ply count in one iteration (fully stressed updates overshoot
#: when the index is far from the target or not governed by the group's own plies)
MAX_GROWTH, MAX_SHRINK = 2.0, 0.7
#: the wall (skin + cap) on one side may fill at most this fraction of the local section
#: thickness; beyond it the cavity, and with it the webs' attachment, closes
MAX_WALL_FRACTION = 0.35


#: groups resized for stiffness when the tip deflection exceeds its limit
STIFFNESS_GROUPS = ("cap_root", "cap_tip")


def resize(design: Design, fi: dict[str, dict[str, Any]], target: float,
           deflection_ratio: float = 0.0) -> Design:
    """``deflection_ratio`` = tip deflection / limit (> 1: too flexible)."""
    new = asdict(design)

    def step(cur: int, factor: float, lo: int) -> int:
        factor = min(max(factor, MAX_SHRINK), MAX_GROWTH)
        return max(math.ceil(cur * factor), lo)

    for g, (e, lo) in GROUPS.items():
        factor = (fi[g]["fi"] / target) ** e
        if g in STIFFNESS_GROUPS:
            factor = max(factor, deflection_ratio)
        if g == "skin_root":
            # the root region carries skin + root plies: size the total, keep the skin count
            total = design.skin + design.skin_root
            new[g] = max(step(total, factor, design.skin) - new["skin"], lo)
            continue
        new[g] = step(new[g], factor, lo)
    if new["cap_tip"] > new["cap_root"]:
        new["cap_root"] = new["cap_tip"]
    return Design(**new)


def wall_fraction(design: Design, base: ModelParams) -> tuple[float, float]:
    """Largest (skin + cap) thickness on one side over the local section thickness, and z."""
    from tidalshell.factories import geometry_from_params

    g = geometry_from_params(base.blade)
    z = np.linspace(0.0, g.span, 241)
    skin = design.skin * TRIAX + design.skin_root * TRIAX * np.clip(
        1.0 - z / design.root_end, 0.0, 1.0)
    cap = UD * (design.cap_root + (design.cap_tip - design.cap_root) * z / g.span)
    depth = g.thickness_ratio(z) * g.chord(z)
    frac = (skin + cap) / depth
    k = int(np.argmax(frac))
    return float(frac[k]), float(z[k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x2")
    ap.add_argument("--out", default="runs/sizing")
    ap.add_argument("--target", type=float, default=1.0, help="Tsai-Wu target (no factors)")
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--polars", choices=["xfoil", "analytic"], default="xfoil")
    ap.add_argument("--no-hydrostatic", action="store_true")
    ap.add_argument("--tip-limit", type=float, default=0.10,
                    help="tip deflection limit as a fraction of the blade length")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = case_params(args.case)
    limit = args.tip_limit * base.blade.span
    design = Design()
    history: list[dict[str, Any]] = []
    for it in range(args.iterations):
        params = design.params(base, f"tidal_it{it}")
        model, report, results = run_matrix(params, args.case, out / f"it{it}", args.polars,
                                            not args.no_hydrostatic, figures=False)
        fi = group_indices(model, results, design)
        tips = {c: v["tip_deflection_m"] for c, v in report["cases"].items()}
        worst = max(tips, key=lambda c: tips[c])
        ratio = tips[worst] / limit
        row = {"iteration": it, "design": asdict(design), "groups": fi,
               "shell_mass_kg": report["shell_mass_kg"],
               "tip_deflection_m": tips,
               "tip_limit_m": limit, "tip_ratio": ratio, "tip_governing_case": worst,
               "tip_flap_m": report["cases"][worst]["tip_flap_m"]}
        history.append(row)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        print(f"it {it}: {asdict(design)} mass {report['shell_mass_kg']:.0f} kg; tip "
              f"{tips[worst]:.3f} m / limit {limit:.3f} m ({worst}); FI " +
              ", ".join(f"{g}={v['fi']:.2f}" for g, v in fi.items()), flush=True)
        nxt = resize(design, fi, args.target, ratio)
        frac, zf = wall_fraction(nxt, base)
        if frac > MAX_WALL_FRACTION:
            print(f"stopping: the next design fills {frac:.0%} of the section thickness at "
                  f"z={zf:.2f} m (limit {MAX_WALL_FRACTION:.0%}); a monolithic laminate of "
                  f"these ply groups cannot meet the target there", flush=True)
            history[-1]["stopped"] = {"next_design": asdict(nxt), "wall_fraction": frac,
                                      "z": zf}
            (out / "history.json").write_text(json.dumps(history, indent=1))
            break
        done = all(v["fi"] <= args.target for v in fi.values()) and ratio <= 1.0
        if done and nxt == design:
            break
        if done:
            # feasible: accept reductions only one step at a time towards the target
            design = nxt
            continue
        design = nxt
    (out / "final_design.json").write_text(json.dumps(
        {"design": asdict(design), "converged": bool(history and all(
            v["fi"] <= args.target for v in history[-1]["groups"].values())
            and history[-1]["tip_ratio"] <= 1.0),
         "tip_limit_m": limit, "tip_limit_fraction": args.tip_limit,
         "placeholder": "PLACEHOLDER loads, no partial safety factors"}, indent=1))
    design.params(base, "tidal_sized").to_json(out / "tidal_sized.json")


if __name__ == "__main__":
    main()
