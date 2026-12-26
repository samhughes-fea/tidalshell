"""Shell reference for the blade beam study: a record segment as a shell-fem shell blade.

Needs shell-fem, implicit-geometry-kernel and CalculiX (``ccx``). From the repository
root::

    python -m benchmarks.beam_vs_shell.blade.make_shell_reference \\
        --record RECORD.json --core CORE --cap CAP --root I --tip J --out DIR

writes ``DIR/shell_reference.json`` and CalculiX's work files under ``DIR/ccx``.

The blade is the same IGK loft as the beams (``segment.py``), meshed by the kernel itself:
its curved shell mesh (``quadratic_shell_mesh``: 8-node quads with their mid-side nodes on
the surface, spar caps stacked on the skin) read by shell-fem as FSDT shells
(``BladeBuilder.from_shell_mesh``), 40 elements along the span, the tip left open (no tip
closure, as the beams have none), and clamped at the root. Three analyses:

- **static** (shell-fem's own solver): 10 kN flap and edge tip forces and a 10 kN m torque
  through a rigid tip (RBE2 on the translations), for the tapered, twisted segment and for
  a prismatic, untwisted one;
- **modal** (CalculiX ``*FREQUENCY`` of the same shell deck, written by shell-fem's
  CalculiX adapter): eight frequencies and the tip motion of each mode;
- **nonlinear** (CalculiX ``NLGEOM``): a flapwise tip force of up to ``--load`` spread over
  the web tip nodes, in 5 % increments, with the mean tip motion at each.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from ..station_record import add_record_arguments, output_dir, record_from_args
from .segment import Segment, add_segment_arguments

N_SPAN = 40
STATIC = {"flap": (1, 1e4), "edge": (0, 1e4), "torque": (5, 1e4)}
P_NONLINEAR = 1.8e6


def build(seg: Segment, prismatic: bool = False, n_span: int = N_SPAN, h_over_chord: float = 0.03):
    from implicit_geometry_kernel.mesh import quadratic_shell_mesh, shell_mesh
    from laminate_constitutive_model import FSDTModel
    from shell_fem import BladeBuilder

    lams = seg.record.shell_laminates(seg.model)
    geo = seg.geometry(prismatic)
    zs = np.linspace(0.0, seg.length, n_span + 1)
    mesh = quadratic_shell_mesh(shell_mesh(geo, h=h_over_chord * seg.tip_chord, zs=list(zs)), geo)
    # an open tip, as the beams have: the static cases close it with a rigid link
    builder = BladeBuilder.from_shell_mesh(mesh, geo, exclude=("tip_closure",))
    return builder.build(lams, FSDTModel())


def static(seg: Segment, prismatic: bool = False, **mesh) -> dict:
    from shell_fem import (
        BoundaryConditions,
        LoadCase,
        StructuralGlobalSolver,
        add_reference_node,
        rigid_link,
    )

    blade = build(seg, prismatic, **mesh)
    mesh = blade.mesh.copy()
    bcs = BoundaryConditions().clamp(blade.nodes("root"))
    tip = add_reference_node(mesh, (0.0, 0.0, seg.length))
    rigid_link(mesh, bcs, tip, blade.nodes("tip"), dofs=(0, 1, 2))
    cases = [LoadCase(k).add_nodal_load(tip, d, v) for k, (d, v) in STATIC.items()]
    sols = StructuralGlobalSolver().solve_many(mesh, bcs, cases)
    return {
        "tip": {k: s.node_displacement(tip).tolist() for k, s in zip(STATIC, sols, strict=False)},
        "loads": {k: list(v) for k, v in STATIC.items()},
        "n_elements": len(blade.mesh.element_ids),
    }


def _ccx(seg: Segment, mode: str, work: Path, load_n: float = P_NONLINEAR) -> dict:
    from shell_fem import BoundaryConditions, LoadCase
    from shell_fem.simulation_runner.backends.base import AnalysisModel
    from shell_fem.simulation_runner.backends.calculix import CalculiXDeckWriter

    blade = build(seg)
    bcs = BoundaryConditions().clamp(blade.nodes("root"))
    tipn = sorted(blade.nodes("tip"))
    webs = [w for w in blade.node_sets if w.startswith("shear_web") or w.startswith("web")]
    web_tip = sorted(set(tipn) & {n for w in webs for n in blade.nodes(w)})
    load = LoadCase("lc")
    if mode == "nonlinear":
        for n in web_tip:
            load.add_nodal_load(n, 1, load_n / len(web_tip))
    else:
        load.add_nodal_load(tipn[0], 1, 0.0)
    work.mkdir(parents=True, exist_ok=True)
    deck = CalculiXDeckWriter().write(
        AnalysisModel(blade.mesh, bcs, load, title=f"seg_{mode}"), work, "seg"
    )
    head, step = deck.path.read_text().split("*STEP\n*STATIC\n", 1)
    head += (
        "*NSET, NSET=TIPN\n"
        + "\n".join(", ".join(map(str, tipn[i : i + 12])) + "," for i in range(0, len(tipn), 12))
        + "\n"
    )
    cloads = step.split("*NODE PRINT")[0]
    if mode == "modal":
        step = "*STEP\n*FREQUENCY\n8\n*NODE PRINT, NSET=TIPN\nU\n*END STEP\n"
    else:
        step = (
            "*STEP, NLGEOM, INC=400\n*STATIC\n0.05, 1.0, 1e-6, 0.05\n"
            + cloads
            + "*NODE PRINT, NSET=TIPN, FREQUENCY=1\nU\n*END STEP\n"
        )
    if mode == "nonlinear":
        # CalculiX's NLGEOM does not converge on offset composite shells (the stacked spar
        # caps): it stalls in the first increment. The nonlinear run puts every stack on the
        # skin mid-surface instead, which leaves out the caps' eccentricity.
        head = re.sub(r", *OFFSET=[-+0-9.eE]+", "", head, flags=re.I)
    deck.path.write_text(head + step)
    r = subprocess.run(
        ["ccx", "seg"],
        cwd=work,
        capture_output=True,
        text=True,
        env=dict(os.environ, OMP_NUM_THREADS=str(os.cpu_count() or 1)),
    )
    (work / "ccx.log").write_text(r.stdout + r.stderr)
    dat = (work / "seg.dat").read_text()
    X = np.array([blade.mesh.node_coordinates(n) for n in tipn])
    series = []
    for b in re.split(r"\n\s*displacements \(vx,vy,vz\) for set TIPN and time\s+", dat)[1:]:
        lines = b.strip().splitlines()
        U = {}
        for ln in lines[1:]:
            p = ln.split()
            if len(p) == 4:
                try:
                    U[int(p[0])] = [float(v) for v in p[1:]]
                    continue
                except ValueError:
                    pass  # a header or text line, not a node row: fall through to the end check
            if U:
                break
        U = np.array([U[n] for n in tipn])
        r_, u_ = X[:, :2] - X[:, :2].mean(0), U[:, :2] - U[:, :2].mean(0)
        twist = float(np.sum(r_[:, 0] * u_[:, 1] - r_[:, 1] * u_[:, 0]) / np.sum(r_**2))
        series.append([float(lines[0].split()[0]), *U.mean(0).tolist(), twist])
    out = {"tip_series": series, "ccx_returncode": r.returncode}
    if mode == "modal":
        freqs = []
        m = re.search(r"E I G E N V A L U E   O U T P U T(.*?)P A R T I C", dat, re.S)
        for ln in (m.group(1) if m else "").splitlines():
            p = ln.split()
            if len(p) == 5 and p[0].isdigit():
                freqs.append(float(p[3]))
        out["frequencies_hz"] = freqs
    else:
        out["P"] = load_n
        out["note"] = "shell offsets removed (CalculiX NLGEOM does not converge with them)"
        if r.returncode:
            out["note"] += (
                f"; CalculiX stopped converging at {100 * series[-1][0]:.0f} % of the load; "
                "the increments reached are kept"
                if series
                else "; CalculiX did not converge"
            )
    return out


def main(seg: Segment, out, load_n: float = P_NONLINEAR) -> dict:
    out = output_dir(out)
    t0 = time.time()
    work = out / "ccx"
    ref = {
        "length": seg.length,
        "n_span": N_SPAN,
        "static": static(seg),
        "static_prismatic": static(seg, prismatic=True),
        "modal": _ccx(seg, "modal", work / "modal"),
        "nonlinear": _ccx(seg, "nonlinear", work / "nonlinear", load_n),
    }
    ref["time"] = time.time() - t0
    (out / "shell_reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print("done in", round(ref["time"]), "s")
    return ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_record_arguments(ap)
    add_segment_arguments(ap)
    ap.add_argument("--load", type=float, default=P_NONLINEAR, help="nonlinear tip force, N")
    a = ap.parse_args()
    main(Segment(record_from_args(a), a.root, a.tip), a.out, a.load)
