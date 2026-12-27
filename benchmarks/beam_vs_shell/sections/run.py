"""1d-fem blade sections against a shell-fem shell segment of the same geometry.

A cross-tool study (G-0024: more than one tool makes the number). Stations of a section
record (``station_record.py``), cut by implicit-geometry-kernel, are analysed by:

- **1d-fem thin-walled** (``thin_walled_from_cut``, the baseline);
- **1d-fem 2D** (layered ``Q8`` sections, ``section_mesh`` with the geometry kernel's mesher);
- **shell-fem** shell segments of the same loft, ``shell_<i>.json`` in the shell directory
  (``make_shell_reference.py``).

From the repository root::

    python -m benchmarks.beam_vs_shell.sections.run \\
        --record RECORD.json --core CORE --cap CAP --out DIR --stations 0 6 20

It needs onedfem, anisotropic-section-model and implicit-geometry-kernel, reads the shell
segments from ``--shell-dir`` (default ``--out``), and writes ``summary.json`` and
``report.md`` to ``--out``, which must be outside the repository.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..station_record import SectionRecord, add_record_arguments, output_dir, record_from_args

QUANTITIES = ("EA", "EI_flap", "EI_edge", "GJ")
LABELS = {"EA": "EA", "EI_flap": "EI flap", "EI_edge": "EI edge", "GJ": "GJ"}
TARGETS = {"EA": 0.01, "EI_flap": 0.01, "EI_edge": 0.01, "GJ": 0.03}
CENTRE_TARGET = 0.01  # of the chord
MODELS = ("solid_2d", "shell")
NAMES = {"thin_walled": "1d-fem thin-walled", "solid_2d": "1d-fem 2D", "shell": "shell-fem shell"}


def summary_4x4(K4, tension_centre, shear_centre, chord: float) -> dict[str, object]:
    """EA, bending about the tension centre, GJ (shears free) from a 4 x 4
    [N, M_flap, M_edge, T]."""
    K4 = np.asarray(K4, float)
    EA = K4[0, 0]
    B = K4[1:3, 1:3] - np.outer(K4[1:3, 0], K4[0, 1:3]) / EA
    return {
        "EA": float(EA),
        "EI_flap": float(B[0, 0]),
        "EI_edge": float(B[1, 1]),
        "EI_flap_edge": float(B[0, 1]),
        "GJ": float(1.0 / np.linalg.inv(K4)[3, 3]),
        "tc": [float(v) / chord for v in tension_centre],
        "sc": None if shear_centre is None else [float(v) / chord for v in shear_centre],
    }


def summary_1dfem(K6, tension_centre, shear_centre, chord: float) -> dict[str, object]:
    """1d-fem 6 x 6 (``FORCES`` order N, M_y, M_z, V_y, V_z, T; y chordwise, z flapwise)."""
    C = np.linalg.inv(np.asarray(K6, float))
    keep = [0, 1, 2, 5]
    out = summary_4x4(np.linalg.inv(C[np.ix_(keep, keep)]), tension_centre, shear_centre, chord)
    out["GA_edge"], out["GA_flap"] = float(K6[3][3]), float(K6[4][4])
    return out


def summary_shell(ref: dict, chord: float) -> dict[str, object]:
    """shell-fem 4 x 4 [N, M_x, M_y, M_z] (x chordwise, y flapwise)."""
    out = summary_4x4(ref["K4"], ref["tension_centre"], ref["shear_centre"], chord)
    out["GA_edge"], out["GA_flap"] = float(ref["K6"][0][0]), float(ref["K6"][1][1])
    return out


def load_shell(shell_dir: str | Path | None, index: int) -> dict | None:
    path = None if shell_dir is None else Path(shell_dir) / f"shell_{index}.json"
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def sections(record: SectionRecord, index: int) -> dict:
    """1d-fem thin-walled and 2D analyses of one station (2D is ``None`` where the mesher fails)."""
    from anisotropic_section_model.solid.section_analysis import SolidSectionAnalysis
    from implicit_geometry_kernel.mesh import section_solid_mesh
    from onedfem.interfaces.blade.solid_sections import section_mesh
    from onedfem.interfaces.blade.thin_walled_sections import thin_walled_from_cut

    cut = record.geometry(index).section_at(0.5)
    by_kind = record.laminates(record.station_model(index))

    def lams(wall):
        return by_kind[wall.kind]

    t0 = time.time()
    tw = thin_walled_from_cut(cut, lams).analysis()
    _ = tw.stiffness
    out = {
        "thin_walled": tw,
        "solid_2d": None,
        "solid_2d_error": None,
        "times": {"thin_walled": time.time() - t0},
    }
    t0 = time.time()
    try:
        sa = SolidSectionAnalysis(section_mesh(cut, lams, section_solid_mesh))
        _ = sa.stiffness
        out["solid_2d"] = sa
    except ValueError as exc:  # the layered mesher cannot fit this section
        out["solid_2d_error"] = str(exc)
    out["times"]["solid_2d"] = time.time() - t0
    return out


def compare_station(record: SectionRecord, index: int, shell_dir: str | Path | None = None) -> dict:
    """Every model's summary at one station, and its differences from the thin-walled section."""
    m = record.station_model(index)
    b = sections(record, index)
    tw = b["thin_walled"]
    res: dict = {
        "name": m.name,
        "chord": m.chord,
        "times": b["times"],
        "thin_walled": summary_1dfem(tw.stiffness, tw.tension_centre, tw.shear_centre, m.chord),
    }
    if b["solid_2d"] is not None:
        sa = b["solid_2d"]
        res["solid_2d"] = summary_1dfem(sa.stiffness, sa.tension_centre, sa.shear_centre, m.chord)
    else:
        res["solid_2d_error"] = b["solid_2d_error"]
    shell = load_shell(shell_dir, index)
    if shell:
        res["shell"] = summary_shell(shell, m.chord)
    res["ratios"] = {
        k: {q: res[k][q] / res["thin_walled"][q] - 1.0 for q in QUANTITIES}
        for k in MODELS
        if k in res
    }
    res["centre_offsets"] = {}
    for k in MODELS:
        if k not in res:
            continue
        for c in ("tc", "sc"):
            a, r = res[k].get(c), res["thin_walled"][c]
            if a is not None and r is not None:
                res["centre_offsets"][f"{k}_{c}"] = float(np.hypot(a[0] - r[0], a[1] - r[1]))
    return res


def report(rows: dict) -> str:
    """Markdown table of each model's difference from the thin-walled section."""
    lines = [
        "# 1d-fem sections against a shell-fem shell segment",
        "",
        "Generated by `benchmarks/beam_vs_shell/sections/run.py`. Difference from the 1d-fem "
        "thin-walled section; targets "
        + ", ".join(f"{LABELS[q]} {TARGETS[q]:.0%}" for q in QUANTITIES)
        + f", centres {CENTRE_TARGET:.0%} of the chord.",
        "",
        "| Station | Model | "
        + " | ".join(LABELS[q] for q in QUANTITIES)
        + " | tension centre | shear centre |",
        "|---|---|" + "---|" * (len(QUANTITIES) + 2),
    ]
    for res in rows.values():
        for k in MODELS:
            if k not in res["ratios"]:
                continue
            r = res["ratios"][k]
            off = res["centre_offsets"]
            cells = [f"{r[q]:+.2%}" for q in QUANTITIES]
            cells += [f"{off[f'{k}_{c}']:.2%}" if f"{k}_{c}" in off else "-" for c in ("tc", "sc")]
            lines.append(f"| {res['name']} | {NAMES[k]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(record: SectionRecord, indices, out, shell_dir=None) -> dict:
    out = output_dir(out)
    rows = {i: compare_station(record, i, out if shell_dir is None else shell_dir) for i in indices}
    summary = json.dumps({str(i): r for i, r in rows.items()}, indent=1)
    (out / "summary.json").write_text(summary, encoding="utf-8")
    (out / "report.md").write_text(report(rows), encoding="utf-8")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_record_arguments(ap)
    ap.add_argument("--stations", type=int, nargs="+", required=True)
    ap.add_argument("--shell-dir", help="directory of shell_<i>.json (default: --out)")
    a = ap.parse_args()
    main(record_from_args(a), a.stations, a.out, a.shell_dir)
