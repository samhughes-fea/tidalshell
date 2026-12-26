"""shell-fem shell segments of section-record stations, the sections study's reference.

Needs shell-fem and implicit-geometry-kernel. From the repository root::

    python -m benchmarks.beam_vs_shell.sections.make_shell_reference \\
        --record RECORD.json --core CORE --cap CAP --out DIR --stations 0 6 20

writes ``DIR/shell_<index>.json`` for each station. Each station is lofted prismatic over
8 chords from the same IGK geometry the section models cut (``station_record.py``) and
meshed by the kernel itself: its curved shell mesh (``quadratic_shell_mesh``: 8-node quads
with their mid-side nodes on the surface, spar caps stacked on the skin) read by shell-fem
as FSDT shells (``BladeBuilder.from_shell_mesh``), 32 elements along the span, the tip left
open. ``beam_section_properties`` loads it as a cantilever through a rigid tip and measures
the middle fifth. Its axes are x chordwise and y flapwise about the pitch axis, the same as
the 1d-fem section's (y, z).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..station_record import SectionRecord, add_record_arguments, output_dir, record_from_args

LENGTH_CHORDS, N_SPAN, H_OVER_CHORD = 8.0, 32, 0.0315


def run(
    record: SectionRecord,
    index: int,
    *,
    length_chords: float = LENGTH_CHORDS,
    n_span: int = N_SPAN,
    h_over_chord: float = H_OVER_CHORD,
) -> dict:
    from implicit_geometry_kernel.mesh import quadratic_shell_mesh, shell_mesh
    from laminate_constitutive_model import FSDTModel
    from shell_fem import BladeBuilder, beam_section_properties

    m = record.station_model(index)
    length = length_chords * m.chord
    geo = record.geometry(index, length=length)
    t0 = time.time()
    zs = np.linspace(0.0, length, n_span + 1)
    mesh = quadratic_shell_mesh(shell_mesh(geo, h=h_over_chord * m.chord, zs=list(zs)), geo)
    # an open segment, as beam_section_properties assumes: it adds its own rigid tip
    blade = BladeBuilder.from_shell_mesh(mesh, geo, exclude=("tip_closure",)).build(
        record.shell_laminates(m), FSDTModel()
    )
    p = beam_section_properties(blade)
    return {
        "index": index,
        "K4": p.stiffness.tolist(),
        "K6": p.stiffness_6x6.tolist(),
        "shear_centre": list(p.shear_centre),
        "tension_centre": list(p.tension_centre),
        "mass": p.mass_per_length,
        "time": time.time() - t0,
        "n_elements": len(blade.mesh.element_ids),
        "length_chords": length_chords,
        "n_span": n_span,
    }


def main(record: SectionRecord, indices, out, **kw) -> None:
    out = output_dir(out)
    for i in indices:
        res = run(record, i, **kw)
        (out / f"shell_{i}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(i, "done in", round(res["time"], 1), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_record_arguments(ap)
    ap.add_argument("--stations", type=int, nargs="+", required=True)
    a = ap.parse_args()
    main(record_from_args(a), a.stations, a.out)
