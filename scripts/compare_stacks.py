"""Compare a windIO blade's partition stacks with its layer extents, element by element.

Laminate tool chain, step 7. Give the windIO file at run time; the data go to ``--out``
and are kept with the run, never committed (results from private blades stay
private)::

    python scripts/compare_stacks.py --windio path/to/blade.yaml --h 0.5 --out runs/stacks

It runs once and stores all the data, so how to look at them can be chosen later:

* ``stacks.vtu``: the layered mesh with both stacks as cell fields (thickness, areal
  mass, their relative changes, coverage, region, ply counts), for any VTK reader.
* ``stacks.npz``: every number, the mesh, each element's plies in both stacks, the
  per-region table and the run's settings (``write_npz`` lists the arrays).
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.geometry.layers import EDGE_MODES, EDGES
from tidalshell.io.windio import read_windio
from tidalshell.results.stack_comparison import (
    compare_regions,
    element_stacks,
    write_npz,
    write_vtu,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windio", type=Path, required=True, help="the blade's windIO file")
    parser.add_argument("--h", type=float, default=0.5, help="element size in metres")
    parser.add_argument(
        "--edges", choices=EDGE_MODES, default=EDGES,
        help="layer edges as covered shares of elements (default) or as mesh lines",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="data folder (outside the repository)"
    )
    args = parser.parse_args()

    blade = kernel_blade_from_windio(read_windio(args.windio))
    stacks = element_stacks(blade, args.h, edges=args.edges)
    skipped = tuple(blade.blade_layers.skipped)
    args.out.mkdir(parents=True, exist_ok=True)
    write_vtu(stacks, args.out / "stacks.vtu")
    write_npz(
        stacks,
        args.out / "stacks.npz",
        regions=compare_regions(stacks),
        meta={
            "windio_file": args.windio.name,
            "element_size": args.h,
            "layer_edges": args.edges,
            "skipped_layers": np.asarray(skipped, dtype=str),
            "tidalshell_version": version("tidalshell"),
            "kernel_version": version("implicit-geometry-kernel"),
        },
    )
    print(f"wrote {args.out}; layers not placed: {', '.join(skipped) if skipped else 'none'}")


if __name__ == "__main__":
    main()
