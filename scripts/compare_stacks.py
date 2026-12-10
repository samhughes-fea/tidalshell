"""Compare a windIO blade's partition stacks with its layer extents, element by element.

Laminate tool chain, step 7. Give the windIO file at run time; the report goes to
``--out`` and is kept with the run, never committed (results from private blades
stay private)::

    python scripts/compare_stacks.py --windio path/to/blade.yaml --h 0.5 --out runs/stacks

It writes ``regions.csv`` (per region: elements, uncovered, area, old and new mass,
mass change, worst element thickness and mass change) and ``elements.csv`` (every
element's region, partition, z, area and both stacks' thickness and areal mass).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.io.windio import read_windio
from tidalshell.results.stack_comparison import compare_regions, element_stacks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windio", type=Path, required=True, help="the blade's windIO file")
    parser.add_argument("--h", type=float, default=0.5, help="element size in metres")
    parser.add_argument(
        "--out", type=Path, required=True, help="report folder (outside the repository)"
    )
    args = parser.parse_args()

    blade = kernel_blade_from_windio(read_windio(args.windio))
    stacks = element_stacks(blade, args.h)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "regions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "region",
                "elements",
                "uncovered",
                "area_m2",
                "old_mass_kg",
                "new_mass_kg",
                "mass_change",
                "max_element_thickness_change",
                "max_element_mass_change",
            ]
        )
        for r in compare_regions(stacks):
            w.writerow(
                [
                    r.region,
                    r.elements,
                    r.uncovered,
                    r.area,
                    r.old_mass,
                    r.new_mass,
                    r.mass_change,
                    r.max_thickness_change,
                    r.max_mass_change,
                ]
            )
    with (args.out / "elements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "element",
                "region",
                "partition",
                "z_m",
                "area_m2",
                "old_thickness_m",
                "new_thickness_m",
                "old_areal_mass",
                "new_areal_mass",
                "covered",
            ]
        )
        for i in range(len(stacks.region)):
            w.writerow(
                [
                    i,
                    stacks.region[i],
                    stacks.partition[i],
                    stacks.z[i],
                    stacks.area[i],
                    stacks.old_thickness[i],
                    stacks.new_thickness[i],
                    stacks.old_mass[i],
                    stacks.new_mass[i],
                    bool(stacks.covered[i]),
                ]
            )
    skipped = blade.blade_layers.skipped
    print(f"wrote {args.out}; layers not placed: {', '.join(skipped) if skipped else 'none'}")


if __name__ == "__main__":
    main()
