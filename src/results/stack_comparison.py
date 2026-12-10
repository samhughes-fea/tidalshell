"""Old and new laminate stacks of a windIO blade, element by element (laminate tool chain, step 7).

The partition stacks (``geometry.stacks.WindioStacks``) step each windIO layer onto
every partition that contains its arc band, at the partition's own run. The blade
layers (``geometry.layers.BladeLayers``) place each layer where the file puts it, as
the kernel's layer extents, on a mesh with a line at every layer edge. This module
gives both stacks on that one mesh, at each element's centroid, so the switch from
the first to the second can be judged per region before the PCOMPs move.

Nothing here is written to the repository: run it on a blade at run time
(``scripts/compare_stacks.py``) and keep the report with the run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.layers import BladeLayers, element_areas, element_centroids


@dataclass(frozen=True)
class ElementStacks:
    """Both stacks of every element of the layered mesh: thickness (m) and areal mass (kg/m²).

    ``region`` is ``cap`` (a skin element on a spar-cap partition), ``skin``, ``web`` or
    ``tip_closure``. ``covered`` is False where no layer extent reaches the element
    (its new stack is then the mesh's wall labels, not windIO layers, and is NaN here).
    """

    region: tuple[str, ...]
    partition: tuple[str, ...]
    z: np.ndarray
    area: np.ndarray
    old_thickness: np.ndarray
    new_thickness: np.ndarray
    old_mass: np.ndarray
    new_mass: np.ndarray
    covered: np.ndarray


@dataclass(frozen=True)
class RegionComparison:
    """One region's totals and worst element differences (new less old, over old)."""

    region: str
    elements: int
    uncovered: int
    area: float
    old_mass: float
    new_mass: float
    max_thickness_change: float
    max_mass_change: float

    @property
    def mass_change(self) -> float:
        """Relative change of the region's mass, new less old over old."""
        return (
            (self.new_mass - self.old_mass) / self.old_mass if self.old_mass > 0.0 else float("nan")
        )


def _region(surface: str, partition: str) -> str:
    if surface == "skin" and "spar_cap" in partition:
        return "cap"
    return surface


def element_stacks(
    blade: Any,
    element_size: float,
    *,
    layers: BladeLayers | None = None,
    densities: Mapping[str, float] | None = None,
) -> ElementStacks:
    """Old and new stacks on the layered mesh of a kernel ``blade`` built from a windIO file.

    ``blade`` carries ``partition_stacks`` (the old stacks) and ``blade_layers`` (the
    new ones) as ``kernel_blade_from_windio`` gives it. ``densities`` maps material
    names to kg/m³; by default the windIO file's ``rho``.
    """
    layers = layers or blade.blade_layers
    old = blade.partition_stacks
    rho = (
        dict(densities)
        if densities is not None
        else {str(m["name"]): float(m.get("rho", 0.0) or 0.0) for m in layers.materials}
    )
    material_of = {str(layer["name"]): str(layer["material"]) for layer in layers.layers}
    known = set(material_of)
    mesh = layers.shell_mesh(blade, element_size)
    centroids = element_centroids(mesh)
    n = len(mesh.elements)
    out = {k: np.full(n, np.nan) for k in ("old_t", "new_t", "old_m", "new_m")}
    covered = np.zeros(n, dtype=bool)
    for i in range(n):
        surface, partition, z = str(mesh.surface[i]), str(mesh.partition[i]), float(centroids[i, 2])
        plies = tuple(old.plies(surface, partition, z))
        out["old_t"][i] = sum(float(p.thickness) for p in plies)
        out["old_m"][i] = sum(rho.get(str(p.material), 0.0) * float(p.thickness) for p in plies)
        keys = tuple(str(k) for k in mesh.layers[i])
        if keys and all(k in known for k in keys):
            ts = [float(t) for t in mesh.layer_thicknesses[i]]
            covered[i] = True
            out["new_t"][i] = sum(ts)
            out["new_m"][i] = sum(
                rho.get(material_of[k], 0.0) * t for k, t in zip(keys, ts, strict=True)
            )
    return ElementStacks(
        region=tuple(
            _region(str(s), str(p)) for s, p in zip(mesh.surface, mesh.partition, strict=True)
        ),
        partition=tuple(str(p) for p in mesh.partition),
        z=centroids[:, 2],
        area=element_areas(mesh),
        old_thickness=out["old_t"],
        new_thickness=out["new_t"],
        old_mass=out["old_m"],
        new_mass=out["new_m"],
        covered=covered,
    )


def compare_regions(stacks: ElementStacks) -> list[RegionComparison]:
    """Masses and worst changes per region (cap, skin, web, tip_closure) and for ``all``."""
    region = np.asarray(stacks.region)
    rows = []
    for name in (*dict.fromkeys(stacks.region), "all"):
        sel = np.ones(len(region), dtype=bool) if name == "all" else region == name
        cov = sel & stacks.covered
        a = stacks.area
        with np.errstate(divide="ignore", invalid="ignore"):
            dt = np.abs(stacks.new_thickness - stacks.old_thickness) / stacks.old_thickness
            dm = np.abs(stacks.new_mass - stacks.old_mass) / stacks.old_mass
        rows.append(
            RegionComparison(
                region=name,
                elements=int(sel.sum()),
                uncovered=int((sel & ~stacks.covered).sum()),
                area=float(a[sel].sum()),
                old_mass=float(np.sum(a[cov] * stacks.old_mass[cov])),
                new_mass=float(np.sum(a[cov] * stacks.new_mass[cov])),
                max_thickness_change=float(np.nanmax(dt[cov])) if cov.any() else float("nan"),
                max_mass_change=float(np.nanmax(dm[cov])) if cov.any() else float("nan"),
            )
        )
    return rows


__all__ = ["ElementStacks", "RegionComparison", "compare_regions", "element_stacks"]
