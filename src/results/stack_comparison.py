"""Old and new laminate stacks of a windIO blade, element by element (laminate tool chain, step 7).

The partition stacks (``geometry.stacks.WindioStacks``) step each windIO layer onto
every partition that contains its arc band, at the partition's own run. The blade
layers (``geometry.layers.BladeLayers``) place each layer where the file puts it, as
the kernel's layer extents, on a mesh with a line at every layer edge. This module
gives both stacks on that one mesh, at each element's centroid, so the switch from
the first to the second can be judged per region before the PCOMPs move.

Nothing here is written to the repository: run it on a blade at run time
(``scripts/compare_stacks.py``) and keep the data with the run. ``write_vtu`` stores the
mesh fields (one value per element, for ParaView or any VTK reader) and ``write_npz``
stores everything, mesh fields, each element's plies in both stacks and the region
table, so one run gives all the data and how to look at it can be chosen later.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry.layers import EDGES, BladeLayers, element_areas, element_centroids, write_mesh_vtu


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
    mesh: Any = None
    old_plies: tuple[tuple[Any, ...], ...] = ()
    new_layers: tuple[tuple[tuple[str, str, float], ...], ...] = ()


REGIONS = ("cap", "skin", "web", "tip_closure")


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
    edges: str = EDGES,
) -> ElementStacks:
    """Old and new stacks on the layered mesh of a kernel ``blade`` built from a windIO file.

    ``blade`` carries ``partition_stacks`` (the old stacks) and ``blade_layers`` (the
    new ones) as ``kernel_blade_from_windio`` gives it. ``densities`` maps material
    names to kg/m³; by default the windIO file's ``rho``. ``edges`` is how layer edges
    reach the mesh (:meth:`BladeLayers.shell_mesh`).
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
    mesh = layers.shell_mesh(blade, element_size, edges=edges)
    centroids = element_centroids(mesh)
    n = len(mesh.elements)
    out = {k: np.full(n, np.nan) for k in ("old_t", "new_t", "old_m", "new_m")}
    covered = np.zeros(n, dtype=bool)
    old_plies: list[tuple[Any, ...]] = []
    new_layers: list[tuple[tuple[str, str, float], ...]] = []
    for i in range(n):
        surface, partition, z = str(mesh.surface[i]), str(mesh.partition[i]), float(centroids[i, 2])
        plies = tuple(old.plies(surface, partition, z))
        old_plies.append(plies)
        out["old_t"][i] = sum(float(p.thickness) for p in plies)
        out["old_m"][i] = sum(rho.get(str(p.material), 0.0) * float(p.thickness) for p in plies)
        keys = tuple(str(k) for k in mesh.layers[i])
        new_layers.append(
            tuple(
                (k, material_of.get(k, ""), float(t))
                for k, t in zip(keys, mesh.layer_thicknesses[i], strict=True)
            )
        )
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
        mesh=mesh,
        old_plies=tuple(old_plies),
        new_layers=tuple(new_layers),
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


def _region_codes(stacks: ElementStacks) -> np.ndarray:
    names = (*REGIONS, *sorted(set(stacks.region) - set(REGIONS)))
    return np.asarray([names.index(r) for r in stacks.region], dtype=np.int64)


def _relative(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(old > 0.0, (new - old) / old, np.nan)


def _mesh_fields(stacks: ElementStacks) -> dict[str, np.ndarray]:
    return {
        "region": _region_codes(stacks),
        "z": np.asarray(stacks.z, float),
        "area": np.asarray(stacks.area, float),
        "old_thickness": stacks.old_thickness,
        "new_thickness": stacks.new_thickness,
        "thickness_change": _relative(stacks.new_thickness, stacks.old_thickness),
        "old_areal_mass": stacks.old_mass,
        "new_areal_mass": stacks.new_mass,
        "areal_mass_change": _relative(stacks.new_mass, stacks.old_mass),
        "covered": np.asarray(stacks.covered, bool),
        "old_ply_count": np.asarray([len(p) for p in stacks.old_plies], np.int64),
        "new_layer_count": np.asarray([len(p) for p in stacks.new_layers], np.int64),
    }


def write_vtu(stacks: ElementStacks, path: str | Path) -> Path:
    """Write the layered mesh with both stacks as cell fields (binary ``.vtu``).

    Fields: ``region`` (codes in ``REGIONS`` order), ``z``, ``area``, ``old_``/``new_``
    ``thickness`` and ``areal_mass``, their relative changes, ``covered`` and the ply
    counts, beside the kernel's own ``thickness``, ``eccentricity``, ``surface`` and
    ``partition``.
    """
    if stacks.mesh is None:
        raise ValueError("these stacks carry no mesh; make them with element_stacks()")
    return write_mesh_vtu(stacks.mesh, path, _mesh_fields(stacks))


def _ragged(rows: Sequence[Sequence[Any]]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)


def write_npz(
    stacks: ElementStacks,
    path: str | Path,
    *,
    regions: Sequence[RegionComparison] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write every number of the comparison to one compressed ``.npz`` (no pickled objects).

    Mesh: ``nodes``, ``element_offsets``/``element_nodes``, ``surface``, ``partition``
    and the kernel's ``mesh_thickness``/``mesh_eccentricity``. Per element: the fields
    of :func:`write_vtu` (``region_names`` gives the codes). Plies, flat with offsets:
    ``old_ply_*`` (material, thickness, angle) and ``new_layer_*`` (key, material,
    thickness), element ``i`` owning ``[offsets[i], offsets[i + 1])``. Regions:
    ``region_table_*`` columns as :func:`compare_regions` gives them. ``meta`` entries are
    stored as ``meta_<name>`` string or number arrays.
    """
    if stacks.mesh is None:
        raise ValueError("these stacks carry no mesh; make them with element_stacks()")
    mesh = stacks.mesh
    rows = list(regions) if regions is not None else compare_regions(stacks)
    old_flat = [p for plies in stacks.old_plies for p in plies]
    new_flat = [p for layers in stacks.new_layers for p in layers]
    arrays: dict[str, np.ndarray] = {
        "nodes": np.asarray(mesh.nodes, float),
        "element_offsets": _ragged(mesh.elements),
        "element_nodes": np.asarray([i for e in mesh.elements for i in e], np.int64),
        "surface": np.asarray([str(v) for v in mesh.surface], dtype=str),
        "partition": np.asarray(stacks.partition, dtype=str),
        "mesh_thickness": np.asarray(mesh.thickness, float),
        "mesh_eccentricity": np.asarray(mesh.eccentricity, float),
        "region_names": np.asarray(
            (*REGIONS, *sorted(set(stacks.region) - set(REGIONS))), dtype=str
        ),
        **_mesh_fields(stacks),
        "old_ply_offsets": _ragged(stacks.old_plies),
        "old_ply_material": np.asarray([str(p.material) for p in old_flat], dtype=str),
        "old_ply_thickness": np.asarray([float(p.thickness) for p in old_flat], float),
        "old_ply_angle": np.asarray([float(getattr(p, "angle", np.nan)) for p in old_flat], float),
        "new_layer_offsets": _ragged(stacks.new_layers),
        "new_layer_key": np.asarray([k for k, _, _ in new_flat], dtype=str),
        "new_layer_material": np.asarray([m for _, m, _ in new_flat], dtype=str),
        "new_layer_thickness": np.asarray([t for _, _, t in new_flat], float),
        "region_table_region": np.asarray([r.region for r in rows], dtype=str),
        "region_table_elements": np.asarray([r.elements for r in rows], np.int64),
        "region_table_uncovered": np.asarray([r.uncovered for r in rows], np.int64),
        "region_table_area": np.asarray([r.area for r in rows], float),
        "region_table_old_mass": np.asarray([r.old_mass for r in rows], float),
        "region_table_new_mass": np.asarray([r.new_mass for r in rows], float),
        "region_table_mass_change": np.asarray([r.mass_change for r in rows], float),
        "region_table_max_thickness_change": np.asarray(
            [r.max_thickness_change for r in rows], float
        ),
        "region_table_max_mass_change": np.asarray([r.max_mass_change for r in rows], float),
    }
    for name, value in (meta or {}).items():
        arrays[f"meta_{name}"] = np.asarray(value)
    path = Path(path)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
    return path


__all__ = [
    "REGIONS",
    "ElementStacks",
    "RegionComparison",
    "compare_regions",
    "element_stacks",
    "write_npz",
    "write_vtu",
]
