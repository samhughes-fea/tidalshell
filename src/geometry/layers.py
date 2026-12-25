"""A windIO blade's layers as the kernel's layer extents, with plybook's book for their plies.

Laminate tool chain, step 7 (docs/boundaries.md, "How a run flows through the
tools"). The kernel places each windIO layer where the file puts it, as a layer
extent on the partitions its arc band covers (``layer_extents_from_windio``; web layers
cover their web whole). plybook names each layer's material and fibre angle
(``book_from_windio``). A shell mesh built with the extents as sub-partitions has
a station at each layer's span ends (and, with ``edges="lines"``, a line at every
band edge), and ``apply_layer_extents`` gives each element the keys
and thicknesses of the layers that cover it, innermost first, with the stack's
outer face on the outer mould line. Each element's laminate is then
``book.laminate(keys, thicknesses, z)`` at its centroid.

This sits beside the partition stacks (:mod:`.stacks`), which step each windIO
layer onto the whole partition that contains its band, until the comparison of
the two (``tidalshell.results.stack_comparison``) has been run on the reference
blades. plybook is imported only when a book is asked for.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np


#: How layer edges reach the mesh: as covered shares of the elements they cross, or as
#: mesh lines (see :meth:`BladeLayers.shell_mesh`).
EDGE_MODES = ("shares", "lines")
#: Shares until the kernel's partition mesher meshes every reference blade with a line at
#: each layer edge (kernel #277).
EDGES = "shares"


@dataclass(frozen=True)
class BladeLayers:
    """A blade's layers: kernel layer extents and the windIO tables they came from.

    ``extents`` are the kernel's ``LayerExtent`` objects, keyed by windIO layer name;
    ``skipped`` names the layers the kernel did not place (no thickness or arc
    window, or a web the section does not have). ``materials`` and ``layers`` are
    the file's tables, for the ply book. ``z_of_s`` maps the file's span grid to
    ``z`` (two columns).
    """

    extents: tuple[Any, ...]
    skipped: tuple[str, ...]
    materials: tuple[Mapping[str, Any], ...]
    layers: tuple[Mapping[str, Any], ...]
    z_of_s: Any = None

    def s_of_z(self, z: float) -> float:
        """The file's normalised span at ``z`` (metres)."""
        if self.z_of_s is None:
            return float(z)
        table = np.asarray(self.z_of_s, dtype=float)
        return float(np.interp(float(z), table[:, 1], table[:, 0]))

    def book(
        self, *, cards: Mapping[str, Any] | None = None, non_structural: Collection[str] = ()
    ) -> Any:
        """plybook's ``PlyBook``: one ply per windIO layer, named as the layer.

        ``cards`` replaces the material card of a windIO material by name;
        ``non_structural`` names materials or layers that add mass only.
        """
        from plybook import book_from_windio

        return book_from_windio(
            self.materials,
            self.layers,
            s_of_z=self.s_of_z,
            cards=cards,
            non_structural=non_structural,
        )

    def drop_stations(self, z0: float, z1: float) -> tuple[float, ...]:
        """Span positions strictly inside ``(z0, z1)`` where a layer starts or stops."""
        from implicit_geometry_kernel.structure import drop_stations

        return tuple(float(z) for z in drop_stations(self.extents, float(z0), float(z1)))

    def shell_mesh(self, blade: Any, element_size: float, *, edges: str = EDGES) -> Any:
        """The kernel's partition mesh of ``blade`` with the layers applied.

        Each element carries the keys and thicknesses of the layers that cover it
        (``layers``, ``layer_thicknesses``, innermost first) and the eccentricity that
        keeps its stack's outer face on the outer mould line. ``edges`` is how a
        layer's arc edges reach the mesh: ``"shares"`` (default) puts a station at
        each layer's span ends only, and an element that an edge crosses carries the
        layer's thickness times the share of its width the layer covers (the kernel's
        ``mesh_lines="span"``, decision 0031); ``"lines"`` puts a mesh line at every
        edge, which the kernel's partition mesher cannot yet do on every blade
        (kernel #277).
        """
        from implicit_geometry_kernel.mesh import apply_layer_extents, shell_mesh

        extents = self.extents_for(edges)
        mesh = shell_mesh(blade, h=float(element_size), method="partition", sub_partitions=extents)
        return apply_layer_extents(mesh, blade, extents)

    def extents_for(self, edges: str = EDGES) -> list[Any]:
        """The layer extents with their edges as ``edges`` asks (see :meth:`shell_mesh`)."""
        if edges not in EDGE_MODES:
            raise ValueError(f"edges must be one of {EDGE_MODES}, not {edges!r}")
        mode = {"shares": "span", "lines": "all"}[edges]
        return [replace(e, mesh_lines=mode) for e in self.extents]


def windio_blade_layers(
    doc: Mapping[str, Any], blade: Any, z_of_s: Any, arc_convention: str
) -> BladeLayers:
    """The layers of a windIO document placed on the kernel ``blade`` built from it."""
    from implicit_geometry_kernel.blade import layer_extents_from_windio

    structure = doc["components"]["blade"].get("structure") or {}
    extents, skipped = layer_extents_from_windio(doc, blade, arc_convention=arc_convention)
    return BladeLayers(
        extents=tuple(extents),
        skipped=tuple(str(s) for s in skipped),
        materials=tuple(doc.get("materials") or ()),
        layers=tuple(structure.get("layers") or ()),
        z_of_s=None if z_of_s is None else np.asarray(z_of_s, dtype=float),
    )


def element_centroids(mesh: Any) -> np.ndarray:
    """``(n, 3)`` centroid of each element of a shell mesh."""
    nodes = np.asarray(mesh.nodes, dtype=float)
    return np.array([nodes[list(conn)].mean(axis=0) for conn in mesh.elements])


def element_areas(mesh: Any) -> np.ndarray:
    """Area of each element of a shell mesh (planar polygon area of its corners)."""
    nodes = np.asarray(mesh.nodes, dtype=float)
    out = np.empty(len(mesh.elements))
    for i, conn in enumerate(mesh.elements):
        p = nodes[list(conn)[:4] if len(conn) == 8 else list(conn)]
        out[i] = 0.5 * float(np.linalg.norm(np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0)))
    return out


def layer_keys(mesh: Any, i: int) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Element ``i``'s layer keys and thicknesses, innermost first."""
    return tuple(str(k) for k in mesh.layers[i]), tuple(float(t) for t in mesh.layer_thicknesses[i])


def write_mesh_vtu(mesh: Any, path: str | Path, cell_data: Mapping[str, np.ndarray]) -> Path:
    """Write a kernel shell mesh with the caller's per-element fields (binary ``.vtu``)."""
    from implicit_geometry_kernel.mesh import write_vtu

    path = Path(path)
    write_vtu(mesh, path, cell_data=cell_data)
    return path


__all__ = [
    "EDGES",
    "EDGE_MODES",
    "BladeLayers",
    "element_areas",
    "element_centroids",
    "layer_keys",
    "windio_blade_layers",
    "write_mesh_vtu",
]
