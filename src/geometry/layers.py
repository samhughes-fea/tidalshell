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

The ply book sets every layer's thickness (plybook decision 0005): a layer whose windIO
material gives a ply thickness (``ply_t``) has the nearest whole number of plies at each
station, and each change of the count is a step (:attr:`BladeLayers.whole_plies`). A layer
with no ply thickness keeps the file's.

These are a windIO blade's PCOMPs: :meth:`BladeLayers.plies` turns an element's keys
and thicknesses into the plies the deck writer takes. They replaced the partition
stacks, which stepped each windIO layer onto the whole partition that contains its
band. plybook is imported only when a book is asked for.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..composite.materials import Ply

#: How layer edges reach the mesh: as covered shares of the elements they cross, or as
#: mesh lines (see :meth:`BladeLayers.shell_mesh`).
EDGE_MODES = ("shares", "lines")
#: Shares until the kernel's partition mesher meshes every reference blade with a line at
#: each layer edge (kernel #277).
EDGES = "shares"


@dataclass(frozen=True)
class BladeLayers:
    """A blade's layers: kernel layer extents and the windIO tables they came from.

    ``extents`` are the kernel's ``LayerExtent`` objects at the file's thickness, keyed by
    windIO layer name; meshes, walls and drop stations use :attr:`whole_plies` of them.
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
        ``non_structural`` names materials or layers that add mass only. A layer's
        material that is admissible in plane stress but not in 3D takes its
        :func:`plane_stress_cards` card. One with no modulus (a gelcoat, say) adds mass
        only: its card has a placeholder modulus of 1 Pa.
        """
        from plybook import book_from_windio

        given = dict(cards or {})
        used = {str(layer["material"]) for layer in self.layers} - set(given)
        listed = [m for m in self.materials if str(m["name"]) in used]
        mass_only = [m for m in listed if "E" not in m]
        given = {**plane_stress_cards([m for m in listed if "E" in m]),
                 **{str(m["name"]): _mass_only_card(m) for m in mass_only}, **given}
        return book_from_windio(
            self.materials,
            self.layers,
            s_of_z=self.s_of_z,
            cards=given,
            non_structural={*non_structural, *(str(m["name"]) for m in mass_only)},
        )

    @cached_property
    def whole_plies(self) -> Any:
        """plybook's ``WholePlies``: ``extents`` at the thickness the ply book sets, and per
        layer how far that is from the file's (``report``).

        One extent per layer, not per ply: a mesh station at every drop of a cap of a
        hundred plies would set the mesh size.
        """
        from plybook import whole_ply_extents

        return whole_ply_extents(self.extents, self.book(), per_ply=False)

    def covers(self, keys: tuple[str, ...]) -> bool:
        """True when ``keys`` (an element's, as the mesh carries them) are all windIO layers:
        the kernel keeps its own wall labels on an element no layer extent covers."""
        names = {str(layer["name"]) for layer in self.layers}
        return bool(keys) and all(str(k) in names for k in keys)

    def plies(
        self, keys: tuple[str, ...], thicknesses: tuple[float, ...], z: float, book: Any
    ) -> tuple[Ply, ...]:
        """One element's plies, outer face first, as tidalshell's PCOMP writer takes them.

        ``keys`` and ``thicknesses`` are the element's layers as the kernel gives them
        (innermost first); each ply takes its windIO layer's material and the fibre
        angle ``book`` (:meth:`book`) gives the layer at ``z``.
        """
        material = {str(layer["name"]): str(layer["material"]) for layer in self.layers}
        return tuple(
            Ply(material[k], float(t), float(book[k].angle_at(float(z))))
            for k, t in reversed(tuple(zip(keys, thicknesses, strict=True)))
            if float(t) > 0.0
        )

    def segment_layers(self, blade: Any) -> Callable[[Any], Any]:
        """``layers(cut)``: the layers on each mid-surface segment of ``cut``
        (``blade.section_at(z)``), as the kernel's section jet assigns them.

        The section model's ``segment_laminates`` and 1d-fem's ``blade_beam_job``
        (``layers_for``) take the result.
        """
        from implicit_geometry_kernel.blade import BladeField, probe, reference_axis

        field = BladeField(blade, refine=False)
        axis, extents = reference_axis(blade), self.extents_for()

        def layers(cut: Any) -> Any:
            s = float(np.ravel(axis.arc_length([float(cut.z)]))[0])
            return probe(field, s).layer_assignment(extents)

        return layers

    def element_plies(self, part: Any, blade: Any, book: Any = None
                      ) -> Callable[[int, float], tuple[Ply, ...]]:
        """``plies(i, z)``: element ``i`` of the shell mesh ``part`` (outer face first), for
        ``properties_from_kernel(element_plies=...)``.

        A skin or web element takes its layers (:meth:`plies`); the tip closure takes
        :meth:`closure_plies`. An element no layer covers raises ``ValueError``.
        """
        book = self.book() if book is None else book
        closures: dict[float, tuple[Ply, ...]] = {}

        def plies(i: int, z: float) -> tuple[Ply, ...]:
            if str(part.surface[i]) == "tip_closure":
                key = round(float(z), 9)
                if key not in closures:
                    closures[key] = self.closure_plies(blade, float(z), book)
                return closures[key]
            keys = tuple(str(k) for k in part.layers[i])
            if not self.covers(keys):
                raise ValueError(f"{part.surface[i]} element {i} ({part.partition[i]}) at "
                                 f"z = {float(z):.4f} m has no windIO layer")
            return self.plies(keys, tuple(float(t) for t in part.layer_thicknesses[i]),
                              float(z), book)

        return plies

    def closure_plies(self, blade: Any, z: float, book: Any) -> tuple[Ply, ...]:
        """The tip closure's plies at ``z``, outer face first: the layers on every loop
        partition of the section there, at each of a few points along it.

        windIO gives the closure no layers of its own; it takes the skin that covers the
        whole loop, as the kernel's ``skin_id="whole_loop"`` gauge does.
        """
        from implicit_geometry_kernel.blade import point_layers

        cut = blade.section_at(float(z))
        extents = self.extents_for()
        common: dict[str, float] | None = None
        for run in cut.shell_graph().loop:
            at = point_layers(cut, blade, extents, str(run.name), [0.25, 0.5, 0.75])
            for keys, ts in zip(at.layers, at.layer_thicknesses, strict=True):
                here = dict(zip(keys, ts, strict=True))
                common = here if common is None else {
                    k: t for k, t in common.items() if k in here}
        if not common:
            return ()
        keys = tuple(common)
        return self.plies(keys, tuple(common[k] for k in keys), float(z), book)

    def drop_stations(self, z0: float, z1: float) -> tuple[float, ...]:
        """Span positions strictly inside ``(z0, z1)`` where a layer starts or stops."""
        from implicit_geometry_kernel.structure import drop_stations

        extents = self.whole_plies.extents
        return tuple(float(z) for z in drop_stations(extents, float(z0), float(z1)))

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
        """The layers in whole plies with their edges as ``edges`` asks (see :meth:`shell_mesh`)."""
        if edges not in EDGE_MODES:
            raise ValueError(f"edges must be one of {EDGE_MODES}, not {edges!r}")
        mode = {"shares": "span", "lines": "all"}[edges]
        return [replace(e, mesh_lines=mode) for e in self.whole_plies.extents]


def _mass_only_card(material: Mapping[str, Any]) -> Any:
    """The card of a windIO material with no modulus: its density, and 1 Pa for stiffness,
    since a laminate takes no ply of zero stiffness."""
    from laminate_constitutive_model.laminate_materials import MaterialCard
    from laminate_constitutive_model.laminate_materials_3d import ElasticProperties3D

    return MaterialCard(str(material["name"]), ElasticProperties3D.isotropic(1.0, 0.3), None,
                        density=float(material["rho"]))


def plane_stress_cards(materials: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Cards of the windIO ``materials`` that plybook refuses because they are not admissible in 3D.

    Shells and thin walls use a ply's plane-stress constants and its transverse shear moduli
    only. Some files give Poisson's ratios that are fine for those but not for a 3D solid
    (0.5 for a coating, large through-thickness ratios for a fabric). Such a card keeps
    every constant the models read and takes zero for the two through-thickness ratios. A
    transverse shear modulus of zero (a file's way to leave it out) takes the in-plane one, as
    the shell solver's cards do.
    A material that is not admissible in plane stress either is still refused, and so is one
    with no modulus.
    """
    from laminate_constitutive_model.laminate_materials import MaterialCard
    from laminate_constitutive_model.laminate_materials_3d import ElasticProperties3D
    from plybook.windio import material_card

    def values(entry: Any) -> list[float]:
        return [float(v) for v in np.atleast_1d(entry)]

    cards: dict[str, Any] = {}
    for m in materials:
        try:
            material_card(m)
        except ValueError:
            if "E" not in m or "nu" not in m or "rho" not in m:
                raise
            e, nu = values(m["E"]), values(m["nu"])
            if len(e) == 3:
                g12, *transverse = values(m["G"])
                g13, g23 = (g if g > 0.0 else g12 for g in transverse)
            else:
                e = e[:1] * 3
                g12 = g13 = g23 = values(m["G"])[0] if "G" in m else e[0] / (2 * (1 + nu[0]))
            elastic = ElasticProperties3D(*e, nu[0], 0.0, 0.0, g12, g23, g13)
            cards[str(m["name"])] = MaterialCard(str(m["name"]), elastic, None,
                                                 density=float(m["rho"]))
    return cards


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
    "plane_stress_cards",
    "windio_blade_layers",
    "write_mesh_vtu",
]
