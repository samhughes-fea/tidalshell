"""The kernel shell mesh as tidalshell's production mesh (plan step T3).

Skin and web quads pass through. Rib and tip polygons are split by
:func:`tidalshell.export.polygons.split_polygons` (the deck writers' cell
split) before the mesh is a :class:`~tidalshell.mesh.shell.ShellMesh`. Each
partition's PCOMP is its real laminate stack (plan step T6): the layup book
for a parametric blade, the windIO layers on that partition otherwise. The
tip closure uses the skin laminate. A spar cap's stack is the skin base plus
the cap's own plies. Nodes stay on the skin mid-surface. The cap's mid-plane
offset is ``eccentricity / thickness``, written as Nastran PCOMP ``Z0``. Bond
and core are not shell walls and are not given elements.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from ..composite.materials import (
    CLT,
    IsotropicMaterial,
    LayupLibrary,
    NonStructuralMaterial,
    Ply,
)
from ..composite.properties import ElementProperties, MaterialCard, ShellProperty
from ..core.features import FeatureTable
from ..core.interfaces import PartitionedShellMesh
from ..core.types import FeatureClass, FloatArray, IntArray
from ..export.polygons import split_polygons
from ..mesh.shell import RIB_BRANCH, ShellMesh
from ..params import StructureParams
from .stacks import layup_name

_WEB = re.compile(r"shear_web_(\d+)$")


def _side(name: str) -> int:
    text = name.lower()
    if "suction" in text or text.endswith("_su"):
        return 1
    if "pressure" in text or text.endswith("_pr"):
        return 0
    return -1


def _layup_name(surface: str, partition: str, structure: StructureParams) -> str:
    return layup_name(surface, partition, structure)


def _skin_id(table: FeatureTable) -> int:
    """The feature named ``skin``, or the first skin-class wall (windIO names)."""
    try:
        return table.by_name("skin").id
    except KeyError:
        skins = [s for s in table if s.feature_class == FeatureClass.SKIN]
        if skins:
            return skins[0].id
        raise KeyError("skin") from None


def _feature_id(surface: str, partition: str, structure: StructureParams,
                table: FeatureTable) -> int:
    try:
        return table.by_name(partition).id
    except KeyError:
        pass
    if surface == "tip_closure":
        return _skin_id(table)
    if "spar_cap" in partition:
        side = "suction" if "suction" in partition else "pressure"
        for cap in structure.caps:
            if cap.side == side:
                try:
                    return table.by_name(cap.name).id
                except KeyError:
                    break
        return _skin_id(table)
    if surface == "web":
        match = _WEB.search(partition)
        if match and structure.webs:
            name = structure.webs[min(int(match.group(1)), len(structure.webs) - 1)].name
            try:
                return table.by_name(name).id
            except KeyError:
                pass
        webs = [s for s in table if s.feature_class == FeatureClass.WEB]
        if match and webs:
            return webs[min(int(match.group(1)), len(webs) - 1)].id
        return webs[0].id if webs else _skin_id(table)
    if surface == "rib":
        ribs = [s for s in table if s.feature_class == FeatureClass.RIB]
        return ribs[0].id if ribs else _skin_id(table)
    return _skin_id(table)


def _branch(surface: str) -> int:
    if surface == "web":
        return 1
    if surface == "rib":
        return RIB_BRANCH
    if surface == "tip_closure":
        return 2
    return 0


def mesh_from_kernel(part: PartitionedShellMesh, table: FeatureTable,
                     structure: StructureParams) -> tuple[ShellMesh, IntArray]:
    """``part`` as a ``ShellMesh`` plus the parent kernel element of each child."""
    nodes, quads, parent = split_polygons(part.nodes, part.elements)
    n = int(quads.shape[0])
    surface = [part.surface[int(p)] for p in parent]
    partition = [part.partition[int(p)] for p in parent]
    feature = np.array([_feature_id(s, name, structure, table)
                        for s, name in zip(surface, partition, strict=True)], dtype=np.int32)
    stations = np.asarray(part.stations, dtype=np.float64)
    xyz = nodes
    # child centroids, triangles without the repeated corner
    corners = xyz[np.where(quads < 0, quads[:, 2:3], quads)]
    tri = quads[:, 3] < 0
    cen = corners.mean(axis=1)
    cen[tri] = corners[tri, :3].mean(axis=1)
    z = cen[:, 2]
    if stations.size:
        lower = np.clip(np.searchsorted(stations, z, side="right") - 1, 0, stations.size - 1)
        nearest = np.argmin(np.abs(z[:, None] - stations[None, :]), axis=1)
        on = np.min(np.abs(z[:, None] - stations[None, :]), axis=1) <= 1e-8
        lower[on] = nearest[on]
    else:
        lower = np.zeros(n, dtype=np.int32)
    upper = np.array([_side(name) for name in partition], dtype=np.int8)
    root = (np.nonzero(np.abs(xyz[:, 2] - float(stations[0])) <= 1e-8)[0].astype(np.int32)
            if stations.size else np.zeros(0, dtype=np.int32))
    tags = {
        "skin_elements": np.nonzero(np.array([s == "skin" for s in surface]))[0].astype(np.int32),
        "web_elements": np.nonzero(np.array([s == "web" for s in surface]))[0].astype(np.int32),
        "rib_elements": np.nonzero(np.array([s == "rib" for s in surface]))[0].astype(np.int32),
        "tip_elements": np.nonzero(np.array([s == "tip_closure" for s in surface]))[0].astype(
            np.int32),
    }
    mesh = ShellMesh(
        xyz.astype(np.float64), quads.astype(np.int32), feature,
        np.array([_branch(s) for s in surface], dtype=np.int32),
        lower.astype(np.int32), upper,
        stations.astype(np.float64), root, (), tags)
    return mesh, parent


def _structural(library: LayupLibrary, stack: tuple[Ply, ...]) -> tuple[tuple[Ply, ...], float]:
    keep: list[Ply] = []
    mass = 0.0
    for ply in stack:
        material = library.material(ply.material)
        if isinstance(material, NonStructuralMaterial):
            mass += material.rho * ply.thickness
        else:
            keep.append(ply)
    return tuple(keep), mass


def element_stations(part: PartitionedShellMesh) -> FloatArray:
    """The station each element of ``part`` belongs to.

    ``part.owner`` where the mesh says so; otherwise the station nearest each
    element's centroid (the centroid itself on a mesh without stations).
    """
    if part.owner:
        return np.asarray(part.owner, dtype=np.float64)
    stations = np.asarray(part.stations, dtype=np.float64)
    centroid = np.array([float(np.mean(part.nodes[list(el), 2])) for el in part.elements])
    if not stations.size:
        return centroid
    return stations[np.argmin(np.abs(centroid[:, None] - stations[None, :]), axis=1)]


def properties_from_kernel(part: PartitionedShellMesh, mesh: ShellMesh, parent: IntArray,
                           library: LayupLibrary, table: FeatureTable,
                           structure: StructureParams, theta_deg: FloatArray,
                           ply_at: Callable[[str, str, float], tuple[Ply, ...]] | None = None,
                           *, element_plies: Callable[[int, float], tuple[Ply, ...]] | None = None,
                           ) -> ElementProperties:
    """One PCOMP (or PSHELL) per distinct stack.

    The plies are the element's laminate at the station that owns the element
    (``part.owner``), outer face first: ``element_plies(i, z)`` for element ``i`` of
    ``part`` (a windIO blade's layers, :meth:`BladeLayers.plies`), else the partition's
    from ``ply_at``, else the layup book. That is
    the station the eccentricity comes from, so a ply drop between stations does
    not split the stack from ``Z0``. A mesh without owners (the Gmsh comparison)
    takes the station nearest each element's centroid. Cap offset is
    ``eccentricity / thickness``: the nodes stay on the skin mid-surface and
    the cap's mid-plane lies inward.
    """
    clt = CLT(library)
    owner = element_stations(part)
    pid = np.zeros(mesh.n_elements, dtype=np.int32)
    thickness = np.zeros(mesh.n_elements)
    areal = np.zeros(mesh.n_elements)
    props: dict[tuple[int, tuple[Ply, ...], float, float], ShellProperty] = {}
    for e in range(mesh.n_elements):
        src = int(parent[e])
        surface = part.surface[src]
        partition = part.partition[src]
        z_stack = float(owner[src])
        if element_plies is not None:
            outer = element_plies(src, z_stack)
        elif ply_at is not None:
            outer = ply_at(surface, partition, z_stack)
        else:
            outer = library.layup(_layup_name(surface, partition, structure)).plies_at(z_stack)
        stack, nsm = _structural(library, tuple(reversed(tuple(outer))))
        if not stack:
            raise ValueError(f"{partition} has no structural plies at z={z_stack:.4f}")
        total = sum(p.thickness for p in stack)
        ecc = 0.0 if surface == "tip_closure" else float(part.eccentricity[src])
        offset = ecc / total if total > 0.0 and ecc > 0.0 else 0.0
        fid = int(mesh.feature[e])
        key = (fid, stack, nsm, round(offset, 12))
        prop = props.get(key)
        if prop is None:
            homo = len(stack) == 1 and isinstance(
                library.material(stack[0].material), IsotropicMaterial)
            spec = table[fid]
            prop = ShellProperty(len(props) + 1, spec.name, stack, homo, nsm, offset)
            props[key] = prop
        pid[e] = prop.pid
        lam = clt.laminate(stack)
        thickness[e] = lam.thickness
        areal[e] = lam.areal_mass + nsm
    used = sorted({p.material for prop in props.values() for p in prop.plies})
    mats = tuple(MaterialCard(i + 1, library.material(n)) for i, n in enumerate(used))
    return ElementProperties(pid, np.asarray(theta_deg, dtype=np.float64), thickness, areal,
                             tuple(sorted(props.values(), key=lambda p: p.pid)), mats)
