"""Local material axes and the CQUAD4 THETA angle.

The material x1 axis is a reference direction projected onto each element: the sweep
direction (span ``+z``) for wall, web and stringer elements, and the section's chord for the
transverse members (ribs and the tip closure), which lie in a plane of constant ``z`` where
``+z`` projects to nothing. On a kernel blade that chord is the kernel's twisted chord
(``implicit_geometry_kernel.mesh.shell.frames.chord_directions``, kernel decision 0026),
injected as ``chord``; without one it is the sweep path's section x-axis. THETA
is the angle from the element's G1->G2 edge (projected) to x1, positive about the element
normal — the convention Nastran uses for CQUAD4 material orientation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..blade.planform import BladePlanform
from ..core.features import FeatureTable
from ..core.paths import section_x_axis
from ..core.types import FeatureClass, FloatArray
from .shell import ShellMesh

#: ``z`` (N,) -> unit in-plane chord directions (N, 3) of the sections at those ``z``.
ChordDirections = Callable[[FloatArray], FloatArray]

#: ShellMesh tags of the transverse members besides RIB features (the kernel's tip closure
#: carries the skin feature, since it takes the skin laminate).
TRANSVERSE_TAGS = ("rib_elements", "tip_elements")


@dataclass(frozen=True)
class MaterialAxes:
    x1: FloatArray  # (E, 3) unit material axis in the element plane
    normal: FloatArray  # (E, 3)
    theta_deg: FloatArray  # (E,)


class MaterialAxisCalculator:
    """Computes per-element material axes and THETA."""

    def __init__(self, geometry: BladePlanform, table: FeatureTable,
                 chord: ChordDirections | None = None) -> None:
        self.geometry = geometry
        self.table = table
        self.chord = chord

    def transverse(self, mesh: ShellMesh) -> np.ndarray:
        """Elements whose 0 deg runs along the chord: RIB features and tagged ribs and tip."""
        rib_ids = [s.id for s in self.table if s.feature_class == FeatureClass.RIB]
        out = np.isin(mesh.feature, rib_ids)
        for tag in TRANSVERSE_TAGS:
            out[np.asarray(mesh.tags.get(tag, ()), dtype=np.int64)] = True
        return out

    def reference_directions(self, mesh: ShellMesh) -> FloatArray:
        ref = np.tile([0.0, 0.0, 1.0], (mesh.n_elements, 1))
        cross = self.transverse(mesh)
        if cross.any():
            z = mesh.centroids()[cross, 2]
            ref[cross] = (self.chord(z) if self.chord is not None
                          else section_x_axis(self.geometry.path(), z))
        return ref

    def compute(self, mesh: ShellMesh) -> MaterialAxes:
        c = mesh.corners()
        n = mesh.normals()
        ref = self.reference_directions(mesh)
        x1 = ref - np.einsum("ij,ij->i", ref, n)[:, None] * n
        x1 /= np.maximum(np.linalg.norm(x1, axis=1), 1e-300)[:, None]
        e = c[:, 1] - c[:, 0]
        e = e - np.einsum("ij,ij->i", e, n)[:, None] * n
        e /= np.maximum(np.linalg.norm(e, axis=1), 1e-300)[:, None]
        sin = np.einsum("ij,ij->i", np.cross(e, x1), n)
        cos = np.einsum("ij,ij->i", e, x1)
        return MaterialAxes(x1, n, np.degrees(np.arctan2(sin, cos)))
