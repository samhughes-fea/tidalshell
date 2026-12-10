"""Abstract interfaces (ISP: small, role-specific; DIP: orchestrators depend on these only).

Concrete implementations live in ``kernel``, ``extract``, ``mesh``, ``export`` and ``aero``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .geometry import Bounds2D, Polyline
from .types import FieldSample, FloatArray, IntArray

#: A 2-D scalar field: (N, 2) points -> (N,) values.
ScalarField2D = Callable[[FloatArray], FloatArray]
#: A 3-D scalar field: (N, 3) points -> (N,) values.
ScalarField3D = Callable[[FloatArray], FloatArray]


# --------------------------------------------------------------------------- geometry
@runtime_checkable
class Evaluable3D(Protocol):
    """Anything evaluable on 3-D points."""

    def evaluate(self, points: FloatArray) -> FieldSample: ...


@runtime_checkable
class Evaluable2D(Protocol):
    """Anything evaluable on a constant-z section plane."""

    def evaluate_plane(self, xy: FloatArray, z: float) -> FieldSample: ...


# --------------------------------------------------------------------------- extraction
class CurveExtractor(ABC):
    """Extracts zero-level-set curves of a 2-D field."""

    @abstractmethod
    def extract(self, field: ScalarField2D, bounds: Bounds2D, resolution: float) -> list[Polyline]:
        """Return all zero-level-set polylines inside ``bounds`` (inside region on the left)."""


@dataclass(frozen=True, slots=True)
class SurfaceMesh:
    """A quad surface mesh (vertices and 4-node faces)."""

    vertices: FloatArray
    quads: IntArray


class SurfaceExtractor(ABC):
    """Extracts zero-level-set surfaces of a 3-D field."""

    @abstractmethod
    def extract(
        self, field: ScalarField3D, lower: FloatArray, upper: FloatArray, resolution: float
    ) -> SurfaceMesh:
        """Return a quad mesh of the zero level set inside the box ``[lower, upper]``."""


# --------------------------------------------------------------------------- external geometry
@dataclass(frozen=True, slots=True)
class PartitionedShellMesh:
    """A conforming shell mesh whose cells carry the wall partition they were cut from.

    ``elements[i]`` lists node indices into ``nodes`` (4 for a quad, 3 for a triangle,
    5 or more for a polygon). Normals (right-hand rule on that order) point out of the
    section on the skin, towards the trailing edge on webs and along +z on ribs and the
    tip closure.
    ``layers`` are the partition's wall labels (a capped skin lists the cap, then the
    skin) with ``layer_thicknesses`` in metres; ``eccentricity`` is how far the stack's
    mid-plane lies inside the reference surface (half the cap stack on capped skin).
    ``owner`` is the station each element's stack belongs to, where the source says
    so (empty: take the station nearest the element's centroid).
    """

    nodes: FloatArray
    elements: tuple[tuple[int, ...], ...]
    region: tuple[str, ...]
    surface: tuple[str, ...]
    partition: tuple[str, ...]
    thickness: FloatArray
    eccentricity: FloatArray
    layers: tuple[tuple[str, ...], ...]
    layer_thicknesses: tuple[tuple[float, ...], ...]
    stations: tuple[float, ...]
    owner: tuple[float, ...] = ()

    @property
    def name(self) -> tuple[str, ...]:
        """``region`` under the kernel's own name, so tools that take a kernel mesh
        take this one."""
        return self.region


class ShellGeometry(ABC):
    """A blade's geometry from an external geometry kernel: its span and its shell mesh."""

    @property
    @abstractmethod
    def span(self) -> tuple[float, float]:
        """Root and tip ``z`` (m)."""

    @abstractmethod
    def shell_mesh(self, *, element_size: float | None = None,
                   n_span: int | None = None) -> PartitionedShellMesh:
        """The kernel's own shell mesh, at a target element edge (m) or a station count."""


# --------------------------------------------------------------------------- mesh / properties
class MeshSource(Protocol):
    """Geometry/topology of a shell mesh (no properties)."""

    @property
    def node_ids(self) -> IntArray: ...

    @property
    def node_xyz(self) -> FloatArray: ...

    @property
    def element_ids(self) -> IntArray: ...

    @property
    def element_nodes(self) -> IntArray: ...


class PropertySource(Protocol):
    """Per-element property assignment, swappable without touching the mesh."""

    @property
    def element_pid(self) -> IntArray: ...

    @property
    def element_theta(self) -> FloatArray: ...


# --------------------------------------------------------------------------- loads
@dataclass(frozen=True, slots=True)
class Subcase:
    """One static subcase referencing a LOAD/GRAV/RFORCE set id."""

    id: int
    label: str
    load_set: int


class LoadCaseSource(ABC):
    """Anything that contributes load cards and subcases to a deck."""

    @abstractmethod
    def subcases(self) -> Sequence[Subcase]:
        """Subcases this source defines."""

    @abstractmethod
    def bulk_lines(self) -> Sequence[str]:
        """Bulk-data lines (already formatted)."""


# --------------------------------------------------------------------------- aero
class PolarProvider(ABC):
    """Section lift/drag coefficients as a function of angle of attack and radius."""

    @abstractmethod
    def coefficients(self, alpha: FloatArray, r: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``(cl, cd)`` for angles of attack ``alpha`` [rad] at radii ``r`` [m]."""

    def pitching_moment(self, alpha: FloatArray, r: FloatArray) -> FloatArray:
        """Nose-up ``Cm``. Zeros mean the polar has no moment coefficient."""
        del r
        return np.zeros(np.asarray(alpha).shape, dtype=np.float64)
