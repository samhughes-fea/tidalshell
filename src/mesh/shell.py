"""The shell mesh value object (implements the ``MeshSource`` protocol)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.types import AnyArray, FloatArray, IntArray

#: element_branch value for rib elements
RIB_BRANCH = -1

@dataclass(frozen=True)
class Tie:
    """RBE3 tie: dependent node index and independent node indices (0-based)."""

    dependent: int
    independent: tuple[int, ...]


@dataclass(frozen=True)
class ShellMesh:
    """Nodes (0-based indices internally, ids = index + 1) and CQUAD4 elements."""

    xyz: FloatArray  # (N, 3)
    quads: IntArray  # (E, 4) node indices
    feature: IntArray  # (E,) feature id
    branch: IntArray  # (E,) template branch index or RIB_BRANCH
    station: IntArray  # (E,) lower station index (rib: its station)
    upper: AnyArray  # (E,) int8: 1 suction-side loop, 0 pressure-side loop, -1 other
    stations: FloatArray  # (S,) station z
    root_nodes: IntArray
    ties: tuple[Tie, ...] = ()
    tags: dict[str, IntArray] = field(default_factory=dict)  # tag -> element indices

    # ------------------------------------------------------------------ MeshSource
    @property
    def node_ids(self) -> IntArray:
        return np.arange(1, self.xyz.shape[0] + 1, dtype=np.int32)

    @property
    def node_xyz(self) -> FloatArray:
        return self.xyz

    @property
    def element_ids(self) -> IntArray:
        return np.arange(1, self.quads.shape[0] + 1, dtype=np.int32)

    @property
    def element_nodes(self) -> IntArray:
        """Node ids per element; a triangle's 4th entry is 0."""
        return np.where(self.quads < 0, 0, self.quads + 1).astype(np.int32)

    # ------------------------------------------------------------------ geometry
    @property
    def n_nodes(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def n_elements(self) -> int:
        return int(self.quads.shape[0])

    @property
    def is_tri(self) -> AnyArray:
        """True for triangles (stored with a negative 4th node index)."""
        return np.asarray(self.quads[:, 3] < 0)

    def corners(self) -> FloatArray:
        """(E, 4, 3) corner coordinates; triangles repeat their third corner."""
        q = np.where(self.quads < 0, self.quads[:, 2:3], self.quads)
        return self.xyz[q]

    def centroids(self) -> FloatArray:
        c = self.corners()
        cen = c.mean(axis=1)
        tri = self.is_tri
        cen[tri] = c[tri, :3].mean(axis=1)
        return cen

    def normals(self) -> FloatArray:
        """Unit normals from the diagonal cross product (G3-G1) x (G4-G2) (also valid for
        triangles stored with a repeated third corner)."""
        c = self.corners()
        n = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]

    def areas(self) -> FloatArray:
        """Areas (half the diagonal cross-product magnitude; exact for planar quads and
        for triangles)."""
        c = self.corners()
        return 0.5 * np.linalg.norm(np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]), axis=1)

    def with_tags(self, tags: dict[str, IntArray]) -> ShellMesh:
        merged = {**self.tags, **tags}
        return ShellMesh(self.xyz, self.quads, self.feature, self.branch, self.station,
                         self.upper, self.stations, self.root_nodes, self.ties,
                         merged)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path, xyz=self.xyz, quads=self.quads, feature=self.feature, branch=self.branch,
            station=self.station, upper=self.upper, stations=self.stations,
            root_nodes=self.root_nodes,
            tie_dep=np.array([t.dependent for t in self.ties], dtype=np.int64),
            tie_ind=np.array([list(t.independent) for t in self.ties] or np.zeros((0, 3)),
                             dtype=np.int64),
            tag_names=np.array(list(self.tags), dtype=object),
            **{f"tag_{k}": v for k, v in self.tags.items()},
        )

    @staticmethod
    def load(path: str) -> ShellMesh:
        d = np.load(path, allow_pickle=True)
        ties = tuple(Tie(int(a), tuple(int(v) for v in b))
                     for a, b in zip(d["tie_dep"], d["tie_ind"], strict=True))
        tags = {str(k): d[f"tag_{k}"] for k in d["tag_names"]}
        return ShellMesh(d["xyz"], d["quads"], d["feature"], d["branch"], d["station"],
                         d["upper"], d["stations"], d["root_nodes"],
                         ties, tags)
