"""Ply-level strain and stress recovery from a shell solution (solver independent).

At each element centroid the mid-surface membrane strains and curvatures are recovered from
the nodal translations and rotations (bilinear quad, or linear triangle, shape-function
derivatives in the element's material frame), then ply strains follow from
``eps(zeta) = eps0 + zeta kappa`` at the bottom, middle and top of every ply, and ply
stresses from the ply's reduced stiffness in its own axes.

Conventions match the exported decks: the laminate x-axis is the element material axis
(:class:`~tidalshell.mesh.axes.MaterialAxes` ``x1``, which THETA encodes), ``zeta`` runs
along the element normal from the PCOMP reference ``Z0 = -t/2``, plies are listed bottom to
top, and Mindlin plate kinematics give ``u = u0 + zeta theta_y``, ``v = v0 - zeta theta_x``
in the element frame, so ``kappa = (d theta_y/dx, -d theta_x/dy, d theta_y/dy - d theta_x/dx)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..composite.materials import IsotropicMaterial, Material, Ply
from ..composite.properties import ElementProperties
from ..core.types import AnyArray, FloatArray, IntArray
from ..mesh.axes import MaterialAxes
from ..mesh.shell import ShellMesh

#: through-thickness sample points within each ply
POSITIONS = ("bottom", "mid", "top")


@dataclass(frozen=True)
class MidSurfaceStrains:
    """Per element, in the element material frame: eps0 = (ex, ey, gxy), kappa likewise."""

    eps0: FloatArray  # (E, 3)
    kappa: FloatArray  # (E, 3)


@dataclass(frozen=True)
class PlyResults:
    """One row per (element, ply, position): ply-axis strains and stresses."""

    element: AnyArray  # 0-based element index
    ply: AnyArray  # 0-based ply index, bottom first (PCOMP order)
    position: AnyArray  # index into POSITIONS
    zeta: FloatArray  # distance from the mid-surface along the element normal
    material: AnyArray  # index into ``material_names`` per row
    material_names: tuple[str, ...]
    strain: FloatArray  # (n, 3) eps1, eps2, gamma12
    stress: FloatArray  # (n, 3) sigma1, sigma2, tau12

    def select(self, mask: AnyArray) -> PlyResults:
        idx = np.nonzero(mask)[0]
        return PlyResults(self.element[idx], self.ply[idx], self.position[idx], self.zeta[idx],
                          self.material[idx], self.material_names, self.strain[idx],
                          self.stress[idx])


def nodal_displacements(table: object, n_nodes: int, index: int = 0) -> FloatArray:
    """(N, 6) basic-frame translations and rotations of mesh nodes 1..N from a pyNastran
    displacement table (time/mode ``index``); grids beyond the mesh (e.g. the hub) dropped."""
    nid = table.node_gridtype[:, 0]  # type: ignore[attr-defined]
    keep = nid <= n_nodes
    out = np.zeros((n_nodes, 6))
    out[nid[keep] - 1] = table.data[index][keep]  # type: ignore[attr-defined]
    return out


def _frames(axes: MaterialAxes) -> FloatArray:
    """(E, 3, 3) rows e1 (material axis), e2 = n x e1, n."""
    e1, n = axes.x1, axes.normal
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], axis=1)


def _shape_gradients(local: FloatArray, tri: AnyArray) -> FloatArray:
    """(E, 2, 4) d N_i / d(x, y) at the centroid for corner coordinates ``local`` (E, 4, 2).
    Triangles (4th corner repeated) use the linear triangle; their 4th weight is zero."""
    dxi = np.array([-1.0, 1.0, 1.0, -1.0]) / 4.0
    deta = np.array([-1.0, -1.0, 1.0, 1.0]) / 4.0
    dn = np.stack([np.broadcast_to(dxi, (len(local), 4)),
                   np.broadcast_to(deta, (len(local), 4))], axis=1)  # (E, 2, 4)
    if tri.any():
        t = np.zeros((int(tri.sum()), 2, 4))
        t[:, 0, :3] = [-1.0, 1.0, 0.0]
        t[:, 1, :3] = [-1.0, 0.0, 1.0]
        dn = dn.copy()
        dn[tri] = t
    jac = np.einsum("eak,ekb->eab", dn, local)  # (E, 2, 2): d(x, y)/d(xi, eta)
    return np.asarray(np.linalg.solve(jac, dn))


def midsurface_strains(mesh: ShellMesh, axes: MaterialAxes,
                       displacements: FloatArray) -> MidSurfaceStrains:
    """Centroid membrane strains and curvatures from nodal (N, 6) translations and rotations
    in the basic frame."""
    frame = _frames(axes)
    q = np.where(mesh.quads < 0, mesh.quads[:, 2:3], mesh.quads)
    corners = mesh.xyz[q]  # (E, 4, 3)
    rel = corners - corners.mean(axis=1, keepdims=True)
    local = np.einsum("eij,ekj->eki", frame[:, :2], rel)  # (E, 4, 2)
    grad = _shape_gradients(local, mesh.is_tri)
    u = np.einsum("eij,ekj->eki", frame, displacements[q, :3])  # (E, 4, 3) local translations
    r = np.einsum("eij,ekj->eki", frame, displacements[q, 3:])  # local rotations
    du = np.einsum("eak,ek->ea", grad, u[:, :, 0])  # (du/dx, du/dy)
    dv = np.einsum("eak,ek->ea", grad, u[:, :, 1])
    dtx = np.einsum("eak,ek->ea", grad, r[:, :, 0])
    dty = np.einsum("eak,ek->ea", grad, r[:, :, 1])
    eps0 = np.column_stack([du[:, 0], dv[:, 1], du[:, 1] + dv[:, 0]])
    kappa = np.column_stack([dty[:, 0], -dtx[:, 1], dty[:, 1] - dtx[:, 0]])
    return MidSurfaceStrains(eps0, kappa)


def _strain_to_ply(strain: FloatArray, angle_deg: float) -> FloatArray:
    """Engineering strains (ex, ey, gxy) in the laminate axes -> ply axes (rotated by angle)."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    t = np.array([[c * c, s * s, c * s],
                  [s * s, c * c, -c * s],
                  [-2 * c * s, 2 * c * s, c * c - s * s]])
    return np.asarray(strain @ t.T)


class PlyStressRecovery:
    """Ply strains and stresses for every element of a shell model."""

    def __init__(self, mesh: ShellMesh, properties: ElementProperties,
                 axes: MaterialAxes) -> None:
        self.mesh = mesh
        self.properties = properties
        self.axes = axes
        self.materials: dict[str, Material] = {c.material.name: c.material
                                               for c in properties.materials}

    def recover(self, displacements: FloatArray) -> PlyResults:
        mid = midsurface_strains(self.mesh, self.axes, displacements)
        rows: list[tuple[IntArray, int, int, float, str, FloatArray, FloatArray]] = []
        for prop in self.properties.properties:
            elems = np.nonzero(self.properties.element_pid == prop.pid)[0]
            if not len(elems):
                continue
            rows.extend(self._property_rows(prop.plies, elems, mid, prop.homogeneous,
                                            prop.offset))
        return self._stack(rows, tuple(self.materials))

    def _property_rows(self, plies: tuple[Ply, ...], elems: IntArray, mid: MidSurfaceStrains,
                       homogeneous: bool, offset: float = 0.0
                       ) -> list[tuple[IntArray, int, int, float, str, FloatArray, FloatArray]]:
        """Ply strains/stresses at the bottom, middle and top of every ply; heights measured
        from the element's reference (node) surface, which lies ``offset`` thicknesses
        above the laminate mid-plane (strains and curvatures are those of that surface)."""
        out = []
        h = sum(p.thickness for p in plies)
        z0 = -(0.5 + offset) * h
        eps0, kap = mid.eps0[elems], mid.kappa[elems]
        for k, ply in enumerate(plies):
            mat = self.materials[ply.material]
            q = mat.q_matrix()
            for j, frac in enumerate((0.0, 0.5, 1.0)):
                zeta = z0 + frac * ply.thickness
                lam = eps0 + zeta * kap
                angle = 0.0 if homogeneous or isinstance(mat, IsotropicMaterial) else ply.angle
                e12 = _strain_to_ply(lam, angle)
                out.append((elems, k, j, zeta, ply.material, e12, e12 @ q.T))
            z0 += ply.thickness
        return out

    @staticmethod
    def _stack(rows: list[tuple[IntArray, int, int, float, str, FloatArray, FloatArray]],
               names: tuple[str, ...]) -> PlyResults:
        if not rows:
            empty = np.zeros((0, 3))
            none = np.zeros(0, np.int64)
            return PlyResults(none, none, none, np.zeros(0), none, names, empty, empty)
        element = np.concatenate([r[0] for r in rows])
        n = [len(r[0]) for r in rows]
        return PlyResults(element,
                          np.repeat([r[1] for r in rows], n),
                          np.repeat([r[2] for r in rows], n),
                          np.repeat([r[3] for r in rows], n),
                          np.repeat([names.index(r[4]) for r in rows], n), names,
                          np.vstack([r[5] for r in rows]),
                          np.vstack([r[6] for r in rows]))
