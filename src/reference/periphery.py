"""Periphery-segment section properties: the preliminary-design convention of Bir & Migliore.

Blade design codes such as Bir & Migliore's (NREL/TP-500-31486, 2004) compute section
properties without a shell or cross-section FE model: the section periphery is cut into area
segments, each a stack of plies, and every ply contributes by its area, its position and its
material's axial modulus, density and shear modulus. Torsion rigidity is the polar moment
``GJ = sum G A r^2`` about the elastic centre (their Eq. 7), which ignores warping and
overestimates GJ of a closed thin-walled section ("the code would overestimate torsion
rigidity").

This integrator applies that convention to the same layup and geometry the shell model
uses (the arc-layered wall, the member laminates, the web lines of the structure DAG), so a
published table from such a code can be compared like-for-like, separately from the shell
model's own (Bredt multi-cell) section properties:

* walls: the OML is cut into segments; each segment's stack (outer face first) is laid
  inwards along the OML normal at the plies' true depths; a ply's area is its thickness
  times the segment length measured on the OML (``lengths="oml"``, the periphery
  convention) or at its own depth (``"true"``);
* webs: along the web's line between the walls' inner faces, plies offset across the web
  thickness about its centreline;
* ply moduli: off-axis axial modulus E_x(theta) and shear modulus G_xy(theta) of the ply
  material; non-structural plies add mass only.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..composite.materials import (
    IsotropicMaterial,
    LayupLibrary,
    NonStructuralMaterial,
    OrthotropicMaterial,
)
from ..core.types import FloatArray
from .arc import Loop


@dataclass(frozen=True)
class PeripheryProperties:
    z: float
    mass_per_length: float
    ea: float
    ei_flap: float  # about the chord-parallel axis through the elastic centre
    ei_edge: float  # about the chord-normal axis through the elastic centre
    gj_polar: float  # sum G A r^2 about the elastic centre (no warping)
    elastic_center: tuple[float, float]  # section frame (same as the section polygon)
    mass_center: tuple[float, float]
    chord_axis: tuple[float, float]  # unit vector trailing edge -> leading edge
    leading_edge: tuple[float, float]


def ply_moduli(material: object, angle_deg: float) -> tuple[float, float, float]:
    """(E_x, G_xy, rho) of a ply along its element axis at fibre angle ``angle_deg``."""
    if isinstance(material, NonStructuralMaterial):
        return 0.0, 0.0, material.rho
    if isinstance(material, IsotropicMaterial):
        return material.e, material.g, material.rho
    assert isinstance(material, OrthotropicMaterial)
    m = material
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    inv_e = c**4 / m.e1 + (1.0 / m.g12 - 2.0 * m.nu12 / m.e1) * c**2 * s**2 + s**4 / m.e2
    inv_g = (2.0 * (2.0 / m.e1 + 2.0 / m.e2 + 4.0 * m.nu12 / m.e1 - 1.0 / m.g12) * c**2 * s**2
             + (c**4 + s**4) / m.g12)
    return float(1.0 / inv_e), float(1.0 / inv_g), m.rho


class PeripheryIntegrator:
    """Periphery-segment properties of a reference-blade model (``BladeModel`` whose DAG
    carries an arc-layered wall laminate and member laminates)."""

    def __init__(self, model: Any, lengths: str = "oml", n_segments: int = 400,
                 n_web: int = 40) -> None:
        if lengths not in ("oml", "true"):
            raise ValueError(f"lengths must be 'oml' or 'true', got {lengths!r}")
        self.model = model
        self.geometry = model.blade
        self.wall = model.dag.laminate
        self.library: LayupLibrary = model.library
        self.lengths = lengths
        self.n_segments = n_segments
        self.n_web = n_web
        self.webs = [bf for bf in model.dag.branches
                     if bf.contribution.laminate is not None
                     and hasattr(bf.contribution.mid, "_line")]

    def section(self, z: float) -> PeripheryProperties:
        poly = np.asarray(self.geometry.section_polygon(z), dtype=np.float64)
        loop = Loop.of(poly)
        # OML segments (the loop, closed through the trailing edge)
        u = np.linspace(0.0, 1.0, self.n_segments + 1)
        pts = loop.point(u)
        mid = 0.5 * (pts[1:] + pts[:-1])
        d = np.diff(pts, axis=0)
        ds = np.linalg.norm(d, axis=1)
        normal = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(ds, 1e-300)[:, None]
        centroid = poly.mean(axis=0)
        normal *= np.where(np.sum(normal * (centroid - mid), axis=1) < 0.0, -1.0, 1.0)[:, None]
        stacks = self.wall.stacks(np.column_stack([mid, np.full(mid.shape[0], z)]))
        rows: list[tuple[FloatArray, float, float, float, float]] = []
        # curvature, for 'true' lengths: d(length)/d(depth) from the turning of the normal
        turn = np.zeros(mid.shape[0])
        if self.lengths == "true":
            ang = np.unwrap(np.arctan2(normal[:, 1], normal[:, 0]))
            dang = np.gradient(ang)
            turn = dang / np.maximum(ds, 1e-300)  # signed curvature of the OML [1/m]
        for k, stack in enumerate(stacks):
            depth = 0.0
            for ply in stack:
                t = ply.thickness
                dm = depth + 0.5 * t
                length = ds[k] * (1.0 - abs(turn[k]) * dm) if self.lengths == "true" else ds[k]
                mat = self.library.material(ply.material)
                rows.append((mid[k] + dm * normal[k], t * max(length, 0.0),
                             *ply_moduli(mat, ply.angle)))
                depth += t
        # webs between the walls' inner faces
        for bf in self.webs:
            c = bf.contribution
            if c.extent is not None and not (c.extent[0] - 1e-9 <= z <= c.extent[1] + 1e-9):
                continue
            p0, n_line = c.mid._line(z)
            direction = np.array([n_line[1], -n_line[0]])
            s_hits = self._line_hits(poly, np.asarray(p0), direction)
            if s_hits is None:
                continue
            a, b = (np.asarray(p0) + s * direction for s in s_hits)
            ta = float(self.wall.thickness(np.array([[*a, z]]))[0])
            tb = float(self.wall.thickness(np.array([[*b, z]]))[0])
            ua, ub = a + ta * direction, b - tb * direction  # inner faces (along the line)
            if np.dot(ub - ua, direction) <= 0.0:
                continue
            plies = c.laminate.stacks(np.array([[0.0, 0.0, z]]))[0]
            total = sum(p.thickness for p in plies)
            seg = np.linspace(0.0, 1.0, self.n_web + 1)
            wpts = ua[None, :] + seg[:, None] * (ub - ua)[None, :]
            wmid = 0.5 * (wpts[1:] + wpts[:-1])
            wds = np.linalg.norm(np.diff(wpts, axis=0), axis=1)
            offset = -0.5 * total
            for ply in plies:
                cm = offset + 0.5 * ply.thickness
                mat = self.library.material(ply.material)
                mods = ply_moduli(mat, ply.angle)
                for q, l_seg in zip(wmid, wds, strict=True):
                    rows.append((q + cm * np.asarray(n_line), ply.thickness * l_seg, *mods))
                offset += ply.thickness
        P = np.array([r[0] for r in rows])
        A = np.array([r[1] for r in rows])
        E = np.array([r[2] for r in rows])
        G = np.array([r[3] for r in rows])
        R = np.array([r[4] for r in rows])
        ea = float(np.sum(E * A))
        ec = (E * A) @ P / ea
        mass = float(np.sum(R * A))
        mc = (R * A) @ P / mass
        axis = loop.axis
        flap_dir = np.array([-axis[1], axis[0]])
        rel = P - ec
        y = rel @ flap_dir
        x = rel @ axis
        return PeripheryProperties(
            z, mass, ea, float(np.sum(E * A * y**2)), float(np.sum(E * A * x**2)),
            float(np.sum(G * A * np.sum(rel**2, axis=1))), (float(ec[0]), float(ec[1])),
            (float(mc[0]), float(mc[1])), (float(axis[0]), float(axis[1])),
            (float(loop.points[loop.le][0]), float(loop.points[loop.le][1])))

    @staticmethod
    def _line_hits(poly: FloatArray, p0: FloatArray, direction: FloatArray
                   ) -> tuple[float, float] | None:
        """Line parameters of the line's first and last crossings of the closed polygon."""
        q = np.vstack([poly, poly[:1]])
        hits = []
        for a, b in itertools.pairwise(q):
            e = b - a
            m = np.array([[direction[0], -e[0]], [direction[1], -e[1]]])
            det = np.linalg.det(m)
            if abs(det) < 1e-14:
                continue
            s, t = np.linalg.solve(m, a - p0)
            if 0.0 <= t <= 1.0:
                hits.append(float(s))
        if len(hits) < 2:
            return None
        return min(hits), max(hits)
