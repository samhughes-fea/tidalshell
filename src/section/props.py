"""Thin-walled composite section properties and blade axes from the mid-surface network.

Each wall branch carries CLT-equivalent membrane moduli (E_x along the span, G_xy) and
thickness, per segment: wall branches take the ply stack of the wall laminate's ply
footprints at each segment (staggered cap edges), other branches their layup. Bending
stiffnesses integrate ``E t`` along the mid-curves (exact for straight segments); torsion
uses multi-cell Bredt–Batho shear flows on the closed cells, plus the open-branch
Saint-Venant term ``G t^3 L / 3``.

Section centres (all in the section-local frame: origin on the pitch axis, x along the chord
towards the TE, y towards the suction side):

* **elastic (tension) centre** — modulus-weighted centroid; the neutral axis passes through
  it for pure bending;
* **shear centre** — point where a transverse shear produces no twist. Solved on the branch
  graph: one wall per cell is cut (leaving a tree), modulus-weighted open-section shear flows
  are accumulated from the free ends, each cell is closed by a constant flow giving zero
  twist, and the moment balance locates the resultant. The spanwise locus is the
  **elastic axis**;
* **mass centre**, **geometric centre** (OML area centroid);
* **buoyancy centre** — sealed cavity (the whole OML area displaces water) or flooded
  cavity (only the laminate displaces water);
* **hydrodynamic centre** — quarter chord (attached-flow aerodynamic centre);
* **added-mass centre** — mid-chord (2-D thin-plate potential flow, heave added mass
  ``rho pi c^2 / 4``);

plus the mass moment of inertia about the shear centre and its radius of gyration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..blade.airfoil import BladeGeometry
from ..core.geometry import polygon_area
from ..core.types import FloatArray


@dataclass(frozen=True)
class WallBranch:
    """A mid-curve with its laminate; each property is a scalar or one value per segment."""

    points: FloatArray  # (n, 2) mid-curve in the section frame
    e: float | FloatArray  # effective axial modulus
    g: float | FloatArray  # effective shear modulus
    t: float | FloatArray  # thickness
    rho: float | FloatArray  # density

    def per_segment(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        n = self.points.shape[0] - 1
        return tuple(np.broadcast_to(np.asarray(v, dtype=np.float64), (n,))  # type: ignore[return-value]
                     for v in (self.e, self.g, self.t, self.rho))


Point = tuple[float, float]


@dataclass(frozen=True)
class SectionProperties:
    z: float
    ea: float
    ei_flap: float  # about the chord-parallel axis through the elastic centre
    ei_edge: float  # about the chord-normal axis
    ei_1: float  # principal maximum
    ei_2: float  # principal minimum
    principal_angle_deg: float
    gj: float
    mass_per_length: float
    elastic_center: Point
    shear_center: Point
    mass_center: Point
    laminate_area: float  # material cross-section area (sum t ds)
    laminate_center: Point  # material-area centroid (flooded buoyancy centre)
    mass_moment_sc: float  # mass moment of inertia per length about the shear centre
    radius_of_gyration_sc: float
    # geometry-dependent (filled by SectionPropertyCalculator; NaN from the bare integrator)
    chord: float = float("nan")
    pitch_axis_fraction: float = float("nan")
    geometric_center: Point = (float("nan"), float("nan"))
    enclosed_area: float = float("nan")
    hydrodynamic_center: Point = (float("nan"), float("nan"))
    added_mass_center: Point = (float("nan"), float("nan"))
    added_mass_per_length: float = float("nan")
    buoyancy_center_sealed: Point = (float("nan"), float("nan"))
    buoyancy_center_flooded: Point = (float("nan"), float("nan"))
    buoyancy_per_length_sealed: float = float("nan")  # N/m
    buoyancy_per_length_flooded: float = float("nan")  # N/m


def thin_wall_properties(branches: Sequence[WallBranch],
                         cells: Sequence[Sequence[tuple[int, bool]]], z: float = 0.0,
                         ends: Sequence[tuple[object, object]] | None = None
                         ) -> SectionProperties:
    """Section properties of a thin-walled multi-cell section.

    ``cells`` lists each closed cell as oriented branch sides ``(index, reversed)``;
    branches not used by any cell are open (Saint-Venant torsion only). ``ends`` gives the
    connectivity labels of each branch's end points (default: coincident end points).
    """
    ea = 0.0
    sx = sy = 0.0
    mass = 0.0
    segs = []
    for br in branches:
        d = np.diff(br.points, axis=0)
        length = np.linalg.norm(d, axis=1)
        mid = 0.5 * (br.points[1:] + br.points[:-1])
        e, g, t, rho = br.per_segment()
        segs.append((_Seg(e, g, t, rho), d, length, mid))
        ea += (e * t * length).sum()
        sx += (e * t * length * mid[:, 0]).sum()
        sy += (e * t * length * mid[:, 1]).sum()
        mass += (rho * t * length).sum()
    xc, yc = sx / ea, sy / ea
    ixx = iyy = ixy = 0.0
    for b, d, length, mid in segs:
        x, y = mid[:, 0] - xc, mid[:, 1] - yc
        k = b.e * b.t * length
        ixx += (k * (y**2 + d[:, 1] ** 2 / 12.0)).sum()
        iyy += (k * (x**2 + d[:, 0] ** 2 / 12.0)).sum()
        ixy += (k * (x * y + d[:, 0] * d[:, 1] / 12.0)).sum()
    avg = 0.5 * (ixx + iyy)
    rad = np.hypot(0.5 * (ixx - iyy), ixy)
    angle = 0.5 * np.degrees(np.arctan2(-2.0 * ixy, ixx - iyy))

    # ------------------------------------------------------------------ torsion
    flex = [float((length / (b.g * b.t)).sum()) for b, _, length, _ in segs]
    used: set[int] = set()
    n = len(cells)
    a = np.zeros((n, n))
    area = np.zeros(n)
    for i, cell in enumerate(cells):
        poly = []
        for bi, rev in cell:
            pts = branches[bi].points[::-1] if rev else branches[bi].points
            poly.append(pts[:-1])
            used.add(bi)
            a[i, i] += flex[bi]
        area[i] = abs(polygon_area(np.vstack(poly)))
    for i in range(n):
        for j in range(i + 1, n):
            shared = {b for b, _ in cells[i]} & {b for b, _ in cells[j]}
            v = sum(flex[b] for b in shared)
            a[i, j] = a[j, i] = -v
    gj = 0.0
    if n:
        q = np.linalg.solve(a, 2.0 * area)  # shear flows for unit twist rate
        gj = float(2.0 * (area * q).sum())
    for k, (b, _, length, _) in enumerate(segs):
        if k not in used:
            gj += float((b.g * b.t**3 * length).sum()) / 3.0

    # ------------------------------------------------------------------ centres
    xs, ys = shear_center(branches, cells, (xc, yc), (ixx, iyy, ixy), ends)
    m_x = sum((b.rho * b.t * length * mid[:, 0]).sum() for b, _, length, mid in segs)
    m_y = sum((b.rho * b.t * length * mid[:, 1]).sum() for b, _, length, mid in segs)
    a_lam = sum((b.t * length).sum() for b, _, length, _ in segs)
    a_x = sum((b.t * length * mid[:, 0]).sum() for b, _, length, mid in segs)
    a_y = sum((b.t * length * mid[:, 1]).sum() for b, _, length, mid in segs)
    j_sc = 0.0
    for b, _, length, mid in segs:
        r2 = (mid[:, 0] - xs) ** 2 + (mid[:, 1] - ys) ** 2 + (length**2) / 12.0
        j_sc += float((b.rho * b.t * length * r2).sum())
    return SectionProperties(
        z, ea, ixx, iyy, avg + rad, avg - rad, float(angle), gj, mass, (float(xc), float(yc)),
        (float(xs), float(ys)), (float(m_x / mass), float(m_y / mass)), float(a_lam),
        (float(a_x / a_lam), float(a_y / a_lam)), j_sc, float(np.sqrt(j_sc / mass)))


@dataclass(frozen=True)
class _Seg:
    """Per-segment laminate arrays of one branch."""

    e: FloatArray
    g: FloatArray
    t: FloatArray
    rho: FloatArray


def shear_center(branches: Sequence[WallBranch], cells: Sequence[Sequence[tuple[int, bool]]],
                 centroid: tuple[float, float], inertia: tuple[float, float, float],
                 ends: Sequence[tuple[object, object]] | None = None) -> tuple[float, float]:
    """Shear centre of a thin-walled multi-cell section (modulus-weighted).

    ``ends[b] = (start_vertex, end_vertex)`` identifies how branches connect (shared vertex
    labels); by default branches connect where their end points coincide.
    """
    xc, yc = centroid
    ixx, iyy, ixy = inertia
    det = ixx * iyy - ixy**2
    if det <= 1e-12 * (ixx + iyy) ** 2:
        # collinear section (a single flat strip): the bending-stiffness matrix is singular,
        # membrane shear flows can only act along the strip and the shear centre lies on it,
        # at its modulus-weighted centroid
        return float(xc), float(yc)
    # ---------------- graph: vertices and oriented segments
    labels: dict[object, int] = {}

    def vertex(label: object) -> int:
        if label not in labels:
            labels[label] = len(labels)
        return labels[label]

    seg_a, seg_b, seg_mid, seg_d, seg_et, seg_flex, seg_branch = [], [], [], [], [], [], []
    for bi, b in enumerate(branches):
        n_pts = b.points.shape[0]
        if ends is not None:
            v0, v1 = ends[bi]
        else:
            v0 = ("pt", *np.round(b.points[0], 9))
            v1 = ("pt", *np.round(b.points[-1], 9))
        ids = [vertex(v0)] + [vertex(("int", bi, i)) for i in range(1, n_pts - 1)] + [vertex(v1)]
        be, bg, bt, _ = b.per_segment()
        for i in range(n_pts - 1):
            p0, p1 = b.points[i], b.points[i + 1]
            d = p1 - p0
            length = float(np.hypot(*d))
            seg_a.append(ids[i])
            seg_b.append(ids[i + 1])
            seg_mid.append(0.5 * (p0 + p1))
            seg_d.append(d)
            seg_et.append(be[i] * bt[i] * length)
            seg_flex.append(length / (bg[i] * bt[i]))
            seg_branch.append(bi)
    a_arr, b_arr = np.asarray(seg_a), np.asarray(seg_b)
    mid, dvec = np.asarray(seg_mid), np.asarray(seg_d)
    et, flex, sb = np.asarray(seg_et), np.asarray(seg_flex), np.asarray(seg_branch)
    n_v, n_s = len(labels), len(seg_a)
    # ---------------- cell incidence (sign of each segment in each cell circulation)
    sigma = np.zeros((len(cells), n_s))
    for ci, cell in enumerate(cells):
        for bi, rev in cell:
            sigma[ci, sb == bi] = -1.0 if rev else 1.0
    # ---------------- cut one segment per cell (on a branch used by that cell only)
    cut: set[int] = set()
    for ci, cell in enumerate(cells):
        own = [bi for bi, _ in cell
               if sum(bi in {b for b, _ in c} for c in cells) == 1]
        if not own:
            raise ValueError(f"cell {ci} has no wall of its own to cut")
        cut.add(int(np.nonzero(sb == own[0])[0][0]))
    # ---------------- spanning tree over the remaining segments
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_v)]
    for k in range(n_s):
        if k not in cut:
            adj[a_arr[k]].append((b_arr[k], k))
            adj[b_arr[k]].append((a_arr[k], k))
    parent_seg = np.full(n_v, -1)
    order = [0]
    seen = np.zeros(n_v, dtype=bool)
    seen[0] = True
    for v in order:
        for w, k in adj[v]:
            if not seen[w]:
                seen[w] = True
                parent_seg[w] = k
                order.append(w)
    if not seen.all():
        raise ValueError("section graph is disconnected")

    def flows(vx: float, vy: float) -> FloatArray:
        # source per segment: dq/ds = -(c1 E t (x - xc) + c2 E t (y - yc))
        c1 = (vx * ixx - vy * ixy) / det
        c2 = (vy * iyy - vx * ixy) / det
        src = -(c1 * et * (mid[:, 0] - xc) + c2 * et * (mid[:, 1] - yc))
        # accumulate from the leaves: flow on each tree segment towards the parent vertex
        acc = np.zeros(n_v)  # total source of the subtree hanging below each vertex
        q_open = np.zeros(n_s)
        for v in reversed(order[1:]):
            k = int(parent_seg[v])
            to_parent = acc[v] + 0.5 * src[k]  # midpoint value
            acc_parent_vertex = int(a_arr[k] if b_arr[k] == v else b_arr[k])
            acc[acc_parent_vertex] += acc[v] + src[k]
            # intrinsic direction a -> b; towards parent means from v to the other end
            q_open[k] = to_parent if a_arr[k] == v else -to_parent
        for k in cut:  # cut segments carry only the closing flows (open value 0 at a cut)
            q_open[k] = 0.0
        # closing flows: zero twist in every cell
        mat = (sigma * flex) @ sigma.T
        rhs = -(sigma * flex) @ q_open
        qc = np.linalg.solve(mat, rhs) if len(cells) else np.zeros(0)
        return np.asarray(q_open + sigma.T @ qc)

    # moment about the origin of the shear flows for unit Vy and unit Vx
    def moment(q: FloatArray) -> float:
        return float(np.sum(q * (mid[:, 0] * dvec[:, 1] - mid[:, 1] * dvec[:, 0])))

    q_y = flows(0.0, 1.0)
    q_x = flows(1.0, 0.0)
    return moment(q_y), -moment(q_x)


#: Blade axes exported as spanwise curves (section-property field -> axis name)
AXES = {
    "elastic_center": "tension_centre_neutral_axis",
    "shear_center": "elastic_axis",
    "mass_center": "mass_axis",
    "geometric_center": "geometric_centroid_axis",
    "buoyancy_center_sealed": "buoyancy_axis_sealed",
    "buoyancy_center_flooded": "buoyancy_axis_flooded",
    "hydrodynamic_center": "hydrodynamic_centre_axis",
    "added_mass_center": "added_mass_axis",
}


def blade_axes(props: Sequence[SectionProperties], geometry: BladeGeometry
               ) -> dict[str, list[list[float]]]:
    """Every centre as a spanwise curve in the blade frame, plus the reference (pitch) axis."""
    path = geometry.path()
    z = np.array([p.z for p in props])
    out: dict[str, list[list[float]]] = {
        "reference_pitch_axis": path.to_global(np.column_stack(
            [np.zeros_like(z), np.zeros_like(z), z])).round(9).tolist()}
    for field_name, axis in AXES.items():
        loc = np.array([getattr(p, field_name) for p in props])
        out[axis] = path.to_global(np.column_stack([loc, z])).round(9).tolist()
    return out
