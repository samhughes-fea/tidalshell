"""Load-case sources (``LoadCaseSource``) emitting GRAV, RFORCE, PLOAD4 and LOAD cards.

Also FORCE (:class:`NodalForceLoad`), e.g. for a pure moment without a rigid fixture.

Blade frame: z spanwise from the root, rotor axis along +y (downstream), blade moving
towards -x at 12 o'clock, at zero pitch. The structure rotates with its pitch bearing: at
pitch beta the blade frame is the rotor-aligned frame turned by beta about +z (the twist
sense, towards feather), so rotor-frame vectors (BEM forces, gravity, the rotor axis) enter
the model through :func:`rotor_to_blade`. Hydrodynamic pressure is applied with PLOAD4, whose
positive direction is the element normal (outward); a fluid gauge pressure p therefore
enters as ``-p``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..composite.materials import CLT, LayupLibrary
from ..composite.properties import ElementProperties
from ..core.interfaces import LoadCaseSource, Subcase
from ..core.types import AnyArray, FloatArray
from ..export.fields import small_card
from ..mesh.shell import ShellMesh


def rotor_to_blade(pitch_deg: float) -> FloatArray:
    """Rotation taking rotor-aligned components into the blade frame pitched by
    ``pitch_deg`` (positive towards feather, counter-clockwise about +z)."""
    b = np.radians(pitch_deg)
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


SID_CENTRIFUGAL = 101
SID_PRESSURE = 102
SID_GRAVITY = 103
SID_COMBINED = 104
SID_TRACTION = 105


@dataclass(frozen=True)
class GravityLoad(LoadCaseSource):
    g: float = 9.81
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    subcase_id: int = 3

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(self.subcase_id, "GRAVITY", SID_GRAVITY)]

    def bulk_lines(self) -> Sequence[str]:
        return small_card(["GRAV", SID_GRAVITY, 0, self.g, *map(float, self.direction)])


@dataclass(frozen=True)
class CentrifugalLoad(LoadCaseSource):
    """RFORCE about the rotor axis through the hub grid. ``factor`` scales the centrifugal
    force (e.g. a partial load factor): written as the angular velocity times
    sqrt(factor), since the force goes with its square."""

    omega: float  # rad/s
    hub_grid: int
    axis: tuple[float, float, float] = (0.0, -1.0, 0.0)
    subcase_id: int = 1
    factor: float = 1.0

    @property
    def omega_effective(self) -> float:
        return float(self.omega * np.sqrt(self.factor))

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(self.subcase_id, "CENTRIFUGAL", SID_CENTRIFUGAL)]

    def bulk_lines(self) -> Sequence[str]:
        rev_per_s = self.omega_effective / (2.0 * np.pi)
        return small_card(["RFORCE", SID_CENTRIFUGAL, self.hub_grid, 0, rev_per_s,
                           *map(float, self.axis)])


@dataclass(frozen=True)
class PressureLoad(LoadCaseSource):
    """PLOAD4 per element from fluid gauge pressures (Pa, positive = compressive)."""

    element_ids: AnyArray
    gauge_pressure: FloatArray
    label: str = "HYDRODYNAMIC"
    subcase_id: int = 2

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(self.subcase_id, self.label, SID_PRESSURE)]

    def bulk_lines(self) -> Sequence[str]:
        """PLOAD4 with all four corner pressures written explicitly.

        Equivalent in any Nastran (blank P2-P4 default to P1), and required by MYSTRAN: it
        reads P1 from a field offset by the load set's position in the subcase's load list,
        so with a LOAD combination card a P1-only entry is read as zero pressure.
        """
        out: list[str] = [f"$ {self.label}: PLOAD4 value = -gauge pressure (normals outward)"]
        for eid, p in zip(self.element_ids, self.gauge_pressure, strict=True):
            v = float(-p)
            out.extend(small_card(["PLOAD4", SID_PRESSURE, int(eid), v, v, v, v]))
        return out


@dataclass(frozen=True)
class NodalForceLoad(LoadCaseSource):
    """FORCE cards: one force vector per node (0-based ``nodes``, ``forces`` (n, 3) in N)."""

    nodes: AnyArray
    forces: FloatArray
    load_set: int
    label: str
    subcase_id: int

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(self.subcase_id, self.label, self.load_set)]

    def bulk_lines(self) -> Sequence[str]:
        out: list[str] = []
        for n, f in zip(self.nodes, self.forces, strict=True):
            mag = float(np.linalg.norm(f))
            if mag > 0.0:
                out.extend(small_card(["FORCE", self.load_set, int(n) + 1, 0, mag,
                                       *(float(v) / mag for v in f)]))
        return out

    @staticmethod
    def pure_moment(xyz: FloatArray, nodes: AnyArray, mx: float, my: float,
                    weights: FloatArray | None = None) -> FloatArray:
        """Axial (z) nodal forces ``w (a + b x + c y)`` on ``nodes`` with zero resultant force
        and resultant moments exactly (mx, my) about the x and y axes: a pure couple, so no
        rigid fixture is needed and every solver receives identical loads.

        With ``weights`` = each node's tributary axial stiffness (:func:`end_axial_stiffness`)
        the forces are the Navier (plane-section) stress resultants of the end section, so no
        self-equilibrated end load is introduced; with unit weights (default) the end section
        carries a self-equilibrated residual that decays slowly in thin closed sections."""
        p = xyz[np.asarray(nodes)]
        w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=np.float64)
        d = p[:, :2] - p[:, :2].mean(0)
        basis = w[:, None] * np.column_stack([np.ones(len(p)), d[:, 0], d[:, 1]])
        # rows: sum F = 0, sum y F = mx, -sum x F = my
        a = np.vstack([basis.sum(0), d[:, 1] @ basis, -d[:, 0] @ basis])
        coef = np.linalg.solve(a, np.array([0.0, mx, my]))
        out = np.zeros((len(p), 3))
        out[:, 2] = basis @ coef
        return out


def end_axial_stiffness(mesh: ShellMesh, properties: ElementProperties,
                        nodes: AnyArray) -> FloatArray:
    """Tributary axial stiffness E_x t ds of each node in ``nodes`` (an end section): half of
    every element edge lying in the node set, with the CLT membrane modulus of the element's
    laminate along its material axis."""
    nodes = np.asarray(nodes)
    index = np.full(mesh.n_nodes, -1)
    index[nodes] = np.arange(len(nodes))
    lib = LayupLibrary({c.material.name: c.material for c in properties.materials}, {})
    clt = CLT(lib)
    ea_t = {p.pid: clt.laminate(p.plies).e_x * p.thickness for p in properties.properties}
    out = np.zeros(len(nodes))
    for e, quad in enumerate(mesh.quads):
        ring = [int(v) for v in quad if v >= 0]
        ring = list(dict.fromkeys(ring))
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            if index[a] >= 0 and index[b] >= 0:
                half = 0.5 * float(np.linalg.norm(mesh.xyz[a] - mesh.xyz[b]))
                k = ea_t[int(properties.element_pid[e])] * half
                out[index[a]] += k
                out[index[b]] += k
    return out


@dataclass(frozen=True)
class CombinedLoad(LoadCaseSource):
    """LOAD card combining the other sets with unit factors.

    Element-pressure sets are listed first: MYSTRAN locates the PLOAD4 pressure field by the
    set's position in this list, which must stay within the four pressure fields. Load
    factors belong in the sources themselves, never on this card: MYSTRAN applies a LOAD
    scale on a PLOAD4 set to that set's own subcase too, and scales RFORCE through its
    angular velocity (the force then goes with the factor squared).
    """

    sets: tuple[int, ...]
    subcase_id: int = 4

    def subcases(self) -> Sequence[Subcase]:
        return [Subcase(self.subcase_id, "COMBINED", SID_COMBINED)]

    def bulk_lines(self) -> Sequence[str]:
        fields: list[object] = ["LOAD", SID_COMBINED, 1.0]
        ordered = sorted(self.sets, key=lambda s: s != SID_PRESSURE)
        if SID_PRESSURE in ordered and len(ordered) > 4:
            raise ValueError("pressure set must be among the first four LOAD components")
        for s in ordered:
            fields += [1.0, s]
        return small_card(fields)  # type: ignore[arg-type]
