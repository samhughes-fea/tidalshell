"""CalculiX (ccx) input-deck writer: an independent second solver for cross-checking.

CalculiX accepts composite shell sections only on quadratic shells, so each CQUAD4 becomes
an S8R with mid-side nodes on its straight edges (same geometry, different formulation).
Every element gets its own ``*SHELL SECTION`` and one ``*ORIENTATION`` per layer, whose
1-direction is the element material axis rotated by the ply angle about the element normal
(computed here, so no solver-specific rotation syntax is relied on). Adjacent identical plies
are merged into one layer (:func:`merge_layers`); a single-layer stack is written as a plain
orthotropic section, which CalculiX expands without per-layer nodes.

Materials are written in plane stress, the shell-theory assumption: engineering constants with
nu13 = nu23 = 0, E3 = E2 (E for an isotropic material), G13 = G1Z, G23 = G2Z. CalculiX expands a
shell into bricks and joins neighbours whose thickness or normal differ with a rigid
node, which stops the wall from thinning there. With real through-thickness Poisson's ratios
that adds stiffness that no shell has: with thickness steps of 0.01 % at every element, a plate
strip bends 9 % less at nu = 0.3. Abaqus's shells never read E3, nu13 and nu23.
RBE3 ties become ``*COUPLING`` + ``*DISTRIBUTING``; RBE2 rigid ties become Abaqus
``*MPC`` ``BEAM`` links (CalculiX rejects rigid links on shell nodes, see below). Load cases
become separate linear ``*STATIC`` steps (loads replaced with ``OP=NEW``) followed by a
``*FREQUENCY`` step.
:func:`ccx_load_cases` translates the Nastran load sources (GRAV, RFORCE, PLOAD4, FORCE, LOAD)
so both solvers see one definition.

No rigid loading fixture (RBE2) is offered: CalculiX 2.23 rejects rigid MPCs (``*RIGID BODY``,
``*KINEMATIC``) on shell nodes, and a linear ``*EQUATION`` rigid link to shell nodes is
silently wrong on closed sections (a cantilever tube becomes ~3x stiffer, as if its tip could
not rotate; ``scripts/closed_section_benchmark.py``). Moments are applied as statically
equivalent nodal forces instead (:meth:`tidalshell.loads.cards.NodalForceLoad.pure_moment`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import TypeVar

import numpy as np

from ..composite.materials import IsotropicMaterial, OrthotropicMaterial, Ply
from ..composite.properties import ElementProperties
from ..core.interfaces import LoadCaseSource
from ..core.types import AnyArray, FloatArray
from ..loads.cards import (
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
)
from ..mesh.axes import MaterialAxes
from ..mesh.shell import ShellMesh
from .bdf import check_constraints

Vec3 = tuple[float, float, float]
_T = TypeVar("_T")


@dataclass(frozen=True)
class CcxLoadCase:
    """One static step. ``pressure`` uses the Nastran PLOAD4 sign (along the normal)."""

    name: str
    element_pressure: tuple[AnyArray, FloatArray] | None = None  # (0-based elements, value)
    gravity: tuple[float, Vec3] | None = None  # (g, direction)
    centrifugal: tuple[float, Vec3, Vec3] | None = None
    # (omega [rad/s], point on axis, axis direction)
    nodal_forces: tuple[AnyArray, FloatArray] | None = None  # (0-based corner nodes, (n, 3))


def ccx_load_cases(sources: Sequence[LoadCaseSource], hub_xyz: Vec3) -> list[CcxLoadCase]:
    """One step per Nastran subcase of ``sources``, with the same loads.

    ``hub_xyz`` is the position of the RFORCE grid. A LOAD combination becomes one step
    applying every referenced set (unit factors, as :class:`CombinedLoad` writes them).
    """
    by_set: dict[int, CcxLoadCase] = {}
    combined: list[CombinedLoad] = []
    for src in sources:
        if isinstance(src, GravityLoad):
            case = CcxLoadCase(src.subcases()[0].label, gravity=(src.g, src.direction))
        elif isinstance(src, CentrifugalLoad):
            case = CcxLoadCase(src.subcases()[0].label,
                               centrifugal=(src.omega_effective, hub_xyz, src.axis))
        elif isinstance(src, PressureLoad):
            # PLOAD4 value = -gauge pressure; CalculiX shell P has the PLOAD4 sign
            case = CcxLoadCase(src.subcases()[0].label, element_pressure=(
                np.asarray(src.element_ids) - 1, -np.asarray(src.gauge_pressure)))
        elif isinstance(src, NodalForceLoad):
            case = CcxLoadCase(src.subcases()[0].label,
                               nodal_forces=(np.asarray(src.nodes), np.asarray(src.forces)))
        elif isinstance(src, CombinedLoad):
            combined.append(src)
            continue
        else:
            raise TypeError(f"no CalculiX translation for {type(src).__name__}")
        by_set[src.subcases()[0].load_set] = case
    cases = list(by_set.values())
    for c in combined:
        parts = [by_set[s] for s in c.sets]
        cases.append(CcxLoadCase(
            c.subcases()[0].label,
            element_pressure=_only(p.element_pressure for p in parts),
            gravity=_only(p.gravity for p in parts),
            centrifugal=_only(p.centrifugal for p in parts),
            nodal_forces=_only(p.nodal_forces for p in parts)))
    return cases


def _only(values: Iterable[_T | None]) -> _T | None:
    present = [v for v in values if v is not None]
    if len(present) > 1:
        raise ValueError("a LOAD combination references two sets of the same kind")
    return present[0] if present else None


@dataclass(frozen=True)
class QuadraticMesh:
    xyz: FloatArray  # corner nodes followed by mid-side nodes
    s8r: AnyArray  # (E, 8) 0-based


def to_s8r(mesh: ShellMesh, midside: FloatArray | None = None) -> QuadraticMesh:
    """Add one mid-side node per unique edge: at ``midside`` (one per unique edge in
    ``mesh.edges.unique_edges`` order:
    ``MidsideProjector``), else at the straight edge's mid-point."""
    if mesh.is_tri.any():
        raise ValueError("triangles are not supported by the CalculiX writer")
    from ..mesh.edges import unique_edges

    uniq, of_elem = unique_edges(mesh)
    mids = (0.5 * (mesh.xyz[uniq[:, 0]] + mesh.xyz[uniq[:, 1]]) if midside is None
            else np.asarray(midside, dtype=np.float64))
    if mids.shape != (uniq.shape[0], 3):
        raise ValueError(f"midside needs one point per unique edge ({uniq.shape[0]})")
    return QuadraticMesh(np.vstack([mesh.xyz, mids]), np.hstack([mesh.quads,
                                                                 mesh.n_nodes + of_elem]))


def merge_layers(plies: Sequence[Ply]) -> tuple[Ply, ...]:
    """Adjacent plies of the same material and angle as one layer of their total thickness.

    Exact for the laminate (A, B and D are integrals over the stack, unchanged by where a
    uniform layer is subdivided) and through the thickness of the expanded element (two
    integration points per layer integrate the quadratic z-dependence of D exactly). It
    matters for cost: CalculiX expands every composite shell node into three nodes per layer
    of the thickest stack in the model, so a 43-ply spar cap would mean ~130 nodes each.
    """
    out: list[Ply] = []
    for ply in plies:
        if out and out[-1].material == ply.material and out[-1].angle == ply.angle:
            out[-1] = Ply(ply.material, out[-1].thickness + ply.thickness, ply.angle)
        else:
            out.append(ply)
    return tuple(out)


def _ply_axes(axes: MaterialAxes, e: int, angle_deg: float) -> tuple[FloatArray, FloatArray]:
    n = axes.normal[e]
    x1 = axes.x1[e]
    y1 = np.cross(n, x1)
    t = np.radians(angle_deg)
    a = np.cos(t) * x1 + np.sin(t) * y1
    return a, np.cross(n, a)


def _material_lines(name: str, mat: object) -> list[str]:
    """Engineering constants in plane stress: nu13 = nu23 = 0 (see the module docstring)."""
    if isinstance(mat, OrthotropicMaterial):
        e1, e2, nu12, g12 = mat.e1, mat.e2, mat.nu12, mat.g12
        g13 = mat.g1z if mat.g1z is not None else g12
        g23 = mat.g2z if mat.g2z is not None else 0.5 * g12
    elif isinstance(mat, IsotropicMaterial):
        e1 = e2 = mat.e
        nu12 = mat.nu
        g12 = g13 = g23 = mat.g
    else:
        raise TypeError(f"unsupported material {type(mat).__name__}")
    consts = [e1, e2, e2, nu12, 0.0, 0.0, g12, g13]
    return [f"*MATERIAL,NAME={name}", "*ELASTIC,TYPE=ENGINEERING CONSTANTS",
            ",".join(f"{v:.9g}" for v in consts), f"{g23:.9g},0.",
            "*DENSITY", f"{mat.rho:.9g}"]


def _repeated_cards(cards: Sequence[list[str]], conn: AnyArray, thickness: FloatArray,
                    normal: FloatArray) -> list[str]:
    """Section cards to write a second time, so that CalculiX reserves room for its own nodes.

    At a node, CalculiX expands each group of elements with one thickness and one normal into 3
    nodes, plus 3 per layer of the model's thickest stack if the group is composite, and adds up
    to 2 for the equations of the rigid node. It reserves 64 nodes per element and 20 per layer
    of each section card (``gen3dnor.f``, ``allocation.f``). Where most elements have fewer
    layers than the thickest stack that can be too little, and it stops with "increase nk_".
    Repeating a card sets the same section again: only the room changes.
    """
    counts = np.array([len(card) - 1 for card in cards])
    per_element = conn.shape[1]
    # normals within 0.1 degrees count as one here, within 0.5 degrees in CalculiX: never too few
    keys = np.column_stack([conn.ravel(), np.repeat(counts > 1, per_element),
                            np.repeat(np.round(thickness, 9), per_element),
                            np.repeat(np.round(normal, 3), per_element, axis=0)])
    groups = np.unique(keys, axis=0)
    need = (6 * len(groups) + 3 * int(counts.max()) * int(groups[:, 1].sum())
            + 2 * np.unique(conn).size)
    short = int(need - 64 * len(cards) - 20 * counts.sum())
    out: list[str] = []
    for card, n in cycle(list(zip(cards, counts, strict=True))):
        if short <= 0:
            break
        out += card
        short -= 20 * int(n)
    return out


class CcxDeckWriter:
    """Writes ``<name>.inp`` for CalculiX from the same mesh/properties as the Nastran deck."""

    def __init__(self, n_modes: int = 20, buckling: int = 0, dialect: str = "calculix",
                 eigensolver: str = "lanczos", max_frequency: float | None = None) -> None:
        self.n_modes = n_modes
        #: > 0: the load cases become *BUCKLE steps extracting this many buckling factors
        #: (their loads are the reference load), instead of *STATIC steps. Linear buckling of
        #: composite shells, which MYSTRAN does not support (PCOMP differential stiffness)
        self.buckling = buckling
        #: "calculix" or "abaqus": CalculiX's input language is Abaqus's; the Abaqus deck
        #: differs in the *BUCKLE data line (Abaqus: number of eigenvalues, maximum
        #: eigenvalue of interest, vectors, iterations; CalculiX: number, accuracy) and takes
        #: its results from the output database instead of printed node tables
        if dialect not in ("calculix", "abaqus"):
            raise ValueError(f"unknown dialect {dialect!r}")
        self.dialect = dialect
        #: Abaqus *FREQUENCY eigensolver: "lanczos" or "ams" (AMS uses less memory on large models)
        if eigensolver not in ("lanczos", "ams"):
            raise ValueError(f"unknown eigensolver {eigensolver!r}")
        self.eigensolver = eigensolver
        #: Hz; required for AMS (upper bound of interest). Ignored by Lanczos/CalculiX.
        self.max_frequency = max_frequency

    def write(self, path: str | Path, mesh: ShellMesh, props: ElementProperties,
              axes: MaterialAxes, loads: Sequence[CcxLoadCase], modal: bool = True,
              print_nodes: Sequence[int] = (), modal_print_nodes: Sequence[int] = (),
              midside: FloatArray | None = None, *, quadratic: bool = True) -> Path:
        """``print_nodes`` (0-based corner nodes) get their displacements printed per static
        step, ``modal_print_nodes`` per mode. The first static step also prints the total
        structural mass. ``midside``: the S8R mid-side nodes (one per unique edge, e.g. on
        the exact surface), else straight-edge mid-points. ``quadratic=False`` writes S4R
        on the corner mesh only (lower DOF; used when S8R will not fit in memory)."""
        tris = bool(mesh.is_tri.any())
        if tris and self.dialect != "abaqus":
            raise ValueError("triangles are not supported by the CalculiX writer")
        # a triangle has no mid-side node; mixing it with S8R would hang that node on
        # the shared edge, so a mesh with triangles is written linear
        if tris:
            quadratic = False
        if quadratic:
            qm = to_s8r(mesh, midside)
            xyz, conn, etype = qm.xyz, qm.s8r, "S8R"
        else:
            xyz, conn, etype = mesh.xyz, mesh.quads, "S4R"
        kind = "S4R/S3R" if tris else etype
        out: list[str] = [f"** tidalshell CalculiX deck ({kind} composite shells)", "*NODE"]
        out += [f"{i + 1},{x:.12g},{y:.12g},{z:.12g}" for i, (x, y, z) in enumerate(xyz)]
        if tris:
            quads = [(e, row) for e, row in enumerate(conn) if not mesh.is_tri[e]]
            triangles = [(e, row) for e, row in enumerate(conn) if mesh.is_tri[e]]
            if quads:
                out.append("*ELEMENT,TYPE=S4R,ELSET=EALL")
                out += [f"{e + 1}," + ",".join(str(int(n) + 1) for n in row[:4])
                        for e, row in quads]
            out.append("*ELEMENT,TYPE=S3R,ELSET=EALL")
            out += [f"{e + 1}," + ",".join(str(int(n) + 1) for n in row[:3])
                    for e, row in triangles]
        else:
            out.append(f"*ELEMENT,TYPE={etype},ELSET=EALL")
            out += [f"{e + 1}," + ",".join(str(int(n) + 1) for n in row)
                    for e, row in enumerate(conn)]
        root_z = mesh.stations[0]
        root = np.nonzero(np.abs(xyz[:, 2] - root_z) < 1e-9)[0] + 1
        out += ["*NSET,NSET=ROOT", *_chunks(root)]
        if print_nodes:
            out += ["*NSET,NSET=PRINTN", *_chunks(np.asarray(print_nodes, dtype=np.int64) + 1)]
        if modal_print_nodes:
            out += ["*NSET,NSET=MODEN",
                    *_chunks(np.asarray(modal_print_nodes, dtype=np.int64) + 1)]
        mid_of = {m.mid: f"M{m.mid}" for m in props.materials}
        for m in props.materials:
            out += _material_lines(mid_of[m.mid], m.material)
        name_of = {m.material.name: mid_of[m.mid] for m in props.materials}
        layers = {p.pid: merge_layers(p.plies) for p in props.properties}
        #: reference (node) surface above the mid-surface in thicknesses: CalculiX's and
        #: Abaqus's *SHELL SECTION OFFSET (0.5: nodes on the top, +normal face)
        offset = {p.pid: float(p.offset) for p in props.properties}
        if self.dialect == "calculix" and any(offset.values()):
            # CalculiX expands an offset composite shell into solids that are neither the
            # offset shell (Abaqus, MYSTRAN: tube with outer nodes at R_m / R_o of the thick
            # tube) nor the exact solid: 0.875 of it, tests/test_offset.py
            raise ValueError("CalculiX: offset shells (walls referenced to the OML) are not "
                             "supported; use MYSTRAN or Abaqus")
        if self.dialect == "abaqus":
            out += self._abaqus_sections(mesh, props, axes, layers, name_of, offset)
        cards: list[list[str]] = []  # one *SHELL SECTION per element
        for e in range(mesh.n_elements if self.dialect == "calculix" else 0):
            stack = layers[int(props.element_pid[e])]
            off = offset[int(props.element_pid[e])]
            out += [f"*ELSET,ELSET=E{e + 1}", str(e + 1)]
            onames = []
            for k, ply in enumerate(stack):
                a, b = _ply_axes(axes, e, ply.angle)
                onames.append(f"O{e + 1}_{k + 1}")
                out += [f"*ORIENTATION,NAME={onames[-1]},SYSTEM=RECTANGULAR",
                        ",".join(f"{v:.9g}" for v in (*a, *b))]
                if self.dialect == "abaqus":
                    # local 3 (a x b) is the shell normal: the material axes in the shell are
                    # local 1 and 2. Without this line Abaqus rotates about local 1 and takes
                    # local 2 and 3 as the in-surface axes, turning every ply by 90 degrees
                    # (found by tests/test_abaqus.py: a [0/90/90/0] strip buckled at 0.46 x)
                    out.append("3,0.")
            if len(stack) == 1:
                cards.append([
                    f"*SHELL SECTION,ELSET=E{e + 1},MATERIAL={name_of[stack[0].material]},"
                    f"ORIENTATION={onames[0]},OFFSET={off:.9g}", f"{stack[0].thickness:.9g}"])
            else:
                cards.append([f"*SHELL SECTION,ELSET=E{e + 1},COMPOSITE,OFFSET={off:.9g}",
                              *(f"{ply.thickness:.9g},,{name_of[ply.material]},{o}"
                                for ply, o in zip(stack, onames, strict=True))])
        if cards:
            out += [line for card in cards for line in card]
            thickness = np.array([sum(p.thickness for p in layers[int(pid)])
                                  for pid in props.element_pid])
            out += _repeated_cards(cards, conn, thickness, axes.normal)
        for i, t in enumerate(mesh.ties):
            out += [f"*NSET,NSET=TIEI{i + 1}", *_chunks(np.asarray(t.independent) + 1),
                    f"*SURFACE,NAME=TIES{i + 1},TYPE=NODE", f"TIEI{i + 1}",
                    f"*COUPLING,REF NODE={t.dependent + 1},SURFACE=TIES{i + 1},"
                    f"CONSTRAINT NAME=TIE{i + 1}", "*DISTRIBUTING", "1,3"]
        check_constraints(mesh)
        out += ["*BOUNDARY", "ROOT,1,6"]
        for i, lc in enumerate(loads):
            abq = self.dialect == "abaqus"
            buckle = (["*BUCKLE", f"{self.buckling},,{2 * self.buckling + 8},300"] if abq
                      else ["*BUCKLE", f"{self.buckling},0.01"])
            procedure = buckle if self.buckling > 0 else ["*STATIC"]
            out += [f"** load case {lc.name}", "*STEP", *procedure, "*DLOAD,OP=NEW"]
            if lc.element_pressure is not None:
                elems, values = lc.element_pressure
                # CalculiX shell pressure P acts along the element's positive normal, like the
                # Nastran PLOAD4 value (calibrated in tests/test_ccx.py)
                out += [f"{int(e) + 1},P,{float(v):.9g}" for e, v in zip(elems, values,
                                                                          strict=True)]
            if lc.gravity is not None:
                gval, d = lc.gravity
                out.append(f"EALL,GRAV,{gval:.9g},{d[0]:.9g},{d[1]:.9g},{d[2]:.9g}")
            if lc.centrifugal is not None:
                w, pt, ax = lc.centrifugal
                out.append(f"EALL,CENTRIF,{w * w:.12g},{pt[0]:.9g},{pt[1]:.9g},{pt[2]:.9g},"
                           f"{ax[0]:.9g},{ax[1]:.9g},{ax[2]:.9g}")
            # a *CLOAD without OP=NEW would carry over into the following steps
            if lc.nodal_forces is not None:
                out.append("*CLOAD,OP=NEW")
                nodes, forces = lc.nodal_forces
                out += [f"{int(n) + 1},{j + 1},{float(f[j]):.12g}"
                        for n, f in zip(nodes, forces, strict=True) for j in range(3) if f[j]]
            elif any(c.nodal_forces is not None for c in loads[:i]):
                out.append("*CLOAD,OP=NEW")
            if self.buckling <= 0 and not abq:  # CalculiX tables; Abaqus results: the ODB
                out += ["*NODE PRINT,NSET=ROOT,TOTALS=ONLY", "RF"]
            if print_nodes and not abq:
                out += ["*NODE PRINT,NSET=PRINTN", "U"]
            if i == 0 and self.buckling <= 0 and not abq:
                out += ["*EL PRINT,ELSET=EALL,TOTALS=ONLY", "EMAS"]
            out += (["*OUTPUT,FIELD", "*NODE OUTPUT", "U", "*END STEP"] if abq
                    else ["*NODE FILE", "U", "*END STEP"])
        if modal:
            abq = self.dialect == "abaqus"
            if abq:
                eig = f"*FREQUENCY, EIGENSOLVER={self.eigensolver.upper()}"
                if self.eigensolver == "ams":
                    if self.max_frequency is None:
                        raise ValueError("AMS requires max_frequency [Hz]")
                    # n eigenvalues, blank shift, max frequency of interest
                    data = f"{self.n_modes},,{self.max_frequency:g}"
                else:
                    data = str(self.n_modes)
            else:
                eig, data = "*FREQUENCY", str(self.n_modes)
            out += ["*STEP", eig, data]
            if modal_print_nodes and not abq:
                out += ["*NODE PRINT,NSET=MODEN", "U"]
            out += (["*OUTPUT,FIELD", "*NODE OUTPUT", "U", "*END STEP"] if abq
                    else ["*NODE FILE", "U", "*END STEP"])
        p = Path(path)
        p.write_text("\n".join(out) + "\n", encoding="ascii")
        return p


    @staticmethod
    def _abaqus_sections(mesh: ShellMesh, props: ElementProperties, axes: MaterialAxes,
                         layers: dict[int, tuple[Ply, ...]], name_of: dict[str, str],
                         offset: dict[int, float]) -> list[str]:
        """Abaqus: each element's material axes as one row of an element distribution (one
        orientation for the model), and one composite section per property with the ply
        angles on its layer lines (rotations about the shell normal, as _ply_axes). Far
        fewer cards than a section per element and an orientation per ply, which Abaqus's
        input processor handles slowly on large models."""
        out = ["*DISTRIBUTION TABLE,NAME=ORITAB", "COORD3D,COORD3D",
               "*DISTRIBUTION,NAME=ORIDIST,LOCATION=ELEMENT,TABLE=ORITAB",
               ",1.,0.,0.,0.,1.,0."]
        for e in range(mesh.n_elements):
            a, b = _ply_axes(axes, e, 0.0)
            out.append(f"{e + 1}," + ",".join(f"{v:.9g}" for v in (*a, *b)))
        out += ["*ORIENTATION,NAME=ORI,SYSTEM=RECTANGULAR", "ORIDIST", "3,0."]
        pids = np.asarray(props.element_pid)
        for pid, stack in layers.items():
            members = np.nonzero(pids == pid)[0] + 1
            if not members.size:
                continue
            out += [f"*ELSET,ELSET=P{pid}", *_chunks(members),
                    f"*SHELL SECTION,ELSET=P{pid},COMPOSITE,ORIENTATION=ORI,"
                    f"OFFSET={offset[pid]:.9g}"]
            out += [f"{ply.thickness:.9g},,{name_of[ply.material]},{ply.angle:.9g}"
                    for ply in stack]
        return out


def _chunks(ids: AnyArray, per_line: int = 16) -> list[str]:
    text = [str(int(i)) for i in ids]
    return [",".join(text[i:i + per_line]) for i in range(0, len(text), per_line)]
