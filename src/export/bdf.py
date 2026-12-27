"""Nastran deck writer.

Each :class:`CardBuilder` owns one card family (OCP: add a card type by adding a builder).
:class:`BdfDeck` writes the bulk data into include files, so a property-only change only
rewrites ``properties.bdf`` / ``elements.bdf``, and writes two master decks:

* ``model_static.bdf`` — SOL 101, one subcase per load source (RFORCE / PLOAD4 / GRAV /
  combined), ply stresses via PCOMP ``SOUT=YES`` and ``STRESS(CORNER)``;
* ``model_modal.bdf`` — SOL 103, Lanczos (EIGRL), 20 modes;
* ``model_buckling.bdf`` (when ``buckling_load`` is set) — SOL 105 linear buckling: the
  static subcase applies that load set, the second extracts the buckling load factors
  (EIGRL with a lower bound of zero: the load in its applied direction).

Conventions: element normals point out of the blade; PCOMP plies are bottom (inner) first;
material x1 is set per element with THETA (degrees from the G1->G2 edge).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import __version__
from ..composite.materials import IsotropicMaterial, OrthotropicMaterial
from ..composite.properties import ElementProperties
from ..core.fields import large_card, small_card, write_lines
from ..core.interfaces import LoadCaseSource, Subcase
from ..core.types import AnyArray
from ..mesh.shell import ShellMesh

SPC_SET = 1
BLADE_CID = 1


@dataclass(frozen=True)
class ExportModel:
    """What the card builders read: mesh + properties + boundary/coordinate data."""

    mesh: ShellMesh
    props: ElementProperties
    hub_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    title: str = "tidalshell blade"

    @property
    def hub_grid(self) -> int:
        return self.mesh.n_nodes + 1

    @property
    def rbe3_start(self) -> int:
        return self.mesh.n_elements + 1


class CardBuilder(ABC):
    """Produces the bulk-data lines of one card family."""

    @abstractmethod
    def lines(self, model: ExportModel) -> Iterator[str]:
        """Formatted lines (no trailing newline)."""


class GridCards(CardBuilder):
    def lines(self, model: ExportModel) -> Iterator[str]:
        xyz = model.mesh.xyz
        for i in range(xyz.shape[0]):
            yield from large_card(["GRID", i + 1, None, float(xyz[i, 0]), float(xyz[i, 1]),
                                   float(xyz[i, 2])])
        hx, hy, hz = model.hub_center
        yield from large_card(["GRID", model.hub_grid, None, hx, hy, hz])


class ShellElementCards(CardBuilder):
    """CQUAD4, and CTRIA3 where a split rib or tip cell had an odd number of sides.

    Polygons are split first (:func:`tidalshell.export.polygons.split_polygons`):
    centroid to edge midpoints into quads, a triangle only for an odd cell, and
    no new node on an edge another element already uses.
    """

    def lines(self, model: ExportModel) -> Iterator[str]:
        nodes = model.mesh.element_nodes
        pid = model.props.element_pid
        theta = model.props.element_theta
        # an offset PSHELL is placed by the element's ZOFFS (grid plane to mid-plane, along
        # the normal); an offset PCOMP by its own Z0
        by_pid = {p.pid: p for p in model.props.properties}
        for e in range(nodes.shape[0]):
            n = nodes[e]
            t = round(float(theta[e]), 4)
            p = by_pid[int(pid[e])]
            zoffs = -p.offset * p.thickness if (p.homogeneous and p.offset) else None
            if n[3] == 0:
                yield from small_card(["CTRIA3", e + 1, int(pid[e]), int(n[0]), int(n[1]),
                                       int(n[2]), t, zoffs])
            else:
                yield from small_card(["CQUAD4", e + 1, int(pid[e]), int(n[0]), int(n[1]),
                                       int(n[2]), int(n[3]), t, zoffs])


class PropertyCards(CardBuilder):
    def lines(self, model: ExportModel) -> Iterator[str]:
        props = model.props
        for p in props.properties:
            yield f"$ PID {p.pid}: {p.feature}, {len(p.plies)} plies, t={p.thickness:.5g} m"
            if p.homogeneous:
                mid = props.mid_of(p.plies[0].material)
                yield from small_card(["PSHELL", p.pid, mid, p.thickness, mid, None, mid,
                                       None, p.nsm if p.nsm else None])
                continue
            # Z0: reference plane to the bottom face (default -T/2: nodes on the mid-plane)
            z0 = -(0.5 + p.offset) * p.thickness if p.offset else None
            fields: list[object] = ["PCOMP", p.pid, z0, p.nsm if p.nsm else None,
                                    None, None, None, None, None]
            for ply in p.plies:
                fields += [props.mid_of(ply.material), ply.thickness, float(ply.angle), "YES"]
            yield from small_card(fields)  # type: ignore[arg-type]


class MaterialCards(CardBuilder):
    def lines(self, model: ExportModel) -> Iterator[str]:
        for m in model.props.materials:
            mat = m.material
            yield f"$ MID {m.mid}: {mat.name}"
            if isinstance(mat, OrthotropicMaterial):
                fields: list[object] = [
                    "MAT8", m.mid, mat.e1, mat.e2, mat.nu12, mat.g12,
                    mat.g1z if mat.g1z is not None else mat.g12,
                    mat.g2z if mat.g2z is not None else 0.5 * mat.g12, mat.rho]
                if mat.xt or mat.xc or mat.yt or mat.yc or mat.s:
                    fields += [None, None, None, mat.xt or None, mat.xc or None,
                               mat.yt or None, mat.yc or None, mat.s or None]
                yield from small_card(fields)  # type: ignore[arg-type]
            elif isinstance(mat, IsotropicMaterial):
                yield from small_card(["MAT1", m.mid, mat.e, None, mat.nu, mat.rho])


class CoordinateCards(CardBuilder):
    """CORD2R 1: blade frame at the root (z spanwise, x chordwise, y flapwise)."""

    def lines(self, model: ExportModel) -> Iterator[str]:
        yield from small_card(["CORD2R", BLADE_CID, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                               1.0, 0.0, 0.0])


class TieCards(CardBuilder):
    """RBE3 for tied (non-shared) junctions."""

    def lines(self, model: ExportModel) -> Iterator[str]:
        eid = model.rbe3_start
        for t in model.mesh.ties:
            indep = [i + 1 for i in t.independent]
            yield from small_card(["RBE3", eid, None, t.dependent + 1, 123456, 1.0, 123,
                                   *indep])
            eid += 1


class ConstraintCards(CardBuilder):
    """SPC1: root fixed in all six DOF; hub grid (RFORCE axis point) fixed."""

    def lines(self, model: ExportModel) -> Iterator[str]:
        check_constraints(model.mesh)
        ids = [int(i) + 1 for i in model.mesh.root_nodes] + [model.hub_grid]
        yield from small_card(["SPC1", SPC_SET, 123456, *ids])


def check_constraints(mesh: ShellMesh) -> None:
    """A tie's dependent node is defined by its independent nodes, so it cannot also be
    constrained (Nastran puts it in both the M and S sets) or depend on two ties."""
    dep = [t.dependent for t in mesh.ties]
    if len(set(dep)) != len(dep):
        raise ValueError("a node is the dependent of more than one tie")
    both = set(dep) & {int(i) for i in mesh.root_nodes}
    if both:
        raise ValueError(f"tie dependent node(s) {sorted(i + 1 for i in both)[:10]} are also "
                         "constrained at the root")


DEFAULT_BUILDERS: dict[str, tuple[CardBuilder, ...]] = {
    "grid.bdf": (CoordinateCards(), GridCards()),
    "elements.bdf": (ShellElementCards(), TieCards()),
    "properties.bdf": (PropertyCards(), MaterialCards()),
    "constraints.bdf": (ConstraintCards(),),
}


@dataclass
class BdfDeck:
    """Writes include files and master decks."""

    includes: dict[str, tuple[CardBuilder, ...]] = field(
        default_factory=lambda: dict(DEFAULT_BUILDERS))
    n_modes: int = 20
    ncpus: int = 8
    #: embed the include files' bulk data in the master decks (for solvers without INCLUDE,
    #: e.g. MYSTRAN); the include files are still written for incremental updates
    inline_includes: bool = False
    #: solver-specific bulk-data parameters (e.g. ``PARAM,QUADAXIS,SIDE12`` for MYSTRAN)
    extra_params: tuple[str, ...] = ()
    #: request element stresses and strains (with PCOMP ply output) in the static deck; off
    #: when the stresses are recovered from the displacements (``tidalshell.strength``),
    #: which avoids writing ~100 MB of F06 per subcase set on a blade
    element_output: bool = True
    #: load set (e.g. the combined LOAD set) for a linear-buckling deck; None: no deck
    buckling_load: int | None = None
    n_buckling: int = 10

    def write(self, model: ExportModel, out_dir: str | Path,
              loads: Sequence[LoadCaseSource] = (), only: Sequence[str] | None = None
              ) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        for name, builders in self.includes.items():
            if only is not None and name not in only:
                continue
            path = out / name
            with path.open("w", encoding="ascii", newline="\n") as fh:
                fh.write(f"$ {name} - written by tidalshell {__version__}\n")
                for b in builders:
                    write_lines(fh, b.lines(model))
            written[name] = path
        load_files = []
        for i, src in enumerate(loads):
            name = f"loads_{i}.bdf"
            path = out / name
            with path.open("w", encoding="ascii", newline="\n") as fh:
                write_lines(fh, src.bulk_lines())
            load_files.append(name)
            written[name] = path
        if only is None or "model_static.bdf" in only:
            subcases = [sc for src in loads for sc in src.subcases()]
            written["model_static.bdf"] = self._master(out / "model_static.bdf", model,
                                                       subcases, load_files)
        if only is None or "model_modal.bdf" in only:
            written["model_modal.bdf"] = self._modal(out / "model_modal.bdf", model)
        if self.buckling_load is not None and (only is None or "model_buckling.bdf" in only):
            written["model_buckling.bdf"] = self._buckling(out / "model_buckling.bdf", model,
                                                           load_files)
        return written

    # ------------------------------------------------------------------ masters
    def _header(self, sol: int, model: ExportModel) -> list[str]:
        return [
            f"$ tidalshell {__version__}: {model.title}",
            f"$ run e.g.: nastran {{deck}} smp={self.ncpus} (SMP parallel, sparse solver)",
            f"$ nodes={model.mesh.n_nodes} elements={model.mesh.n_elements}",
            f"SOL {sol}",
            "CEND",
            f"TITLE = {model.title}",
            "ECHO = NONE",
            f"SPC = {SPC_SET}",
        ]

    def _bulk(self, out: Path, extra: Sequence[str]) -> list[str]:
        lines = ["BEGIN BULK", "PARAM,POST,-1", "PARAM,AUTOSPC,YES", "PARAM,GRDPNT,0",
                 *self.extra_params]
        for name in [*self.includes, *extra]:
            if self.inline_includes:
                lines += (out / name).read_text(encoding="ascii").splitlines()
            else:
                lines.append(f"INCLUDE '{name}'")
        lines.append("ENDDATA")
        return lines

    def _master(self, path: Path, model: ExportModel, subcases: Sequence[Subcase],
                load_files: Sequence[str]) -> Path:
        lines = self._header(101, model)
        lines += ["DISPLACEMENT(PLOT) = ALL", "SPCFORCES(PLOT) = ALL"]
        if self.element_output:
            lines += ["STRESS(PLOT,CORNER) = ALL", "STRAIN(PLOT,CORNER) = ALL"]
        if not subcases:
            lines += ["SUBCASE 1", "  LABEL = NO LOADS DEFINED"]
        for sc in subcases:
            lines += [f"SUBCASE {sc.id}", f"  LABEL = {sc.label}", f"  LOAD = {sc.load_set}"]
        lines += self._bulk(path.parent, load_files)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return path

    def _modal(self, path: Path, model: ExportModel) -> Path:
        lines = self._header(103, model)
        lines += ["METHOD = 10", "DISPLACEMENT(PLOT) = ALL", "SUBCASE 1", "  LABEL = MODES"]
        bulk = self._bulk(path.parent, [])
        bulk.insert(-1, f"EIGRL,10,,,{self.n_modes}")
        path.write_text("\n".join(lines + bulk) + "\n", encoding="ascii")
        return path


    def _buckling(self, path: Path, model: ExportModel, load_files: Sequence[str]) -> Path:
        lines = self._header(105, model)
        lines += ["DISPLACEMENT(PLOT) = ALL",
                  "SUBCASE 1", "  LABEL = BUCKLING PRELOAD", f"  LOAD = {self.buckling_load}",
                  "SUBCASE 2", "  LABEL = BUCKLING MODES", "  METHOD = 20"]
        bulk = self._bulk(path.parent, load_files)
        bulk.insert(-1, f"EIGRL,20,0.0,,{self.n_buckling}")
        path.write_text("\n".join(lines + bulk) + "\n", encoding="ascii")
        return path


def node_masses(mesh: ShellMesh, props: ElementProperties) -> AnyArray:
    """Lumped nodal masses (element mass split equally over its corners)."""
    mass = mesh.areas() * props.element_areal_mass
    out = np.zeros(mesh.n_nodes)
    tri = mesh.is_tri
    for c in range(4):
        sel = ~tri if c == 3 else np.ones(mesh.n_elements, dtype=bool)
        share = np.where(tri, 1.0 / 3.0, 0.25)
        np.add.at(out, mesh.quads[sel, c], (mass * share)[sel])
    return out
