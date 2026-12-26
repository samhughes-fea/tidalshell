"""A deck's mesh, properties and load steps as a shell-fem model, for shell-fem's own writers.

Works on any :class:`~tidalshell.mesh.shell.ShellMesh`: the kernel's production mesh or the
Gmsh comparison remesh. Node and element ids are the deck's (1-based). Materials are the cards
the production solver uses (:mod:`tidalshell.composite.laminates`), so every solver sees one
model.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..composite.laminates import material_card
from ..composite.properties import ElementProperties, ShellProperty
from ..mesh.axes import MaterialAxes
from ..mesh.shell import ShellMesh
from ..solvers.runner import SolverError
from .steps import CcxLoadCase


def shell_fem_backends() -> Any:
    """shell-fem's adapters to external programs."""
    try:
        from shell_fem.simulation_runner import backends
    except ImportError as exc:
        raise SolverError("CalculiX decks are written by shell-fem, which is not installed "
                          "(pip install -e .[suite])") from exc
    return backends


def fea_mesh(mesh: ShellMesh, props: ElementProperties, axes: MaterialAxes) -> Any:
    """The shell-fem mesh: a Quad4 or Tri3 per element, its laminate and its material axis."""
    if mesh.ties:
        raise ValueError("CalculiX decks take no RBE3 ties")
    shell_fem_backends()
    from laminate_constitutive_model import FSDTModel
    from shell_fem import FEAMesh

    out = FEAMesh()
    for i, xyz in enumerate(mesh.xyz):
        out.add_node(i + 1, xyz)
    cards = {m.material.name: m.material for m in props.materials}
    laminates = {p.pid: _laminate(p, cards) for p in props.properties}
    kinematics = FSDTModel()
    for e, row in enumerate(mesh.quads):
        nodes = [int(n) + 1 for n in (row[:3] if mesh.is_tri[e] else row)]
        out.add_element(e + 1, nodes, laminates[int(props.element_pid[e])], kinematics,
                        material_axis=axes.x1[e], warn_warping=False)
    return out


def _laminate(prop: ShellProperty, materials: dict[str, Any]) -> Any:
    """The property's stack. Its non-structural mass is spread over the plies' densities."""
    from laminate_constitutive_model import Laminate, Ply

    cards = {name: material_card(materials[name]) for name in {p.material for p in prop.plies}}
    if prop.nsm:
        mass = sum(cards[p.material].density * p.thickness for p in prop.plies)
        share = 1.0 + prop.nsm / mass
        cards = {name: replace(card, density=card.density * share) for name, card in cards.items()}
    plies = [Ply(cards[p.material], p.thickness, p.angle) for p in prop.plies]
    return Laminate(plies, offset=-prop.offset * sum(p.thickness for p in prop.plies))


def root_clamp(mesh: ShellMesh) -> Any:
    """Every node on the first station held in all six freedoms."""
    from shell_fem import BoundaryConditions

    root = np.nonzero(np.abs(mesh.xyz[:, 2] - mesh.stations[0]) < 1e-9)[0] + 1
    return BoundaryConditions().clamp(root.tolist())


def load_case(case: CcxLoadCase) -> Any:
    """One step's loads. Pressure acts along the element normal in both (PLOAD4's sign)."""
    from shell_fem import LoadCase

    out = LoadCase(case.name)
    if case.element_pressure is not None:
        for e, value in zip(*case.element_pressure, strict=True):
            out.add_pressure(float(value), [int(e) + 1])
    if case.gravity is not None:
        g, direction = case.gravity
        out.add_body_load(tuple(g * np.asarray(direction, dtype=np.float64)))
    if case.centrifugal is not None:
        omega, point, axis = case.centrifugal
        out.add_centrifugal(omega, point, axis)
    if case.nodal_forces is not None:
        for node, force in zip(*case.nodal_forces, strict=True):
            for dof in range(3):
                if force[dof]:
                    out.add_nodal_load(int(node) + 1, dof, float(force[dof]))
    return out
