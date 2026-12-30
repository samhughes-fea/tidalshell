"""Mass of a shell mesh, lumped at its nodes."""

from __future__ import annotations

import numpy as np

from ..composite import ElementProperties
from ..core import AnyArray
from .shell import ShellMesh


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
