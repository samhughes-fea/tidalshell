"""tidalshell's materials and plies as laminate-constitutive-model cards and laminates.

The value types of :mod:`.materials` are what the deck writers print. Everything computed from
them (reduced stiffness, rotations, ABD) is laminate-constitutive-model's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from laminate_constitutive_model import (
    ElasticProperties3D,
    Laminate,
    MaterialCard,
    StrengthProperties3D,
    integrate_abd,
)
from laminate_constitutive_model import Ply as LaminatePly

from ..core.errors import ParameterError
from ..core.types import FloatArray
from .materials import IsotropicMaterial, Material, OrthotropicMaterial, Ply


def material_card(material: Material) -> MaterialCard:
    """The laminate-constitutive-model card of a structural ply material."""

    def allow(value: float) -> float:
        # stiffness and mass do not use allowables; a missing one is a unit placeholder
        return float(value) if value > 0.0 else 1.0

    # A shell ply is in plane stress: its law reads no through-thickness Poisson's ratio.
    # Leaving them at 0 keeps that law and stays positive definite in 3D for an in-plane
    # ratio of 0.5 and above.
    if isinstance(material, IsotropicMaterial):
        elastic = ElasticProperties3D(
            material.e, material.e, material.e, material.nu, 0.0, 0.0,
            material.g, material.g, material.g)
        strength = StrengthProperties3D(1.0, 1.0, 1.0, 1.0, 1.0)
    elif isinstance(material, OrthotropicMaterial):
        g13 = material.g1z if material.g1z else material.g12
        g23 = material.g2z if material.g2z else material.g12
        elastic = ElasticProperties3D(
            material.e1, material.e2, material.e2, material.nu12, 0.0, 0.0,
            material.g12, g23, g13)
        strength = StrengthProperties3D(
            allow(material.xt), allow(material.xc), allow(material.yt),
            allow(material.yc), allow(material.s))
    else:
        raise ParameterError(f"{material.name} is not a structural ply material")
    return MaterialCard(material.name, elastic, strength, density=material.rho)


def reduced_stiffness(material: Material) -> FloatArray:
    """Plane-stress stiffness (3, 3) in the material axes, order 11, 22, 12."""
    return np.asarray(material_card(material).elastic.reduced_stiffness())


def laminate_of(plies: Sequence[Ply], materials: Mapping[str, Material]) -> Laminate:
    """The laminate of ``plies``, listed bottom to top along its own ``+z``."""
    cards = {name: material_card(materials[name]) for name in {p.material for p in plies}}
    return Laminate([LaminatePly(cards[p.material], p.thickness, p.angle) for p in plies])


def axial_stiffness(laminate: Laminate) -> float:
    """Membrane stiffness per width along x with the curvatures held at zero [N/m]."""
    return float(1.0 / np.linalg.inv(integrate_abd(laminate)[:3, :3])[0, 0])
