"""Materials as laminate-constitutive-model cards, one conversion for every shell solver."""

from __future__ import annotations

from typing import Any

from ..solvers.runner import SolverError
from .materials import IsotropicMaterial, Material, OrthotropicMaterial


def material_card(material: Material) -> Any:
    """The card of a deck material; shell-fem and its deck writers take these."""
    from laminate_constitutive_model.laminate_materials import MaterialCard
    from laminate_constitutive_model.laminate_materials_3d import (
        ElasticProperties3D,
        StrengthProperties3D,
    )

    def allow(value: float) -> float:
        # the native solver does not use allowables; a missing one is a unit placeholder
        return float(value) if value > 0.0 else 1.0

    if isinstance(material, IsotropicMaterial):
        elastic = ElasticProperties3D.isotropic(material.e, material.nu)
        strength = StrengthProperties3D(1.0, 1.0, 1.0, 1.0, 1.0)
    elif isinstance(material, OrthotropicMaterial):
        g13 = material.g1z if material.g1z else material.g12
        g23 = material.g2z if material.g2z else material.g12
        # MAT8 has no through-thickness Poisson. Leaving it at 0 keeps the
        # plane-stress law and stays positive definite for nu12 above 0.5.
        elastic = ElasticProperties3D(
            material.e1, material.e2, material.e2, material.nu12, 0.0, 0.0,
            material.g12, g23, g13)
        strength = StrengthProperties3D(
            allow(material.xt), allow(material.xc), allow(material.yt),
            allow(material.yc), allow(material.s))
    else:
        raise SolverError(f"{material.name} is not a structural ply material")
    return MaterialCard(material.name, elastic, strength, density=material.rho)
