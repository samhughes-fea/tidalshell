"""Composite materials, laminates and their assignment to the shell model."""

from .laminates import axial_stiffness, laminate_of, material_card, reduced_stiffness
from .layups import Layup, LayupLibrary, book_ply, ply_book
from .materials import IsotropicMaterial, Material, NonStructuralMaterial, OrthotropicMaterial, Ply
from .properties import ElementProperties, MaterialCard, ShellProperty, density_as_nsm

__all__ = [
    "ElementProperties", "IsotropicMaterial", "Layup", "LayupLibrary", "Material", "MaterialCard",
    "NonStructuralMaterial", "OrthotropicMaterial", "Ply", "ShellProperty", "axial_stiffness",
    "book_ply", "density_as_nsm", "laminate_of", "material_card", "ply_book", "reduced_stiffness",
]
