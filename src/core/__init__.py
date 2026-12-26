"""Core value types, spanwise laws, abstract interfaces and errors."""

from .errors import ParameterError, TidalShellError
from .features import FeatureTable
from .interfaces import LoadCaseSource, PartitionedShellMesh, PolarProvider, ShellGeometry, Subcase
from .laws import ConstantLaw, ScaledLaw, TableLaw, ZLaw
from .paths import LawPath, section_x_axis
from .types import AnyArray, FeatureClass, FloatArray, IntArray, JunctionPolicy

__all__ = [
    "AnyArray", "ConstantLaw", "FeatureClass", "FeatureTable", "FloatArray", "IntArray",
    "JunctionPolicy", "LawPath", "LoadCaseSource", "ParameterError", "PartitionedShellMesh",
    "PolarProvider", "ScaledLaw", "ShellGeometry", "Subcase", "TableLaw", "TidalShellError", "ZLaw",
    "section_x_axis",
]
