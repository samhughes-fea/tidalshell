"""Shell mesh quality, material axes, and quadratic edge helpers."""

from .axes import ChordDirections, MaterialAxes, MaterialAxisCalculator
from .edges import planes, straighten_folded_midsides, unique_edges
from .quality import ASPECT_GATE, QualityMetrics, aspect_warnings, quality
from .shell import RIB_BRANCH, ShellMesh

__all__ = [
    "ASPECT_GATE",
    "RIB_BRANCH",
    "ChordDirections",
    "MaterialAxes",
    "MaterialAxisCalculator",
    "QualityMetrics",
    "ShellMesh",
    "aspect_warnings",
    "planes",
    "quality",
    "straighten_folded_midsides",
    "unique_edges",
]
