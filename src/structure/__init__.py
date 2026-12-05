"""Domain-free thin-walled structure model (implicit contributions -> structure DAG)."""

from .model import (
    PRIORITY,
    BranchContribution,
    BranchField,
    BuildContext,
    Contribution,
    FeatureBuilder,
    FeatureRegistry,
    FeatureTable,
    RegionContribution,
    RibContribution,
    StructureAssembler,
    StructureDag,
    SweptBody,
    WallContribution,
    WallFields,
    wall_fields,
)

__all__ = [
    "PRIORITY",
    "BranchContribution",
    "BranchField",
    "BuildContext",
    "Contribution",
    "FeatureBuilder",
    "FeatureRegistry",
    "FeatureTable",
    "RegionContribution",
    "RibContribution",
    "StructureAssembler",
    "StructureDag",
    "SweptBody",
    "WallContribution",
    "WallFields",
    "wall_fields",
]
