"""Immutable value objects shared across the package."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]
BoolArray = NDArray[np.bool_]
#: Arrays whose dtype varies (index arrays, masks) where a precise dtype adds no safety.
AnyArray = NDArray[Any]

class FeatureClass(StrEnum):
    """Structural feature taxonomy."""

    SKIN = "skin"
    SPAR_CAP = "spar_cap"
    WEB = "web"
    RIB = "rib"
    STRINGER = "stringer"
    CORE = "core"
    BONDLINE = "bondline"

    @property
    def is_wall(self) -> bool:
        """True for features that form the outer laminate wall."""
        return self in (FeatureClass.SKIN, FeatureClass.SPAR_CAP)


class JunctionPolicy(StrEnum):
    """How a branch feature connects to the wall it meets."""

    SHARED = "shared"  # one shared node (conformal)
    TIED = "tied"  # duplicated node tied with an RBE3


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One structural member: its id in the feature table, its class and its laminate."""

    id: int
    name: str
    feature_class: FeatureClass
    layup: str
    priority: int
    junction: JunctionPolicy = JunctionPolicy.SHARED
