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

#: Metadata index meaning "no feature" (outside every structural region).
NO_FEATURE: int = -1


@dataclass(frozen=True, slots=True)
class FieldSample:
    """Result of evaluating an implicit node on a batch of points.

    ``phi`` is the signed distance (negative inside), ``meta`` the winning feature index.
    Both arrays have the same length as the evaluated point batch.
    """

    phi: FloatArray
    meta: IntArray

    def __post_init__(self) -> None:
        if self.phi.shape != self.meta.shape:
            raise ValueError(f"phi {self.phi.shape} and meta {self.meta.shape} shapes differ")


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
    """Metadata propagated through the DAG for one structural feature."""

    id: int
    name: str
    feature_class: FeatureClass
    layup: str
    priority: int
    junction: JunctionPolicy = JunctionPolicy.SHARED
