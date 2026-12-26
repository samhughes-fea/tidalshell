"""Ply failure indices from laminate-constitutive-model's criteria, for MAT8 strengths.

The criteria (Tsai-Wu, Tsai-Hill, Hashin and maximum stress) are
laminate-constitutive-model's array exposures. This module gives them what a deck has: a
plane stress state (sigma1, sigma2, tau12) in the ply axes and the MAT8 strengths, some of
which may be missing.

Every criterion returns a **failure index** ``FI = 1 / R``, where ``R`` is the factor by which
the stress state can be scaled before the criterion is reached. ``FI = 1`` is failure and the
criteria are directly comparable. Partial material factors are applied by
:class:`tidalshell.strength.evaluate.FailureEvaluator`.

Allowables are positive magnitudes (MAT8 ``Xt, Xc, Yt, Yc, S``). A missing strength is NaN:
every mode that needs it evaluates to NaN (unrated) and a criterion's index is the largest
of its rated modes, so a material with fibre strengths only is still rated for fibre failure.
Tsai-Wu couples all strengths and is unrated unless all are given; Tsai-Hill needs the shear
strength and the ones of the row's stress signs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from laminate_constitutive_model import (
    StrengthProperties3D,
    hashin_mode_exposures,
    max_stress_mode_exposures,
    tsai_hill_exposure,
    tsai_wu_exposure,
)

from ..composite.materials import OrthotropicMaterial
from ..core.types import FloatArray


@dataclass(frozen=True)
class Allowables:
    xt: float
    xc: float
    yt: float
    yc: float
    s: float

    @classmethod
    def of(cls, material: OrthotropicMaterial) -> Allowables | None:
        """The material's MAT8 allowables with missing (non-positive) ones as NaN, or None
        when it has no strength data at all."""
        v = [x if x > 0.0 else np.nan
             for x in (material.xt, material.xc, material.yt, material.yc, material.s)]
        return cls(*v) if np.isfinite(v).any() else None

    @property
    def complete(self) -> bool:
        return bool(np.isfinite([self.xt, self.xc, self.yt, self.yc, self.s]).all())

    def strength(self, transverse_shear: float | None = None) -> StrengthProperties3D:
        """The strengths as the criteria take them. A missing one is a unit placeholder: the
        caller marks every mode that uses it as unrated."""
        def filled(value: float) -> float:
            return value if np.isfinite(value) else 1.0

        return StrengthProperties3D(filled(self.xt), filled(self.xc), filled(self.yt),
                                    filled(self.yc), filled(self.s), S23=transverse_shear)


def _voigt(stress: FloatArray) -> FloatArray:
    """(n, 3) plane stress as (n, 6) in the order 11, 22, 33, 23, 13, 12."""
    out = np.zeros((len(stress), 6))
    out[:, [0, 1, 5]] = stress
    return out


def _rated(values: FloatArray, *strengths: float) -> FloatArray:
    """``values``, or NaN on every row when a strength they use is missing."""
    return values if np.isfinite(strengths).all() else np.full_like(values, np.nan)


class FailureCriterion(ABC):
    name: str

    @abstractmethod
    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        """Failure index of each mode for each row of ``stress`` (n, 3) = (sigma1, sigma2,
        tau12); a criterion without modes returns its index as one mode."""

    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        """Largest rated mode of each row; NaN where no mode is rated."""
        return np.asarray(np.fmax.reduce(list(self.modes(stress, allow).values())))


class MaxStress(FailureCriterion):
    name = "max_stress"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        """Per row the strength of the stress sign; NaN where that strength is missing."""
        f = max_stress_mode_exposures(_voigt(stress), allow.strength())

        def by_sign(k: int, axis: str, tension: float, compression: float) -> FloatArray:
            return np.where(stress[:, k] >= 0, _rated(f[f"{axis}t"], tension),
                            _rated(f[f"{axis}c"], compression))

        return {"fibre": by_sign(0, "s11", allow.xt, allow.xc),
                "matrix": by_sign(1, "s22", allow.yt, allow.yc),
                "shear": _rated(f["t12"], allow.s)}


class TsaiHill(FailureCriterion):
    """Tsai-Hill, with the tension or compression strength chosen by the sign of each stress."""

    name = "tsai_hill"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        """NaN on the rows whose stress signs call for a missing strength."""
        used = (np.where(stress[:, 0] >= 0, allow.xt, allow.xc)
                + np.where(stress[:, 1] >= 0, allow.yt, allow.yc) + allow.s)
        f = tsai_hill_exposure(_voigt(stress), allow.strength())
        return {self.name: np.where(np.isfinite(used), f, np.nan)}


@dataclass(frozen=True)
class TsaiWu(FailureCriterion):
    """Tsai-Wu with the normalised interaction ``f12`` (F12 = f12 sqrt(F11 F22));
    -0.5 is the usual default (Tsai and Hahn) when biaxial test data are absent."""

    f12: float = -0.5
    name: str = "tsai_wu"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        f = tsai_wu_exposure(_voigt(stress), allow.strength(), self.f12)
        return {self.name: f if allow.complete else np.full_like(f, np.nan)}


@dataclass(frozen=True)
class Hashin(FailureCriterion):
    """Hashin (1980), four modes. ``transverse_shear`` is the transverse (2-3) shear strength
    used by matrix compression; MAT8 has no such field, so it defaults to the in-plane shear
    strength S (an assumption, recorded in the acceptance gates)."""

    transverse_shear: float | None = None
    name: str = "hashin"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        f = hashin_mode_exposures(_voigt(stress), allow.strength(self.transverse_shear))
        return {"fibre_tension": _rated(f["FT"], allow.xt, allow.s),
                "fibre_compression": _rated(f["FC"], allow.xc),
                "matrix_tension": _rated(f["MT"], allow.yt, allow.s),
                "matrix_compression": _rated(f["MC"], allow.yc, allow.s)}


def default_criteria() -> tuple[FailureCriterion, ...]:
    """The project's criteria: Tsai-Wu, Tsai-Hill, Hashin and maximum stress."""
    return (TsaiWu(), TsaiHill(), Hashin(), MaxStress())
