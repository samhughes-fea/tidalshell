"""Plane-stress ply failure criteria: Tsai-Wu, Tsai-Hill, Hashin and maximum stress.

Every criterion returns a **failure index** ``FI = 1 / R``, where ``R`` is the strength ratio:
the factor by which the ply stress state (sigma1, sigma2, tau12 in the ply material axes) can
be scaled before the criterion is reached. ``FI = 1`` is failure and the four criteria are
directly comparable; for quadratic criteria with linear terms (Tsai-Wu, Hashin matrix
compression) this differs from the value of the criterion's left-hand side. Partial
material factors are applied by :class:`tidalshell.strength.evaluate.FailureEvaluator`.

Allowables are positive magnitudes (MAT8 ``Xt, Xc, Yt, Yc, S``). A missing strength is NaN:
every mode that needs it evaluates to NaN (unrated) and a criterion's index is the largest
of its rated modes, so a material with fibre strengths only is still rated for fibre failure.
Criteria that couple all strengths (Tsai-Wu, Tsai-Hill) are unrated unless all are given.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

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


def _max_rated(modes: dict[str, FloatArray]) -> FloatArray:
    """Largest rated (non-NaN) mode per row; NaN where no mode is rated."""
    return np.asarray(np.fmax.reduce(np.column_stack(list(modes.values())), axis=1))


def _ratio_quadratic(a: FloatArray, b: FloatArray) -> FloatArray:
    """FI = 1/R for a R^2 + b R = 1 (a >= 0): the positive root, written so that a = 0 and
    b <= 0 give FI = 0 (no failure along this load path) without dividing by zero."""
    return 0.5 * (b + np.sqrt(b * b + 4.0 * a))


class FailureCriterion(ABC):
    name: str

    @abstractmethod
    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        """Failure index of each row of ``stress`` (n, 3) = (sigma1, sigma2, tau12)."""

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        """Per-mode indices (criteria without modes return their index as one mode)."""
        return {self.name: self.index(stress, allow)}


class MaxStress(FailureCriterion):
    name = "max_stress"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        """Per row the strength of the stress sign; NaN where that strength is missing."""
        s1, s2, t = stress.T
        return {"fibre": np.where(s1 >= 0, s1 / allow.xt, -s1 / allow.xc),
                "matrix": np.where(s2 >= 0, s2 / allow.yt, -s2 / allow.yc),
                "shear": np.abs(t) / allow.s}

    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        return _max_rated(self.modes(stress, allow))


class TsaiHill(FailureCriterion):
    """Tsai-Hill with the tension or compression strength chosen by the sign of each normal
    stress (Azzi-Tsai form). Homogeneous of degree two, so FI = sqrt(left-hand side)."""

    name = "tsai_hill"

    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        s1, s2, t = stress.T
        x = np.where(s1 >= 0, allow.xt, allow.xc)
        y = np.where(s2 >= 0, allow.yt, allow.yc)
        h = (s1 / x) ** 2 - s1 * s2 / x**2 + (s2 / y) ** 2 + (t / allow.s) ** 2
        return np.sqrt(np.maximum(h, 0.0))


@dataclass(frozen=True)
class TsaiWu(FailureCriterion):
    """Tsai-Wu with the normalised interaction ``f12`` (F12 = f12 sqrt(F11 F22));
    -0.5 is the usual default (Tsai and Hahn) when biaxial test data are absent."""

    f12: float = -0.5
    name: str = "tsai_wu"

    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        s1, s2, t = stress.T
        f1 = 1.0 / allow.xt - 1.0 / allow.xc
        f2 = 1.0 / allow.yt - 1.0 / allow.yc
        f11 = 1.0 / (allow.xt * allow.xc)
        f22 = 1.0 / (allow.yt * allow.yc)
        f66 = 1.0 / allow.s**2
        f12 = self.f12 * np.sqrt(f11 * f22)
        a = f11 * s1**2 + f22 * s2**2 + f66 * t**2 + 2.0 * f12 * s1 * s2
        b = f1 * s1 + f2 * s2
        return _ratio_quadratic(a, b)


@dataclass(frozen=True)
class Hashin(FailureCriterion):
    """Hashin (1980), plane stress, four modes. ``transverse_shear`` is the transverse
    (2-3) shear strength used by matrix compression; MAT8 has no such field, so it defaults
    to the in-plane shear strength S (an assumption, recorded in the acceptance gates)."""

    transverse_shear: float | None = None
    name: str = "hashin"

    def modes(self, stress: FloatArray, allow: Allowables) -> dict[str, FloatArray]:
        s1, s2, t = stress.T
        st = self.transverse_shear or allow.s
        tau = (t / allow.s) ** 2
        zero = np.zeros_like(s1)
        fibre_t = np.where(s1 >= 0, np.sqrt((s1 / allow.xt) ** 2 + tau), zero)
        fibre_c = np.where(s1 < 0, -s1 / allow.xc, zero)
        matrix_t = np.where(s2 >= 0, np.sqrt((s2 / allow.yt) ** 2 + tau), zero)
        a = (s2 / (2.0 * st)) ** 2 + tau
        b = ((allow.yc / (2.0 * st)) ** 2 - 1.0) * s2 / allow.yc
        matrix_c = np.where(s2 < 0, _ratio_quadratic(a, b), zero)
        out = {"fibre_tension": fibre_t, "fibre_compression": fibre_c,
               "matrix_tension": matrix_t, "matrix_compression": matrix_c}
        # a mode is unrated (NaN) on every row when a strength it uses is missing, also on
        # rows where its stress sign makes it inactive (the zero branch)
        needs = {"fibre_tension": (allow.xt, allow.s), "fibre_compression": (allow.xc,),
                 "matrix_tension": (allow.yt, allow.s),
                 "matrix_compression": (allow.yc, allow.s, st)}
        return {k: (v if np.isfinite(needs[k]).all() else np.full_like(v, np.nan))
                for k, v in out.items()}

    def index(self, stress: FloatArray, allow: Allowables) -> FloatArray:
        return _max_rated(self.modes(stress, allow))


def default_criteria() -> tuple[FailureCriterion, ...]:
    """The project's criteria: Tsai-Wu, Tsai-Hill, Hashin and maximum stress."""
    return (TsaiWu(), TsaiHill(), Hashin(), MaxStress())
