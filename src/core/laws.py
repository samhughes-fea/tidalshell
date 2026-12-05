"""Spanwise laws: vectorised functions of the spanwise coordinate z.

Every implicit leaf takes its dimensions as laws so that one DAG describes the whole blade
("fields as functions of z"). Laws are small picklable objects, never lambdas, so DAGs can
be shipped to worker processes and hashed for caching.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from .types import FloatArray


class ZLaw(ABC):
    """A scalar quantity as a function of the spanwise coordinate.

    Subclasses implement :meth:`_eval`. Section-plane batches (all z equal, the common case)
    are evaluated once and broadcast.
    """

    def __call__(self, z: FloatArray) -> FloatArray:
        """Evaluate the law at each z (same shape as ``z``)."""
        zz = np.asarray(z, dtype=np.float64)
        if zz.size > 1:
            flat = zz.ravel()
            if flat[0] == flat.min() == flat.max():
                return np.full(zz.shape, self._eval(flat[:1])[0])
        return self._eval(zz)

    @abstractmethod
    def _eval(self, z: FloatArray) -> FloatArray:
        """Evaluate at arbitrary z."""

    def scalar(self, z: float) -> float:
        """Evaluate at a single station."""
        return float(self(np.asarray([z], dtype=np.float64))[0])


class ConstantLaw(ZLaw):
    """A constant value."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def _eval(self, z: FloatArray) -> FloatArray:
        return np.full(np.shape(z), self.value, dtype=np.float64)

    def __repr__(self) -> str:
        return f"ConstantLaw({self.value})"


class TableLaw(ZLaw):
    """Monotone (PCHIP) or linear interpolation of tabulated knots, clamped at the ends."""

    def __init__(self, z: Sequence[float], values: Sequence[float], kind: str = "pchip") -> None:
        zk = np.asarray(z, dtype=np.float64)
        vk = np.asarray(values, dtype=np.float64)
        if zk.ndim != 1 or zk.shape != vk.shape or zk.size == 0:
            raise ValueError("TableLaw needs matching 1-D knot arrays")
        order = np.argsort(zk)
        self.z = zk[order]
        self.values = vk[order]
        if kind not in ("pchip", "linear"):
            raise ValueError(f"unknown interpolation kind {kind!r}")
        self.kind = kind
        self._interp = (
            PchipInterpolator(self.z, self.values, extrapolate=False)
            if kind == "pchip" and self.z.size >= 2
            else None
        )

    def _eval(self, z: FloatArray) -> FloatArray:
        zc = np.clip(np.asarray(z, dtype=np.float64), self.z[0], self.z[-1])
        if self.z.size == 1:
            return np.full(zc.shape, self.values[0])
        if self._interp is not None:
            return np.asarray(self._interp(zc), dtype=np.float64)
        return np.interp(zc, self.z, self.values)

    def __repr__(self) -> str:
        return f"TableLaw(z={self.z.tolist()}, values={self.values.tolist()}, kind={self.kind!r})"


class ScaledLaw(ZLaw):
    """``factor * law(z) + shift``."""

    def __init__(self, law: ZLaw, factor: float = 1.0, shift: float = 0.0) -> None:
        self.law = law
        self.factor = float(factor)
        self.shift = float(shift)

    def _eval(self, z: FloatArray) -> FloatArray:
        return self.factor * self.law(z) + self.shift


class ProductLaw(ZLaw):
    """Product of two laws."""

    def __init__(self, a: ZLaw, b: ZLaw) -> None:
        self.a = a
        self.b = b

    def _eval(self, z: FloatArray) -> FloatArray:
        return self.a(z) * self.b(z)


class ChordOffsetLaw(ZLaw):
    """Section-local x of a chord fraction measured from the pitch axis: ``(f - pa) * c``."""

    def __init__(self, fraction: ZLaw, pitch_axis: ZLaw, chord: ZLaw) -> None:
        self.fraction = fraction
        self.pitch_axis = pitch_axis
        self.chord = chord

    def _eval(self, z: FloatArray) -> FloatArray:
        return (self.fraction(z) - self.pitch_axis(z)) * self.chord(z)


def as_law(value: float | ZLaw) -> ZLaw:
    """Promote a scalar to a :class:`ConstantLaw`."""
    return value if isinstance(value, ZLaw) else ConstantLaw(float(value))
