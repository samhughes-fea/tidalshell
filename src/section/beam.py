"""Euler-Bernoulli cantilever beam from section properties (independent modal cross-check).

Hermite cubic elements, consistent mass, clamped at the root station. Bending about one
principal axis at a time (bend-bend and bend-twist coupling are neglected), so it brackets
the shell model's first flapwise and edgewise modes rather than reproducing them exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import eigh

from ..core.types import FloatArray


def cantilever_frequencies(z: Sequence[float], ei: Sequence[float], mass: Sequence[float],
                           n_modes: int = 4) -> FloatArray:
    """Natural frequencies [Hz] of a cantilever with stations ``z`` (root first), bending
    stiffness ``ei`` [N m^2] and mass per length ``mass`` [kg/m] (element-wise midpoint)."""
    return cantilever_modes(z, ei, mass, n_modes)[0]


def cantilever_modes(z: Sequence[float], ei: Sequence[float], mass: Sequence[float],
                     n_modes: int = 4) -> tuple[FloatArray, FloatArray]:
    """:func:`cantilever_frequencies` and the mode shapes: ``(n_modes, len(z))`` deflections
    at the stations, each scaled to a tip deflection of +1."""
    zs = np.asarray(z, dtype=np.float64)
    e_i = np.asarray(ei, dtype=np.float64)
    m = np.asarray(mass, dtype=np.float64)
    n = zs.size
    k_g = np.zeros((2 * n, 2 * n))
    m_g = np.zeros((2 * n, 2 * n))
    for i in range(n - 1):
        h = zs[i + 1] - zs[i]
        if h <= 0:
            raise ValueError("stations must increase")
        ei_e = 0.5 * (e_i[i] + e_i[i + 1])
        m_e = 0.5 * (m[i] + m[i + 1])
        k = ei_e / h**3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                    [-12, -6 * h, 12, -6 * h],
                                    [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
        mm = m_e * h / 420 * np.array([[156, 22 * h, 54, -13 * h],
                                       [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                       [54, 13 * h, 156, -22 * h],
                                       [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
        dof = slice(2 * i, 2 * i + 4)
        k_g[dof, dof] += k
        m_g[dof, dof] += mm
    free = slice(2, 2 * n)  # clamp root deflection and slope
    k = min(n_modes, 2 * n - 2)
    w2, vec = eigh(k_g[free, free], m_g[free, free], subset_by_index=(0, k - 1))
    shapes = np.zeros((w2.size, n))
    shapes[:, 1:] = vec[0::2].T  # deflection dofs (the root's is clamped)
    shapes /= shapes[:, -1:]
    return np.asarray(np.sqrt(np.maximum(w2, 0.0)) / (2 * np.pi)), shapes
