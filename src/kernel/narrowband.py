"""Narrow-band adaptive evaluation.

A coarse lattice is evaluated first; only coarse cells that may contain the zero level set
(``min |phi_corner| <= safety * diagonal``, valid for 1-Lipschitz fields) are refined to
the fine lattice. Fine nodes live on one global integer lattice, so neighbouring refined
cells share nodes and edges exactly — extracted curves are crack-free.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.geometry import Bounds2D
from ..core.types import AnyArray, FloatArray

Field = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class NarrowBandSamples2D:
    """Sparse fine-lattice samples around the zero level set."""

    x0: float
    y0: float
    h: float
    nx: int
    ny: int
    keys: AnyArray  # sorted linear node indices i * ny + j (int64)
    phi: FloatArray  # field value per key
    cells: AnyArray  # (K, 2) int64 lower-left fine indices of active cells

    def node_xy(self, i: AnyArray, j: AnyArray) -> FloatArray:
        return np.column_stack([self.x0 + i * self.h, self.y0 + j * self.h])

    def value(self, i: AnyArray, j: AnyArray) -> FloatArray:
        k = np.searchsorted(self.keys, i.astype(np.int64) * self.ny + j)
        return self.phi[k]

    @property
    def n_evaluations(self) -> int:
        return int(self.keys.size)


class NarrowBand2D:
    """Two-level narrow-band sampler."""

    def __init__(self, coarse_factor: int = 8, safety: float = 1.5) -> None:
        if coarse_factor < 1:
            raise ValueError("coarse_factor must be >= 1")
        self.coarse_factor = coarse_factor
        self.safety = safety

    def sample(self, field: Field, bounds: Bounds2D, h: float) -> NarrowBandSamples2D:
        cf = self.coarse_factor
        hc = cf * h
        ncx = max(1, int(np.ceil((bounds.xmax - bounds.xmin) / hc)))
        ncy = max(1, int(np.ceil((bounds.ymax - bounds.ymin) / hc)))
        nx, ny = ncx * cf + 1, ncy * cf + 1
        ci, cj = np.meshgrid(np.arange(ncx + 1), np.arange(ncy + 1), indexing="ij")
        cxy = np.column_stack([bounds.xmin + ci.ravel() * hc, bounds.ymin + cj.ravel() * hc])
        cphi = np.abs(field(cxy)).reshape(ncx + 1, ncy + 1)
        corner_min = np.minimum.reduce([cphi[:-1, :-1], cphi[1:, :-1], cphi[:-1, 1:],
                                        cphi[1:, 1:]])
        flagged = np.argwhere(corner_min <= self.safety * hc * np.sqrt(2.0))
        if flagged.size == 0:
            empty = np.zeros(0, dtype=np.int64)
            return NarrowBandSamples2D(bounds.xmin, bounds.ymin, h, nx, ny, empty,
                                       np.zeros(0), np.zeros((0, 2), dtype=np.int64))
        off = np.arange(cf + 1)
        oi, oj = np.meshgrid(off, off, indexing="ij")
        ni = (flagged[:, 0, None] * cf + oi.ravel()[None, :]).ravel()
        nj = (flagged[:, 1, None] * cf + oj.ravel()[None, :]).ravel()
        keys = np.unique(ni.astype(np.int64) * ny + nj)
        ki, kj = keys // ny, keys % ny
        phi = field(np.column_stack([bounds.xmin + ki * h, bounds.ymin + kj * h]))
        coff = np.arange(cf)
        qi, qj = np.meshgrid(coff, coff, indexing="ij")
        cells = np.column_stack([
            (flagged[:, 0, None] * cf + qi.ravel()[None, :]).ravel(),
            (flagged[:, 1, None] * cf + qj.ravel()[None, :]).ravel(),
        ]).astype(np.int64)
        return NarrowBandSamples2D(bounds.xmin, bounds.ymin, h, nx, ny, keys, phi, cells)
