from __future__ import annotations

import numpy as np
import pytest

from tidalshell.section.beam import cantilever_frequencies, cantilever_modes

# roots of 1 + cos(bL) cosh(bL) = 0 (uniform Euler-Bernoulli cantilever)
BETA_L = (1.8751040687, 4.6940911330)


def _analytic_shape(beta_l: float, x: np.ndarray) -> np.ndarray:
    b = beta_l * x
    sigma = (np.cosh(beta_l) + np.cos(beta_l)) / (np.sinh(beta_l) + np.sin(beta_l))
    w = np.cosh(b) - np.cos(b) - sigma * (np.sinh(b) - np.sin(b))
    return w / w[-1]


def test_uniform_cantilever_matches_the_analytic_modes() -> None:
    length, ei, m = 10.0, 2.0e6, 50.0
    z = np.linspace(0.0, length, 41)
    f, shapes = cantilever_modes(z, np.full(z.size, ei), np.full(z.size, m), 2)
    exact = [bl**2 / (2 * np.pi) * np.sqrt(ei / (m * length**4)) for bl in BETA_L]
    assert f == pytest.approx(exact, rel=1e-4)
    for k, bl in enumerate(BETA_L):
        assert shapes[k] == pytest.approx(_analytic_shape(bl, z / length), abs=1e-4)
    assert cantilever_frequencies(z, np.full(z.size, ei), np.full(z.size, m), 2) \
        == pytest.approx(f)
