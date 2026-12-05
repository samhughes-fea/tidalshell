"""Thin-walled closed sections in both solvers against beam theory.

This is the check that exposed the CalculiX rigid-link defect (see tidalshell.export.ccx):
the tube is smooth (no knots), so any departure from beam theory is a formulation or fixture
problem, not geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from tidalshell.solvers.runner import CcxRunner, MystranRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import closed_section_benchmark as bench

pytestmark = [pytest.mark.solver,
              pytest.mark.skipif(not (MystranRunner().available and CcxRunner().available),
                                 reason="MYSTRAN and CalculiX needed")]


@pytest.mark.slow
@pytest.mark.parametrize("make", [bench.tube, bench.box], ids=["tube", "box"])
def test_closed_section_cantilever(tmp_path: Path, make) -> None:  # type: ignore[no-untyped-def]
    sec = make()
    res = bench.run(sec, tmp_path)
    th = res["theory"]
    for solver in ("mystran", "calculix"):
        r = res[solver]
        assert r["gravity_tip_y"] == pytest.approx(th["gravity_tip_y"], rel=0.015), solver
        assert r["rot_mx"] == pytest.approx(th["rot_mx"], rel=0.015), solver
        assert r["rot_my"] == pytest.approx(th["rot_my"], rel=0.015), solver
        bending = sorted([*th["f_bend_y"][:1], *th["f_bend_x"][:1]])
        assert r["freqs"][:2] == pytest.approx(bending, rel=0.015), solver
    # the two solvers agree more closely with each other than with beam theory
    np.testing.assert_allclose(res["calculix"]["freqs"][:4], res["mystran"]["freqs"][:4],
                               rtol=0.003)
    # MYSTRAN reacts the full PLOAD4 resultant
    np.testing.assert_allclose(res["mystran"]["pressure_reaction"],
                               -np.asarray(res["pressure_resultant"]), atol=1e-6 * 3000)
