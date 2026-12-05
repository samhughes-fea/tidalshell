"""Combined vs dual mid-surface skin/cap section idealisation."""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.composite.laminate import WallLaminate, WallPartition
from tidalshell.composite.materials import LayupDefinition, Ply, PlyRun
from tidalshell.core.laws import ConstantLaw
from tidalshell.kernel.leaves import BoxSDF
from tidalshell.section.skin_cap_split import (
    EI_GJ_THRESHOLD,
    is_reinforcement_layer,
    mid_offsets,
    split_wall_laminate_stacks,
    strip_resultants,
    threshold_exceeded,
)


def test_reinforcement_layer_names() -> None:
    assert is_reinforcement_layer("box_ud_outer_suction")
    assert is_reinforcement_layer("Spar_Cap_SS")
    assert is_reinforcement_layer("HP_CAP_skin_1")
    assert not is_reinforcement_layer("skin")
    assert not is_reinforcement_layer("te_core_suction")
    assert not is_reinforcement_layer("lining")


def test_mid_offsets() -> None:
    out, inward = mid_offsets(np.array([0.01, 0.0]), np.array([0.02, 0.03]))
    np.testing.assert_allclose(out, [0.01, 0.015])
    np.testing.assert_allclose(inward, [0.005, 0.0])


def test_strip_resultants_ea_and_offset_ei() -> None:
    """Two equal-modulus layers: EA matches; split EI is the parallel-axis term."""
    w, e, ts, tc = 1.0, 100.0, 0.01, 0.03
    r = strip_resultants(w, e, ts, e, tc)
    assert r["EA_split"] == pytest.approx(r["EA_combined"])
    assert r["EA_split"] == pytest.approx(e * (ts + tc) * w)
    ys, yc = 0.5 * tc, -0.5 * ts
    y_el = (e * ts * w * ys + e * tc * w * yc) / (e * (ts + tc) * w)
    ei = e * ts * w * (ys - y_el) ** 2 + e * tc * w * (yc - y_el) ** 2
    assert r["EI_split"] == pytest.approx(ei)
    assert r["EI_combined"] == 0.0
    assert r["EI_split"] > 0.0


def test_wall_laminate_split_inside_partition() -> None:
    base = LayupDefinition("skin", (PlyRun(Ply("glass", 0.001, 0.0), 0.0, 10.0),
                                   PlyRun(Ply("glass", 0.001, 45.0), 0.0, 10.0)))
    cap = LayupDefinition("spar_cap", (
        PlyRun(Ply("glass", 0.001, 0.0), 0.0, 10.0),
        PlyRun(Ply("glass", 0.001, 45.0), 0.0, 10.0),
        PlyRun(Ply("glass", 0.005, 0.0), 0.0, 10.0),
    ))
    # footprint and depth: boxes centred at the origin (phi ≤ 0 inside; depth = −phi)
    box = BoxSDF((0.0, 0.0), (0.2, 0.2))
    depth = BoxSDF((0.0, 0.0), (0.2, 0.2))
    part = WallPartition(1, cap, box, depth, ConstantLaw(0.2))
    wall = WallLaminate(base, (part,), ramp_ratio=20.0)
    inside = np.array([[0.0, 0.0, 5.0]])
    outside = np.array([[1.0, 0.0, 5.0]])
    s_in = split_wall_laminate_stacks(wall, inside)[0]
    s_out = split_wall_laminate_stacks(wall, outside)[0]
    assert s_in.skin == base.plies_at(5.0)
    assert s_out.skin == base.plies_at(5.0)
    assert s_out.cap == ()
    assert s_in.t_cap == pytest.approx(0.005)
    assert s_in.t_skin == pytest.approx(0.002)


def test_threshold_helper() -> None:
    small = [{"EI_flap": 1.01, "GJ": 0.99}, {"EI_flap": 1.02, "GJ": 1.01}]
    big = [{"EI_flap": 1.10, "GJ": 1.0}, {"EI_flap": 1.08, "GJ": 0.97}]
    assert threshold_exceeded(small)["exceeded"] == 0.0
    assert threshold_exceeded(big)["exceeded"] == 1.0
    assert pytest.approx(0.03) == EI_GJ_THRESHOLD
