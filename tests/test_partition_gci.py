"""GCI and Richardson extrapolation of the T5 integral parameters (partition mesher, shell-fem).

The solves are not repeated here. The test recomputes the grid convergence index
from the committed three-mesh series and checks it against the recorded table.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import partition_convergence as series

_DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "partition_gci.json"


def test_recorded_gci_matches_the_three_meshes() -> None:
    pytest.importorskip("shell_fem.processing.diagnostics")
    data = json.loads(_DATA.read_text())
    assert data["target_h_m"] == 0.08
    assert data["factors"] == [2.0, 1.0, 0.5]
    recorded = data["gate"]["gci"]
    table = series.gci_table(data["cases"])
    assert set(table) == set(recorded)
    for name, row in table.items():
        for key in ("order", "extrapolated", "gci_fine", "extrapolated_p2", "gci_fine_p2"):
            assert math.isclose(row[key], recorded[name][key], rel_tol=1e-9), (name, key)
    # with the order fixed at 2 every parameter sits inside a 2 % band
    for name, row in table.items():
        assert row["gci_fine_p2"] < 0.02, name


def test_tip_edge_gives_each_node_its_share_of_the_wall_length() -> None:
    # a unit square tube one element long, its tip closed by a rib with an inner node;
    # one side of the tip has an extra node, a quarter of the way along
    ring = [(0.0, 0.0), (0.25, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    nodes = [(x, y, z) for z in (0.0, 1.0) for x, y in ring] + [(0.5, 0.5, 1.0)]
    n = len(ring)
    walls = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    rib = [(n + i, n + (i + 1) % n, 2 * n) for i in range(n)]
    part = SimpleNamespace(nodes=np.array(nodes), elements=[*walls, *rib],
                           surface=["skin"] * len(walls) + ["rib"] * len(rib))

    tip, length = series.tip_edge(part)

    assert tip.tolist() == [5, 6, 7, 8, 9]
    np.testing.assert_allclose(length, [0.625, 0.5, 0.875, 1.0, 1.0])
    np.testing.assert_allclose(length.sum(), 4.0)
