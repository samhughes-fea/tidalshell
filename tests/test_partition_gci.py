"""GCI and Richardson extrapolation of the T5 integral parameters (partition mesher, shell-fem).

The solves are not repeated here. The test recomputes the grid convergence index
from the committed three-mesh series and checks it against the recorded table.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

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
    # with the order fixed at 2 every frequency, the mass and the tip deflections sit
    # inside a 2 % band; the edgewise tip rotation does not
    for name in ("f1_hz", "f2_hz", "f3_hz", "f4_hz", "mass_kg", "tip_defl_flap", "tip_defl_edge",
                 "tip_rot_flap"):
        assert table[name]["gci_fine_p2"] < 0.02, name
    assert table["tip_rot_edge"]["gci_fine_p2"] > 0.02
