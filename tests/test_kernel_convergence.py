"""T5: the mesh-convergence gate on the recorded kernel and Gmsh series.

The solves are not repeated here. The test recomputes the 2 % rule from the
committed series and checks the recorded flags against that recomputation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kernel_convergence as gate

_DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "kernel_convergence.json"
_FLAGS = (
    "kernel_freq_gate",
    "kernel_compliance_gate",
    "kernel_matches_gmsh_freq",
    "kernel_matches_gmsh_compliance",
)


def test_recorded_flags_match_the_two_percent_rule() -> None:
    data = json.loads(_DATA.read_text())
    assert data["target_h_m"] == 0.04
    assert data["factors"] == [1.0, 0.7, 0.5]
    assert [row["name"] for row in data["cases"]] == ["x1", "x0.7", "x0.5"]
    for row in data["cases"]:
        assert row["kernel"]["mesher"] == "kernel"
        assert row["gmsh"]["mesher"] == "gmsh"
    assert gate.THRESHOLD == 0.02
    report = gate.evaluate(data["cases"])
    assert report["threshold"] == 0.02
    for key in _FLAGS:
        assert report[key] == data["gate"][key]
    # the two finest levels miss the gate; the recorded flags have to say so
    assert report["kernel_freq_gate"] == "met"
    assert report["kernel_compliance_gate"] == "not met"
    assert report["kernel_matches_gmsh_freq"] == "not met"
    assert report["kernel_matches_gmsh_compliance"] == "not met"
