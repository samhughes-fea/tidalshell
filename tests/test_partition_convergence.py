"""T5 on the partition mesher solved by shell-fem: the 2 % rule on the recorded series.

The solves are not repeated here. The test recomputes the gate from the committed
series and checks the recorded flags against that recomputation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import partition_convergence as series

_DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "partition_convergence.json"


def test_recorded_flags_match_the_two_percent_rule() -> None:
    data = json.loads(_DATA.read_text())
    assert data["mesher"] == "partition"
    assert data["solver"] == "shell-fem"
    assert data["target_h_m"] == 0.08
    assert data["factors"] == [1.0, 0.7, 0.5]
    assert [row["name"] for row in data["cases"]] == ["x1", "x0.7", "x0.5"]
    report = series.evaluate(data["cases"])
    assert report["threshold"] == 0.02
    assert report["freq_gate"] == data["gate"]["freq_gate"]
    assert report["compliance_gate"] == data["gate"]["compliance_gate"]
    # frequencies settle; pointwise compliance on the root transition does not
    assert report["freq_gate"] == "met"
    assert report["compliance_gate"] == "not met"
    last = report["steps"][-1]
    assert last["compliance"]["flap_median"] < 0.02
    assert last["compliance"]["edge_median"] < 0.02
