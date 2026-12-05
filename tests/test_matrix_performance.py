"""The matrix run writes the stage tree. The fixture does not solve a blade."""

from __future__ import annotations

import json
from pathlib import Path

from tidalshell.results.limit_state_reports import write_limit_state_reports
from tidalshell.results.limit_states import record_tracks
from tidalshell.results.matrix_run import MatrixRun
from tidalshell.stage_log import StageReport, fold_reports


def test_reports_write_the_collected_tree_beside_the_six(tmp_path: Path) -> None:
    parent = StageReport(
        "shell_fem", "shell_buckling", 3.0, None, 0, 10.0, 2.5, {"free_dof": 12})
    nested = StageReport(
        "shell_fem", "factor", 1.0, "stage failed", 1, 10.1, 0.8, {"solver": "scipy-sparse"})
    folded = fold_reports((parent, nested))
    assert folded == {"shell_buckling": 3.0}
    assert "factor" not in folded
    run = _run("fixture")
    run.timings = {"cases": {}, "shell_buckling": folded["shell_buckling"], "total": 3.0}
    run.stage_reports = (_row(parent), _row(nested))
    run.run_header = {"python": "3.12.3", "cpu_count": None, "revisions": {}}
    docs = tmp_path / "docs"
    written = write_limit_state_reports(run.dump(tmp_path / "run.json"), docs, tmp_path / "media")
    assert set(written) == {
        "blade", "deflection", "strength", "stability", "fatigue", "executive", "performance",
    }
    assert written["performance"] == docs / "fixture-performance.md"
    assert written["performance"].parent == written["executive"].parent
    text = written["performance"].read_text(encoding="utf-8")
    assert "| python | 3.12.3 |" in text
    assert "cpu_count" not in text
    assert (
        "| shell_buckling | shell_fem | 0 | 3.000000 | 2.500000 | free_dof=12 |  |"
    ) in text
    assert (
        "|   factor | shell_fem | 1 | 1.000000 | 0.800000 | solver=scipy-sparse | stage failed |"
    ) in text
    loaded = MatrixRun.load(tmp_path / "run.json")
    assert loaded.timings == run.timings
    assert loaded.timings is not None
    assert "factor" not in loaded.timings
    assert "cpu_seconds" not in json.dumps(loaded.timings)
    lowered = text.lower()
    assert "partial" not in lowered
    assert "s-n" not in lowered
    assert "hz" not in lowered


def test_record_tracks_keeps_the_tree_and_the_folded_totals(tmp_path: Path) -> None:
    run = _run("parked")
    record_tracks(run, shell=None, beam=None, hub=None, blade_length_m=1.0)
    timings = run.timings
    assert isinstance(timings, dict)
    assert isinstance(timings["fatigue"], float)
    assert timings["fatigue"] >= 0.0
    stored = run.stage_reports
    assert stored is not None
    fatigue = next(item for item in stored if item["stage"] == "fatigue")
    assert fatigue["package"] == "tidalshell"
    assert fatigue["depth"] == 0
    assert isinstance(fatigue["cpu_seconds"], float)
    assert fatigue["cpu_seconds"] >= 0.0
    assert fatigue["error"] is None
    assert "depth" not in timings
    docs = tmp_path / "docs"
    written = write_limit_state_reports(run.dump(tmp_path / "run.json"), docs, tmp_path / "media")
    text = written["performance"].read_text(encoding="utf-8")
    assert "| fatigue | tidalshell | 0 |" in text
    assert "| Stage | Package | Depth | Seconds | CPU seconds | Measures | Error |" in text
    assert written["performance"].parent == written["blade"].parent


def _run(blade: str) -> MatrixRun:
    shape = {"z_m": [0.0, 1.0], "chord_m": [1.0, 0.4], "twist_deg": [0.0, 0.0],
             "aerofoil": ["root", "tip"]}
    return MatrixRun(
        blade, "tidal", "toy", "template.yaml", "rotor.yaml", 0.0, 0.0, 1025.0, 2, 0.0,
        shape, {}, (), (), ())


def _row(item: StageReport) -> dict[str, object]:
    return {
        "package": item.package,
        "stage": item.stage,
        "depth": item.depth,
        "seconds": item.seconds,
        "cpu_seconds": item.cpu_seconds,
        "measures": dict(item.measures),
        "error": item.error,
        "started": item.started,
    }
