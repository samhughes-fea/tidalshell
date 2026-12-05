"""The performance report is written from a collected record, not from a new solve."""

from __future__ import annotations

from pathlib import Path

import shell_fem.simulation_runner.buckling.buckling_simulation as shell_buckling
import shell_fem.simulation_runner.buckling.linear_buckling_simulation as shell_linear_buckling

from tidalshell.results.performance import write_performance_report
from tidalshell.stage_log import RunHeader, StageReport


def test_writer_records_the_tree_and_a_failed_stage(tmp_path: Path) -> None:
    reports = (
        StageReport(
            "shell_fem", "shell_static", 1.2, None, 0, 10.0, 1.1,
            {"free_dof": 40, "solver": "scipy-sparse"},
        ),
        StageReport("shell_fem", "factor", 0.8, None, 1, 10.1, 0.7, {"free_dof": 40}),
        StageReport("onedfem", "beam_static", 0.5, "stage failed", 0, 12.0, 0.4),
    )
    header = RunHeader(python="3.12.3", cpu_count=None, revisions={})
    path = tmp_path / "performance.md"
    write_performance_report(reports, path, header)
    text = path.read_text(encoding="utf-8")
    assert "| python | 3.12.3 |" in text
    assert "cpu_count" not in text
    assert (
        "| shell_static | shell_fem | 0 | 1.200000 | 1.100000 | "
        "free_dof=40, solver=scipy-sparse |  |"
    ) in text
    assert "|   factor | shell_fem | 1 | 0.800000 | 0.700000 | free_dof=40 |  |" in text
    assert "| beam_static | onedfem | 0 | 0.500000 | 0.400000 |  | stage failed |" in text
    assert "seconds" in text
    lowered = text.lower()
    assert "partial" not in lowered
    assert "s-n" not in lowered
    assert "life_years" not in lowered
    assert "660" not in text


def test_writer_records_nested_shell_buckling_spans(tmp_path: Path) -> None:
    """The next solve already opens these spans. This writer prints them as stored."""
    reports = (
        StageReport("shell_fem", "shell_buckling", 3.0, None, 0, 10.0, 2.5, {"free_dof": 12}),
        StageReport("shell_fem", "geometric_stiffness", 1.2, None, 1, 10.1, 1.0, {"elements": 4}),
        StageReport(
            "shell_fem", "eigen_solve", 1.5, None, 2, 10.2, 1.2, {"solver": "scipy-sparse"}),
    )
    path = tmp_path / "performance.md"
    write_performance_report(reports, path)
    text = path.read_text(encoding="utf-8")
    assert "| shell_buckling | shell_fem | 0 | 3.000000 | 2.500000 | free_dof=12 |  |" in text
    assert (
        "|   geometric_stiffness | shell_fem | 1 | 1.200000 | 1.000000 | elements=4 |  |"
    ) in text
    assert (
        "|     eigen_solve | shell_fem | 2 | 1.500000 | 1.200000 | solver=scipy-sparse |  |"
    ) in text


def test_the_shell_buckling_timer_is_already_on_this_branch() -> None:
    """Nested geometric and eigen spans are opened by the solver already called."""
    source = (Path(__file__).resolve().parents[1] / "src" / "results" / "limit_states.py")
    text = source.read_text(encoding="utf-8")
    assert text.count('_timed_miss("shell_fem", "shell_buckling"') == 1
    solver = Path(shell_buckling.__file__).read_text(encoding="utf-8")
    assert solver.count('stage("shell_fem", "shell_buckling")') == 1
    # shell-fem #21 moved the solve into LinearBucklingRunner, which opens the nested spans
    runner = Path(shell_linear_buckling.__file__).read_text(encoding="utf-8")
    assert 'stage("shell_fem", "geometric_stiffness")' in runner
    assert 'stage("shell_fem", "eigen_solve")' in runner
