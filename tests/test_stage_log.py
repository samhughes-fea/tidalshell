"""The shared stage log keeps a stage that ran and drops one nested inside it."""

from __future__ import annotations

import pytest

from tidalshell.stage_log import (
    LOGGER_NAME,
    StageCollector,
    StageReport,
    collecting,
    echoing,
    fold_reports,
    run_header,
    stage,
)


def test_a_stage_records_seconds_and_an_error_keeps_its_time() -> None:
    with collecting() as sink:
        with stage("tidalshell", "kept"):
            pass
        with pytest.raises(RuntimeError), stage("tidalshell", "failed"):
            raise RuntimeError("stage failed")
    folded = fold_reports(sink.take())
    assert folded["kept"] >= 0.0
    failed = folded["failed"]
    assert isinstance(failed, dict)
    assert failed["seconds"] >= 0.0
    assert failed["error"] == "stage failed"


def test_a_span_inside_another_is_not_counted_twice() -> None:
    with collecting() as sink, stage("tidalshell", "outer") as outer:
        outer.set("free_dof", 4)
        with stage("tidalshell", "factor") as inner:
            inner.set("solver", "scipy-sparse")
    reports = sink.take()
    assert [item.stage for item in reports] == ["factor", "outer"]
    assert reports[0].depth == 1
    assert reports[0].measures["solver"] == "scipy-sparse"
    assert reports[0].cpu_seconds >= 0.0
    assert reports[1].depth == 0
    assert reports[1].measures["free_dof"] == 4
    assert reports[1].cpu_seconds >= 0.0
    folded = fold_reports(reports)
    assert set(folded) == {"outer"}
    assert folded["outer"] >= 0.0


def test_a_measure_rejects_free_form_text() -> None:
    with pytest.raises(TypeError), stage("tidalshell", "kept") as rec:
        rec.set("note", "a long note")


def test_run_header_omits_a_checkout_without_git(tmp_path) -> None:
    repo = tmp_path / "pkg"
    git = repo / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git / "refs" / "heads" / "main").write_text("abc123\n", encoding="utf-8")
    missing = tmp_path / "loose"
    missing.mkdir()
    header = run_header({"present": repo, "absent": missing})
    assert header.revisions == {"present": "abc123"}
    assert header.python
    assert header.cpu_count is None or header.cpu_count >= 1


def test_public_contract() -> None:
    import dataclasses
    import logging

    assert LOGGER_NAME == "blade.stage"
    assert [item.name for item in dataclasses.fields(StageReport)] == [
        "package", "stage", "seconds", "error", "depth", "started",
        "cpu_seconds", "measures"]
    assert callable(stage) and callable(fold_reports)
    assert issubclass(StageCollector, logging.Handler)


def test_a_printer_writes_one_line_when_a_stage_ends(capsys: pytest.CaptureFixture[str]) -> None:
    with echoing(), stage("tidalshell", "kept"):
        pass
    line = capsys.readouterr().out.strip().splitlines()
    assert len(line) == 1
    assert line[0].startswith("tidalshell kept ")
    assert line[0].endswith("s")
    assert "error=" not in line[0]
