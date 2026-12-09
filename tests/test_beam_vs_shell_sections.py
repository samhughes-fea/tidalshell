"""benchmarks/beam_vs_shell/sections: 1d-fem sections against the recorded shell-fem segments."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "benchmarks" / "beam_vs_shell" / "sections"


def _run_module():
    spec = importlib.util.spec_from_file_location("beam_vs_shell_sections_run", HERE / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_recorded_shell_segments_are_present():
    for i in (0, 6, 20):
        ref = json.loads((HERE / "reference" / f"shell_{i}.json").read_text(encoding="utf-8"))
        assert ref["index"] == i and len(ref["K4"]) == 4 and len(ref["K6"]) == 6


def test_shell_matches_thin_walled_sections():
    """Shell-fem against 1d-fem thin-walled within the study's targets (needs reference-blades)."""
    pytest.importorskip("onedfem")
    pytest.importorskip("implicit_geometry_kernel")
    try:
        run = _run_module()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    for i in (0, 6, 20):
        res = run.compare_station(i)
        for q in run.QUANTITIES:
            assert abs(res["ratios"]["shell"][q]) < run.TARGETS[q], (i, q)
        for c in ("tc", "sc"):
            assert res["centre_offsets"][f"shell_{c}"] < run.CENTRE_TARGET, (i, c)
