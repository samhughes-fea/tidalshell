"""benchmarks/beam_vs_shell: the station idealisation and the sections study, on a synthetic
record (tests/beam_vs_shell_record.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from benchmarks.beam_vs_shell.blade.segment import Segment
from benchmarks.beam_vs_shell.sections import run
from benchmarks.beam_vs_shell.station_record import REPO_ROOT, SectionRecord, output_dir
from tests.beam_vs_shell_record import CAP, CORE, TE_GAP, record, record_data


def test_sandwich_station_idealisation():
    m = record().station_model(1)
    assert m.layout == "2D-F-LC-0R"
    assert m.web_positions == (0.2, 0.5)  # the trailing-edge web is left out
    assert m.laminae["skin"] == [("glass", 0.003), ("foam", 0.025), ("glass", 0.003)]
    assert m.laminae["cap"] == [("carbon", 0.02)]
    assert m.thickness["web"] == pytest.approx(0.024)
    assert (m.r, m.chord, m.twist_deg) == (6.0, 1.5, 3.0)


def test_station_without_core_is_monolithic():
    m = record().station_model(0)
    assert m.layout == "0A-LC-0R" and m.web_positions == ()
    assert m.laminae == {"skin": [("glass", 0.04), ("glass", 0.002)]}  # inside first


def test_record_checks_its_inputs(tmp_path):
    with pytest.raises(KeyError, match="materials not in the record"):
        SectionRecord(record_data(), core="balsa", cap=CAP)
    with pytest.raises(KeyError, match="no station 7"):
        record().station(7)
    data = record_data()
    data["stations"][1]["webs"]["loc"] = [0.3, 1.0]
    with pytest.raises(ValueError, match="two webs"):
        SectionRecord(data, core=CORE, cap=CAP).station_model(1)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record_data()), encoding="utf-8")
    assert SectionRecord.from_file(path, core=CORE, cap=CAP).station(2)["chord"] == 1.2


def test_small_trailing_edge_gap_is_closed():
    raw = record_data()["stations"][1]["profile"]
    assert raw["y_upper"][-1] - raw["y_lower"][-1] == pytest.approx(TE_GAP)
    pts = record().airfoil_points(1)
    np.testing.assert_allclose(pts[0], pts[-1], atol=1e-12)
    assert pts[0, 0] == pytest.approx(1.0)


def test_results_stay_outside_the_repository(tmp_path):
    with pytest.raises(ValueError, match="inside the repository"):
        output_dir(REPO_ROOT / "benchmarks" / "results")
    assert output_dir(tmp_path / "out").is_dir()


def test_segment_spans_two_stations():
    seg = Segment(record(), 1, 2)
    assert seg.length == pytest.approx(4.0) and seg.tip_chord == 1.2
    with pytest.raises(ValueError, match="not outboard"):
        Segment(record(), 2, 1)


def test_summary_4x4_of_a_decoupled_section():
    K = np.diag([10.0, 4.0, 6.0, 2.0])
    s = run.summary_4x4(K, (0.1, 0.2), None, 2.0)
    assert (s["EA"], s["EI_flap"], s["EI_edge"], s["GJ"]) == pytest.approx((10, 4, 6, 2))
    assert s["tc"] == pytest.approx([0.05, 0.1]) and s["sc"] is None
    # an axial-bending coupling is condensed out of the bending stiffness
    K[0, 1] = K[1, 0] = 2.0
    assert run.summary_4x4(K, (0, 0), (0, 0), 1.0)["EI_flap"] == pytest.approx(4.0 - 0.4)


def test_report_lists_each_model_against_the_baseline():
    ratios = dict.fromkeys(run.QUANTITIES, 0.001)
    rows = {
        1: {
            "name": "station 1",
            "ratios": {"shell": ratios},
            "centre_offsets": {"shell_tc": 0.002},
        }
    }
    text = run.report(rows)
    assert "| station 1 | shell-fem shell | +0.10% | +0.10% | +0.10% | +0.10% | 0.20% | - |" in text


def test_thin_walled_and_2d_sections_of_a_synthetic_station():
    pytest.importorskip("onedfem")
    pytest.importorskip("implicit_geometry_kernel")
    res = run.compare_station(record(), 1)
    tw = res["thin_walled"]
    assert tw["EA"] > 0 and tw["EI_flap"] > 0 and tw["GJ"] > 0
    assert "shell" not in res  # no shell directory given
    # the 2D section's caps end at the webs' inner faces, so they hold a little less than the
    # thin-walled ones: within a few per cent
    assert "solid_2d" in res, res.get("solid_2d_error")
    for q in run.QUANTITIES:
        assert abs(res["ratios"]["solid_2d"][q]) < 0.1, q


@pytest.mark.slow
def test_shell_matches_thin_walled_section(tmp_path):
    """shell-fem against 1d-fem thin-walled within the study's targets, at the study's mesh."""
    pytest.importorskip("onedfem")
    pytest.importorskip("shell_fem")
    from benchmarks.beam_vs_shell.sections import make_shell_reference

    rec = record()
    make_shell_reference.main(rec, (1,), tmp_path)
    rows = run.main(rec, (1,), tmp_path)
    res = rows[1]
    for q in run.QUANTITIES:
        assert abs(res["ratios"]["shell"][q]) < run.TARGETS[q], q
    for c in ("tc", "sc"):
        assert res["centre_offsets"][f"shell_{c}"] < run.CENTRE_TARGET, c
    assert (tmp_path / "report.md").is_file() and (tmp_path / "summary.json").is_file()
