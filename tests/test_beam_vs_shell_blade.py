"""benchmarks/beam_vs_shell/blade: a 1d-fem blade beam against a shell blade of the same loft,
on a synthetic segment (tests/beam_vs_shell_record.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.beam_vs_shell.blade import run
from benchmarks.beam_vs_shell.blade.segment import Segment
from tests.beam_vs_shell_record import CORE, record


def test_classify_picks_the_largest_tip_motion():
    assert run.classify([0.0, 1.0, 0.0, 0.1], chord=2.0) == "flap"
    assert run.classify([1.0, 0.2, 0.0, 0.1], chord=2.0) == "edge"
    assert run.classify([0.1, 0.2, 0.0, 1.0], chord=2.0) == "torsion"


def test_nonlinear_shell_measured_against_its_first_increment():
    ref = {
        "static": {"tip": {"flap": [0.0, 2e-3, 0.0]}},
        "nonlinear": {"P": 1e6, "note": "shell offsets removed", "tip_series": [[0.05, 0, 0.1]]},
    }
    assert run.shell_linear_compliance(ref) == pytest.approx(0.1 / 5e4)
    ref["nonlinear"]["note"] = ""
    assert run.shell_linear_compliance(ref) == pytest.approx(2e-7)


def test_stiff_core_laminates_scale_only_the_core():
    pytest.importorskip("anisotropic_section_model")
    seg = Segment(record(), 1, 2)
    base, stiff = seg.laminates(), run._stiff_core_laminates(seg)
    core = seg.record.ply_materials()[CORE]
    for kind in ("skin", "web"):
        for a, b in zip(base[kind].plies, stiff[kind].plies, strict=True):
            if a.material == core:
                ea, eb = a.material.elastic, b.material.elastic
                g13, g23 = eb.G13 / ea.G13, eb.G23 / ea.G23
                assert (g13, g23) == pytest.approx((run.STIFF_CORE, run.STIFF_CORE))
                assert eb.E1 == ea.E1
            else:
                assert b.material == a.material


def test_segment_loft_tapers_and_twists():
    pytest.importorskip("implicit_geometry_kernel")
    seg = Segment(record(), 1, 2)
    geo, prism = seg.geometry(), seg.geometry(prismatic=True)
    root, tip = geo.stations
    assert (root.z, root.chord, root.twist) == (0.0, 1.5, 3.0)
    assert (tip.z, tip.chord, tip.twist) == (pytest.approx(4.0), 1.2, -1.0)
    assert {(s.chord, s.twist) for s in prism.stations} == {(1.2, 0.0)}


def test_shape_model_writes_the_change_of_shape_of_every_element(tmp_path):
    """The GBT model's job carries a ``[Section_Taper_GBT]`` row and the modes per element."""
    pytest.importorskip("onedfem")
    seg = Segment(record(), 1, 2)
    job = Path(run._job(seg, "shape", tmp_path, run.GBT_SHAPE, 2).job_dir)
    head, _, *rows = (job / "section_taper.txt").read_text(encoding="utf-8").split("\n")
    assert head == "[Section_Taper_GBT]"
    assert [r.split()[0] for r in rows if r.strip()] == ["0", "1"]
    assert "LinearGBTBeamElement3D" in (job / "element.txt").read_text(encoding="utf-8")


@pytest.mark.slow
def test_static_tip_response_against_the_shell(tmp_path):
    """Thin-walled beams within 3 % of a coarse shell of the synthetic segment in flap, edge
    and torsion (about six minutes)."""
    pytest.importorskip("onedfem")
    pytest.importorskip("shell_fem")
    from benchmarks.beam_vs_shell.blade import make_shell_reference

    seg = Segment(record(), 1, 2)
    ref = {"static": make_shell_reference.static(seg, n_span=16, h_over_chord=0.05)}
    (tmp_path / "shell_reference.json").write_text(json.dumps(ref), encoding="utf-8")
    r = run.main(seg, tmp_path, n_elements=4, plot=False, parts=("static",))
    tip = ref["static"]["tip"]
    for model in (run.TW, run.BENSCOTER, run.GBT_SHAPE):
        for case, (_, k) in run.STATIC.items():
            assert r["static"][model][case][k] == pytest.approx(tip[case][k], rel=0.03)
    assert (tmp_path / "summary.json").is_file()
