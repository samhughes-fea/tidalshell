"""Performance Fidelity rows come from stored loss-model results only."""

from __future__ import annotations

from pathlib import Path

from bem import Inflow, OperatingPoint, OuterShape
from test_limit_state_reports import _dump

from tidalshell.model_options import ModelOptions
from tidalshell.results.limit_state_reports import write_limit_state_reports
from tidalshell.results.loss_fidelity import (
    overlay_from_variants,
    published_from_exp001,
    record_loss_variants,
)
from tidalshell.results.matrix_run import STATUS_RUN, CaseRecord, MatrixRun


def _tree() -> dict[str, object]:
    return {
        "package": "shell_fem",
        "stage": "shell_static",
        "depth": 0,
        "seconds": 1.0,
        "cpu_seconds": 0.9,
        "measures": {"free_dof": 10},
        "error": None,
        "started": 0.0,
    }


def _polar(aerofoil: str, alpha_rad: float) -> tuple[float, float, float]:
    del aerofoil, alpha_rad
    return 0.6, 0.02, 0.01


def test_published_from_exp001_is_empty_without_the_label() -> None:
    assert published_from_exp001({"rotor_thrust_n": 1.0, "source": "guess"}) == {}
    assert published_from_exp001(None) == {}
    kept = published_from_exp001({
        "thrust_n": 1.1, "power_w": 2.2, "source": "Exp_001", "root_flap_nm": 3.3,
    })
    assert kept["rotor_thrust_n"] == 1.1
    assert kept["rotor_power_w"] == 2.2
    assert kept["root_flap_nm"] == 3.3
    assert "root_edge_nm" not in kept


def test_performance_fills_stored_rungs_and_leaves_the_rest_absent(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    run.stage_reports = (_tree(),)
    run.run_header = {
        "python": "3.12.3",
        "cpu_count": None,
        "revisions": {"bem": "d5a0927040413e783d3130c3dc4fdad35fdf48bb"},
        "model": ModelOptions().record(),
    }
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["fidelity"] = {
        "rungs": overlay_from_variants({
            "none": {"thrust_n": 100.0, "power_w": 200.0,
                     "root_flap_nm": 10.0, "root_edge_nm": 4.0},
            "prandtl": {"thrust_n": 80.0, "power_w": 160.0,
                        "root_flap_nm": 8.0, "root_edge_nm": 3.0},
            "prandtl_buhl": None,
        }),
        "published": {},
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-loss.json"), tmp_path / "docs", tmp_path / "media")
    text = written["performance"].read_text(encoding="utf-8")
    assert "| none (default) | 100 | 0 | absent |" in text
    assert "| prandtl | 80.0 | -20.0 | absent |" in text
    assert "| prandtl_buhl | absent | absent | absent |" in text
    assert "### Root flap moment (N m)" in text
    assert "### Root edge moment (N m)" in text
    assert ModelOptions().loss_model == "none"


def test_performance_published_column_fills_only_from_stored_exp001(
        tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    run.stage_reports = (_tree(),)
    run.run_header = {
        "python": "3.12.3", "cpu_count": None, "revisions": {},
        "model": ModelOptions().record(),
    }
    assert isinstance(run.blade_definition, dict)
    run.blade_definition["fidelity"] = {
        "rungs": overlay_from_variants({
            "none": {"thrust_n": 100.0, "power_w": 200.0,
                     "root_flap_nm": 10.0, "root_edge_nm": 4.0},
        }),
        "published": published_from_exp001({
            "thrust_n": 110.0, "power_w": 190.0, "source": "Exp_001",
            "root_flap_nm": 11.0, "root_edge_nm": 5.0,
        }),
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "with-exp.json"), tmp_path / "docs", tmp_path / "media")
    text = written["performance"].read_text(encoding="utf-8")
    assert "| none (default) | 100 | 0 | -10.0 |" in text
    assert "| prandtl | absent | absent | absent |" in text
    assert "| prandtl_buhl | absent | absent | absent |" in text


def test_performance_without_stored_loads_stays_absent(tmp_path: Path) -> None:
    run = MatrixRun.load(_dump(tmp_path / "matrix-run.json"))
    run.stage_reports = (_tree(),)
    run.run_header = {
        "python": "3.12.3", "cpu_count": None, "revisions": {},
        "model": ModelOptions().record(),
    }
    written = write_limit_state_reports(
        run.dump(tmp_path / "bare.json"), tmp_path / "docs", tmp_path / "media")
    text = written["performance"].read_text(encoding="utf-8")
    assert "| none (default) | absent | absent | absent |" in text
    assert "| prandtl | absent | absent | absent |" in text
    assert "| prandtl_buhl | absent | absent | absent |" in text
    case = run.case("1.2@U_out")
    assert isinstance(case, CaseRecord) and case.status == STATUS_RUN
    assert "thrust_n" not in (case.load or {})


def test_record_loss_variants_keeps_default_none_and_does_not_invent_exp001() -> None:
    shape = OuterShape(
        z_m=(1.0, 2.0, 3.0), chord_m=(0.4, 0.3, 0.2), twist_deg=(8.0, 4.0, 0.0),
        aerofoil=("root", "mid", "tip"), hub_radius_m=1.0, tip_radius_m=3.0)
    point = OperatingPoint(
        inflow=Inflow(speed_m_s=2.0, density_kg_m3=1025.0),
        rotor_speed_rad_s=2.0, pitch_deg=0.0, n_blades=2)
    recorded = record_loss_variants(shape, point, _polar)
    assert set(recorded) == {"none", "prandtl", "prandtl_buhl"}
    none = recorded["none"]
    assert none is not None
    assert none["loss_model"] == "none"
    assert none["thrust_n"] != 0.0
    prandtl = recorded["prandtl"]
    if prandtl is not None:
        assert prandtl["loss_model"] == "prandtl"
        assert prandtl["thrust_n"] != none["thrust_n"]
    assert ModelOptions().loss_model == "none"
    assert published_from_exp001({"thrust_n": none["thrust_n"]}) == {}
