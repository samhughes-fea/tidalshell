"""A catalogue rotor's DLC matrix is read once and run through bem.

Site speeds and null rotor parameters stay unresolved. No second matrix is written.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tidalshell.loads.matrix import kernel_outer_shape, run_dlc_matrix

ROOT = Path(__file__).resolve().parents[1]


class _Foil:
    def __init__(self, name: str) -> None:
        self.name = name


class _Station:
    def __init__(self, z: float, chord: float, twist: float, name: str) -> None:
        self.z = z
        self.chord = chord
        self.twist = twist
        self.airfoil = _Foil(name)


class _Blade:
    def __init__(self, sense: str = "nose_down") -> None:
        self.twist_sense = sense
        self.stations = (
            _Station(0.0, 4.0, 12.0, "root"),
            _Station(30.0, 3.0, 4.0, "mid"),
            _Station(90.0, 1.2, 0.0, "tip"),
        )


def _polar(name: str, alpha: float) -> tuple[float, float, float]:
    assert name
    assert math.isfinite(alpha)
    return 0.1, 0.02, 0.01


def test_kernel_twist_follows_the_blade_sense() -> None:
    down = kernel_outer_shape(_Blade("nose_down"), 3.0)
    up = kernel_outer_shape(_Blade("nose_up"), 3.0)
    assert down.z_m == (3.0, 33.0, 93.0)
    assert down.chord_m == (4.0, 3.0, 1.2)
    assert down.twist_deg == (12.0, 4.0, 0.0)
    assert down.aerofoil == ("root", "mid", "tip")
    assert up.twist_deg == (-12.0, -4.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        kernel_outer_shape(_Blade(), 0.0)


def test_a_range_uses_named_speeds_and_a_drop_or_feature_is_explicit(tmp_path: Path) -> None:
    root = tmp_path
    (root / "design_load_cases" / "wind").mkdir(parents=True)
    (root / "demo").mkdir()
    (root / "catalogue.yaml").write_text(
        "schema: 1\nblades:\n  demo:\n    folder: demo\n"
        "    dlc: {category: wind, template: toy, rotor: dlc_rotor.yaml}\n"
        "  afloat:\n    folder: afloat\n"
        "    dlc: {category: wind, template: toy, rotor: dlc_rotor.yaml}\n",
        encoding="utf-8")
    template = """\
schema: dlc-template@1
category: wind
site_parameters: [V_ref]
rotor_parameters: [V_in, V_r, V_out]
simulation: {bin_width_m_s_max: 2.0}
dlcs:
  - {id: "1.1", situation: power production, speeds: "V_in..V_out"}
  - {id: "1.2", situation: power production, speeds: [V_in]}
  - {id: "1.4", situation: power production, speeds: [V_out]}
  - {id: "6.4", situation: parked, speeds: "0..V_out"}
  - {id: "6.1", situation: parked, return_period_y: 50}
supplements:
  floating:
    when: rotor feature floating
    dlcs:
      - {id: "9.1", situation: power production, speeds: [V_r]}
"""
    (root / "design_load_cases" / "wind" / "toy.yaml").write_text(template, encoding="utf-8")
    rotor = """\
schema: dlc-rotor@1
blade: demo
category: wind
template: toy
parameters: {V_in: 3, V_r: 4, V_out: 10, rotor_speed_rated: 10, rotor_speed_min: 5}
drop_rows: ["1.2"]
"""
    (root / "demo" / "dlc_rotor.yaml").write_text(rotor, encoding="utf-8")
    (root / "afloat").mkdir()
    (root / "afloat" / "dlc_rotor.yaml").write_text(
        rotor.replace("blade: demo", "blade: afloat").replace(
            'drop_rows: ["1.2"]', "drop_rows: []\nfeatures: [floating]"),
        encoding="utf-8")
    run = run_dlc_matrix(
        "demo", _Blade(), _polar, reference_root=root, hub_radius=3.0, n_blades=3,
        pitch_deg=0.0, azimuth_deg=0.0, density_kg_m3=1.225)
    assert [case.id for case in run.cases if case.dlc_id == "1.1"] == [
        "1.1@V_in", "1.1@V_r", "1.1@V_out"]
    assert [case.inflow_m_s for case in run.cases if case.dlc_id == "1.1"] == pytest.approx(
        [3.0, 4.0, 10.0])
    assert "1.2" not in {case.dlc_id for case in run.cases}
    assert run.dropped == ("1.2",)
    assert [case.id for case in run.cases if case.dlc_id == "1.4"] == ["1.4@V_out"]
    assert [case.id for case in run.cases if case.dlc_id == "6.4"] == [
        "6.4@0", "6.4@V_in", "6.4@V_r", "6.4@V_out"]
    assert run.case("6.4@0").status == "unresolved"
    assert run.case("6.4@V_r").status == "run"
    assert "9.1" not in {case.dlc_id for case in run.cases}
    afloat = run_dlc_matrix(
        "afloat", _Blade(), _polar, reference_root=root, hub_radius=3.0, n_blades=3,
        pitch_deg=0.0, azimuth_deg=0.0, density_kg_m3=1.225)
    assert afloat.case("9.1@V_r").status == "run"
    assert afloat.case("1.2@V_in").status == "run"
    (root / "demo" / "dlc_rotor.yaml").write_text(
        rotor.replace('["1.2"]', '["9.9"]'), encoding="utf-8")
    with pytest.raises(ValueError, match="drop_rows"):
        run_dlc_matrix(
            "demo", _Blade(), _polar, reference_root=root, hub_radius=3.0, n_blades=3,
            pitch_deg=0.0, azimuth_deg=0.0, density_kg_m3=1.225)


def test_the_run_does_not_invent_bins_factors_or_retune_the_mesh() -> None:
    text = (ROOT / "src" / "loads" / "matrix.py").read_text(encoding="utf-8")
    for banned in ("bin_width", "GAMMA_F", "1.35", "Ve50", "size_laminate"):
        assert banned not in text
    pins = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    # The version has one home, src/__init__.py, which pyproject.toml reads.
    assert '__version__ = "0.1.0"' in (ROOT / "src" / "__init__.py").read_text(encoding="utf-8")
    assert "implicit-geometry-kernel>=0.9.12,<0.9.13" in pins
    gate = (ROOT / "scripts" / "kernel_convergence.py").read_text(encoding="utf-8")
    assert "THRESHOLD = 0.02" in gate
