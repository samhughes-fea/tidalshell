"""Partial load factors come from the design standards database's factor tables, never from code.

The wind quasi-static states take their rows (DLCs, wind models, speeds, classes) from the
IEC 61400-1 template and their factors from the table the template names.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from tidalshell.io.private_data import private_standards_root
from tidalshell.loads.factors import (
    load_factor,
    read_factor_table,
    ultimate_limit_state,
)
from tidalshell.loads.matrix import inflow_points, read_template, template_rows
from tidalshell.loads.wind import (
    ControlSchedule,
    RotorControl,
    WindSite,
    dlc_table,
    template_states,
)

ROOT = Path(__file__).resolve().parents[1]

_TABLE = {
    "schema": "psf-table@1",
    "standard": {"id": "TEST"},
    "load_factors": [
        {"id": "ULS.N", "limit_state": "ULS", "safety_class": "N", "load": "unfavourable",
         "value": 1.5, "clause": "T1"},
        {"id": "ULS.N.dlc1.1", "limit_state": "ULS", "safety_class": "N",
         "load": "unfavourable", "dlcs": ["1.1"], "value": 1.4, "clause": "T1 a"},
        {"id": "ULS.A", "limit_state": "ULS", "safety_class": "A", "load": "unfavourable",
         "value": 1.2, "clause": "T1"},
        {"id": "ULS.fav", "limit_state": "ULS", "load": "favourable", "value": 0.8,
         "clause": "T1"},
        {"id": "ULS.N.opt", "limit_state": "ULS", "safety_class": "N",
         "load": "unfavourable", "optional": True, "expression": "1 + x", "clause": "T1"},
        {"id": "found", "limit_state": "ULS", "applies_to": "foundation", "value": 9.0,
         "clause": "T2"},
        {"id": "FLS", "limit_state": "FLS", "value": 1.0, "clause": "T4"},
    ],
}

#: a DNV-style table: load factor sets, load categories and classes by name
_SETS = {
    "schema": "psf-table@1",
    "standard": {"id": "TEST-SETS"},
    "load_factors": [
        {"id": "ULS.a.E", "limit_state": "ULS", "set": "a", "load_category": "E",
         "value": 0.7, "clause": "T3"},
        {"id": "ULS.b.E.normal", "limit_state": "ULS", "set": "b", "load_category": "E",
         "safety_class": "normal", "value": 1.3, "clause": "T3"},
        {"id": "ULSa.E", "limit_state": "ULSa", "set": "c", "load_category": "E",
         "value": 1.05, "clause": "T3"},
    ],
}

_TEMPLATE = {
    "schema": "dlc-template@1",
    "category": "wind",
    "factors": "../factors/test.yaml",
    "site_parameters": ["V_ref"],
    "dlcs": [
        {"id": "1.1", "situation": "power production", "wind": "NTM",
         "speeds": "V_in..V_out", "analysis": "U", "class": "N"},
        {"id": "1.2", "situation": "power production", "wind": "NTM",
         "speeds": "V_in..V_out", "analysis": "F", "class": "*"},
        {"id": "1.5", "situation": "power production", "wind": "EWS",
         "speeds": ["V_r"], "analysis": "U", "class": "N"},
        {"id": "2.2", "situation": "power production plus fault", "wind": "NTM",
         "speeds": ["V_r+2"], "analysis": "U", "class": "A"},
        {"id": "6.2", "situation": "parked", "wind": "EWM", "return_period_y": 50,
         "analysis": "U", "class": "A"},
        {"id": "8.1", "situation": "transport", "wind": "NTM", "speeds": ["V_maint"],
         "analysis": "U", "class": "N"},
        {"id": "1.3", "situation": "power production", "wind": "ETM",
         "speeds": "< 0.7 V_ref", "analysis": "U", "class": "N"},
    ],
}


def _write(root: Path) -> tuple[Path, Path]:
    factors = root / "design_load_cases" / "factors" / "test.yaml"
    factors.parent.mkdir(parents=True)
    factors.write_text(yaml.safe_dump(_TABLE), encoding="utf-8")
    template = root / "design_load_cases" / "wind" / "test_wind.yaml"
    template.parent.mkdir(parents=True)
    template.write_text(yaml.safe_dump(_TEMPLATE), encoding="utf-8")
    return template, factors


def _row(**row: object) -> dict[str, object]:
    return {"id": "x", **row}


def test_the_table_row_is_picked_by_limit_state_class_and_dlc(tmp_path: Path) -> None:
    _write(tmp_path)
    template, path = read_template(tmp_path, "wind", "test_wind")
    table = read_factor_table(template, path, tmp_path)
    rows = {r["id"]: r for r in template_rows(template)}
    general = load_factor(table, _row(analysis="U", **{"class": "N"}))
    assert not isinstance(general, str)
    assert (general.id, general.value) == ("ULS.N", 1.5)
    specific = load_factor(table, rows["1.1"])
    assert not isinstance(specific, str)
    assert (specific.id, specific.value) == ("ULS.N.dlc1.1", 1.4)
    abnormal = load_factor(table, rows["2.2"])
    assert not isinstance(abnormal, str)
    assert abnormal.value == 1.2
    assert load_factor(table, rows["1.2"]) == "fatigue only: no ultimate load factor"
    named = load_factor(table, _row(analysis="U", gamma_f="found"))
    assert not isinstance(named, str)
    assert named.value == 9.0
    favourable = load_factor(table, _row(analysis="U"), load="favourable")
    assert not isinstance(favourable, str)
    assert favourable.value == 0.8


def test_several_factor_sets_are_reported_not_chosen(tmp_path: Path) -> None:
    template, factors = _write(tmp_path)
    (factors.parent / "sets.yaml").write_text(yaml.safe_dump(_SETS), encoding="utf-8")
    table = read_factor_table({"factors": "../factors/sets.yaml"}, template, tmp_path)
    row = _row(limit_state=["ULS", "FLS"])
    reason = load_factor(table, row, safety_class="normal", load_category="E")
    assert isinstance(reason, str)
    assert "ULS.a.E" in reason and "ULS.b.E.normal" in reason
    found = load_factor(table, row, safety_class="normal", load_category="E", factor_set="b")
    assert not isinstance(found, str)
    assert found.value == 1.3
    abnormal = load_factor(table, _row(limit_state=["ULSa"]), load_category="E")
    assert not isinstance(abnormal, str)
    assert abnormal.id == "ULSa.E"
    assert ultimate_limit_state(_row(limit_state=["FLS"])) is None
    assert isinstance(load_factor(table, _row(limit_state="ALS")), str)
    iec = read_factor_table(yaml.safe_load(template.read_text()), template, tmp_path)
    missing = load_factor(iec, _row(analysis="U", **{"class": "T"}))
    assert isinstance(missing, str) and "no load factor" in missing


def test_a_table_outside_the_checkout_is_refused(tmp_path: Path) -> None:
    template, _ = _write(tmp_path / "inner")
    doc = yaml.safe_load(template.read_text())
    doc["factors"] = "../../../../elsewhere.yaml"
    with pytest.raises(ValueError, match="outside"):
        read_factor_table(doc, template, tmp_path / "inner")
    with pytest.raises(ValueError, match="names no"):
        read_factor_table({}, template, tmp_path / "inner")


def _site_control() -> tuple[WindSite, RotorControl, ControlSchedule]:
    site = WindSite(90.0, 126.0, "I", "B")
    control = RotorControl(6.9, 12.1, 13.0, 7.5, 5e6, 3.0, 25.0, 0.0)
    v = np.arange(3.0, 25.01, 0.5)
    schedule = ControlSchedule(v, np.full_like(v, 1.2), np.where(v > 11.0, v - 11.0, 0.0),
                               v, v, 11.0)
    return site, control, schedule


def test_wind_states_follow_the_template_rows_and_table(tmp_path: Path) -> None:
    _write(tmp_path)
    template, path = read_template(tmp_path, "wind", "test_wind")
    table = read_factor_table(template, path, tmp_path)
    site, control, schedule = _site_control()
    cases, missing = template_states(template_rows(template), table, site, control, schedule,
                                     site_parameters=template["site_parameters"])
    names = [c.name for c in cases]
    assert names[:3] == ["1.1_V3.0", "1.1_V11.0", "1.1_V25.0"]
    assert names[3:6] == ["1.5_V11.0_up", "1.5_V11.0_dn", "1.5_V11.0_h"]
    assert names[6] == "2.2_V13.0"
    assert names[7:] == [f"6.2_yaw{y:+.0f}" for y in np.arange(-180.0, 180.0, 30.0)]
    by = {c.name: c for c in cases}
    assert by["1.1_V11.0"].load_factor == 1.4
    assert by["1.1_V11.0"].factor_id == "ULS.N.dlc1.1"
    assert by["1.1_V11.0"].gust == pytest.approx(3.0 * site.sigma_ntm(11.0))
    assert by["1.5_V11.0_up"].load_factor == 1.5
    stuck = by["2.2_V13.0"]
    assert (stuck.load_factor, stuck.pitch_deg) == (1.2, 0.0)
    assert stuck.omega == pytest.approx(13.0 * np.pi / 30.0)
    parked = by["6.2_yaw+0"]
    assert (parked.v_hub, parked.omega, parked.alpha) == (site.v_e50, 0.0, site.alpha_ewm)
    reasons = {m.dlc: m.reason for m in missing}
    assert reasons["1.2"].startswith("fatigue")
    assert reasons["8.1"] == "no quasi-static realisation"
    assert "V_ref is a site parameter" in reasons["1.3"]
    rows = dlc_table(cases)
    assert rows[0]["gamma_f_id"] == "ULS.N.dlc1.1"
    characteristic, _ = template_states(template_rows(template), None, site, control,
                                        schedule)
    assert {c.load_factor for c in characteristic} == {1.0}
    assert {c.factor_id for c in characteristic} == {"characteristic"}


def test_inflow_points_expand_as_the_matrix_does() -> None:
    row = {"id": "1.4", "speeds": ["V_r-2", "V_r", "V_r+2"]}
    points = inflow_points(row, {"V_in": 3.0, "V_r": 11.0, "V_out": 25.0}, (), "wind")
    assert [p[1] for p in points] == [9.0, 11.0, 13.0]
    with pytest.raises(ValueError, match="category"):
        inflow_points(row, {}, (), "air")


def _reference() -> Path:
    root = private_standards_root()
    if root is None or not (root / "design_load_cases" / "factors").is_dir():
        pytest.skip("no design standards checkout with factor tables in this environment")
    return root


def test_the_iec_template_resolves_every_ultimate_row() -> None:
    root = _reference()
    template, path = read_template(root, "wind", "iec61400-1_ed4")
    table = read_factor_table(template, path, root)
    for row in template_rows(template):
        found = load_factor(table, row)
        if row.get("analysis") == "U":
            assert not isinstance(found, str), (row["id"], found)
        else:
            assert isinstance(found, str)
    site, control, schedule = _site_control()
    cases, missing = template_states(template_rows(template), table, site, control, schedule,
                                     site_parameters=template["site_parameters"])
    assert cases
    assert all(c.factor_id for c in cases)
    assert {m.dlc for m in missing} >= {"1.2", "2.4", "3.1", "4.1", "6.4"}


def test_no_load_factor_number_is_left_in_the_wind_code() -> None:
    text = (ROOT / "src" / "loads" / "wind.py").read_text(encoding="utf-8")
    for banned in ("GAMMA_F", "iec_dlcs", "load_type", "N1.1"):
        assert banned not in text


def test_tidal_cases_follow_the_dnv_rows_on_the_site_file() -> None:
    from tidalshell.loads.tidal import (
        H_MAX_OVER_HS,
        Site,
        read_site_file,
        template_cases,
    )

    site_file = read_site_file()
    assert site_file.site == Site()  # the Site defaults are the placeholder file's values
    rows = [
        {"id": "1.2", "situation": "power production", "limit_state": ["ULS"],
         "current": "U_in <= U_r - 0.2, U_r, U_out", "waves": "irregular sea; Hs = W_out"},
        {"id": "3.2", "situation": "start-up", "limit_state": ["ULS"],
         "current": ["U_r"], "waves": "Hs from the annual scatter and W_out"},
        {"id": "1.1", "situation": "power production", "limit_state": ["ULS", "FLS"],
         "current": "U_10 <= U_10_hub <= U_out", "waves": "irregular sea"},
        {"id": "6.3", "situation": "parked", "limit_state": ["ULS"],
         "current": "U_10_hub = U_10_5yr", "waves": "irregular sea; Hs_50yr"},
        {"id": "7.9", "situation": "parked", "limit_state": ["ULS"],
         "current": "U_10_hub = U_10_5yr", "waves": "irregular sea; Hs_100yr"},
        {"id": "9.9", "situation": "power production", "limit_state": ["FLS"],
         "current": ["U_r"]},
    ]
    cases, missing = template_cases(rows, site_file, site_parameters=["U_10", "U_10_hub"])
    by = {c.name: c for c in cases}
    assert list(by) == ["1.2_U_r-0.2", "1.2_U_r", "1.2_U_out", "6.3_U_10_5yr"]
    assert "also DNV-ST-0164 3.2" in by["1.2_U_r"].description  # same environment, run once
    held = by["1.2_U_out"]
    assert (held.current.hub_velocity, held.rated_velocity) == (3.0, 2.5)
    assert held.wave is not None
    assert held.wave.height == pytest.approx(H_MAX_OVER_HS * 1.075)
    parked = by["6.3_U_10_5yr"]
    assert parked.omega == 0.0 and parked.current.hub_velocity == 2.8
    assert parked.wave is not None and parked.wave.period == 11.0
    reasons = {m.dlc: m.reason for m in missing}
    assert reasons["1.1"] == "U_10 is a site parameter"
    assert reasons["7.9"] == "Hs_100yr is not in placeholder_tidal_site.yaml"
    assert reasons["9.9"] == "fatigue only"


def test_the_dnv_template_runs_on_the_placeholder_site() -> None:
    from tidalshell.loads.tidal import placeholder_design_cases

    cases, missing = placeholder_design_cases(_reference())
    assert cases
    assert len({c.name for c in cases}) == len(cases)
    assert {m.dlc for m in missing} >= {"1.1"}


def test_no_hard_coded_tidal_cases_are_left() -> None:
    text = (ROOT / "src" / "loads" / "tidal.py").read_text(encoding="utf-8")
    assert "placeholder_cases" not in text
    assert "extreme_operating" not in text
