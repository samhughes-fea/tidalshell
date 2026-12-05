"""Finer commercial rows read stored files and leave missing ones absent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_limit_state_reports import _COMMERCIAL_HEADINGS, _dump
from tidalshell.results.commercial_rows import (
    FRD_ABSENT,
    evaluate_commercial_rows,
    find_stored_commercial,
    mac,
    matrix_rows,
    stored_calculix_frd,
)
from tidalshell.results.limit_state_reports import write_limit_state_reports


def test_mac_is_one_for_identical_vectors() -> None:
    phi = np.array([0.0, 1.0, 0.5])
    assert mac(phi, phi) == pytest.approx(1.0)
    assert mac(phi, -phi) == pytest.approx(1.0)
    assert mac(phi, np.array([1.0, 0.0])) is None


def test_absent_without_stored_files(tmp_path: Path) -> None:
    absent = {"status": "absent", "reason": "not held", "cells": None,
              "label": "Strain gauges", "check": "stress"}
    block = evaluate_commercial_rows(search_roots=(tmp_path,), published={"strain": absent})
    assert block["mac"]["status"] == "absent"
    assert block["span_deflection"]["status"] == "absent"
    assert block["ply_mid"]["status"] == "absent"
    assert block["published"]["strain"]["status"] == "absent"
    assert block["calculix_frd"]["status"] == "absent"
    assert "no stored CalculiX .frd" in block["calculix_frd"]["reason"]
    assert stored_calculix_frd((tmp_path,)) == []
    assert FRD_ABSENT["cells"] is None
    rows = matrix_rows(block)
    assert {row["quantity"] for row in rows} >= {
        "mac_shell_abaqus", "mac_shell_mystran", "span_deflection_profile",
        "ply_mid_stress", "strain",
    }
    for row in rows:
        assert not (row.get("solvers") or {})


def test_mac_from_stored_abaqus_npy(tmp_path: Path) -> None:
    labels = tmp_path / "modal_abq_U_labels.npy"
    mode = tmp_path / "modal_abq_U_mode001.npy"
    np.save(labels, np.array([1, 2], dtype=np.int64))
    np.save(mode, np.array([[0.0, 1.0], [0.5, 0.0]], dtype=float))
    shell = np.array([[0.0, 1.0, 0.5, 0.0]], dtype=float)
    block = evaluate_commercial_rows(
        search_roots=(tmp_path,), shell_modes=shell, shell_frequencies_hz=[9.08])
    assert block["mac"]["status"] == "loaded"
    assert block["mac"]["source"] == "abaqus"
    assert block["mac"]["pairs"][0]["mac"] == pytest.approx(1.0)
    assert "modal_abq_U_labels.npy" in str(block["mac"]["archive"])
    rows = matrix_rows(block)
    mac_row = next(row for row in rows if row["quantity"] == "mac_shell_abaqus")
    assert mac_row["solvers"]["abaqus"] == "1"


def test_span_profile_along_the_stations(tmp_path: Path) -> None:
    path = tmp_path / "abaqus-span-deflection.json"
    path.write_text(json.dumps({
        "solver": "abaqus",
        "stations_m": [0.0, 2.0, 6.5],
        "translation_m": [[0.0, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.2, 0.0]],
    }), encoding="utf-8")
    block = evaluate_commercial_rows(
        search_roots=(tmp_path,),
        shell_stations_m=np.array([0.0, 2.0, 6.5]),
        shell_translation_m=np.array([[0.0, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.2, 0.0]]),
    )
    assert block["span_deflection"]["status"] == "loaded"
    assert block["span_deflection"]["n_stations"] == 3
    assert block["span_deflection"]["stations"][2]["relative"] == pytest.approx(0.0)
    assert block["span_deflection"]["stations"][2]["locator"]["station_m"] == 6.5


def test_ply_mid_from_stored_json(tmp_path: Path) -> None:
    path = tmp_path / "mystran-ply-mid.json"
    path.write_text(json.dumps({
        "pairs": [{
            "element_id": 17, "ply_index": 2,
            "stress_pa": [12.5e6, 0.0, 0.0],
        }],
    }), encoding="utf-8")
    shell = [{
        "element_id": 17, "ply_index": 2,
        "stress_pa": [12.5e6, 0.0, 0.0],
        "station_m": 6.5, "region": "skin", "through_thickness_m": 0.0,
    }]
    block = evaluate_commercial_rows(search_roots=(tmp_path,), shell_ply_mid=shell)
    assert block["ply_mid"]["status"] == "loaded"
    assert block["ply_mid"]["n_pairs"] == 1
    assert block["ply_mid"]["pairs"][0]["relative"] == pytest.approx(0.0)
    assert block["ply_mid"]["pairs"][0]["locator"]["element_id"] == 17


def test_ply_mid_from_stored_f06(tmp_path: Path) -> None:
    f06 = tmp_path / "model_static.f06"
    f06.write_text(
        "OUTPUT FOR SUBCASE 1\n"
        " S T R E S S E S   I N   L A Y E R E D   COMPOSITE ELEMENTS (QUAD4)\n"
        "17 1 1.5e6 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n",
        encoding="utf-8")
    shell = [{"element_id": 17, "ply_index": 0, "stress_pa": [1.5e6, 0.0, 0.0]}]
    block = evaluate_commercial_rows(search_roots=(tmp_path,), shell_ply_mid=shell)
    assert block["ply_mid"]["status"] == "loaded"
    assert block["ply_mid"]["pairs"][0]["relative"] == pytest.approx(0.0)


def test_published_series_fill_a_matrix_row_when_held(tmp_path: Path) -> None:
    held = {"status": "loaded", "source": str(tmp_path), "files": ["root_moment.txt"],
            "label": "Root bending moment", "check": "load"}
    block = evaluate_commercial_rows(search_roots=(tmp_path,), published={"moments": held})
    assert block["published"]["moments"]["status"] == "loaded"
    row = next(item for item in matrix_rows(block) if item["quantity"] == "moments")
    assert row["label"] == "Root bending moment"
    assert "root_moment.txt" in row["solvers"]["published"]


def test_no_frd_reader_when_no_frd_is_held(tmp_path: Path) -> None:
    assert find_stored_commercial((tmp_path,)).calculix_frd is None
    assert stored_calculix_frd((tmp_path,)) == []
    text = Path("src/results/commercial_rows.py").read_text(encoding="utf-8")
    assert "def read_frd" not in text
    assert "def parse_frd" not in text


def test_reports_show_absent_commercial_rows(tmp_path: Path) -> None:
    dump = _dump(tmp_path / "matrix-run.json")
    written = write_limit_state_reports(dump, tmp_path / "docs", tmp_path / "media")
    for name in ("deflection", "strength", "stability"):
        text = written[name].read_text(encoding="utf-8")
        for heading in _COMMERCIAL_HEADINGS:
            assert heading in text
        assert "no stored Abaqus ODB U .npy" in text
        assert "no stored commercial span deflection profile" in text
        assert "ply-mid stresses at element centroids are not stored" in text
    assert "## Commercial comparison" not in written["blade"].read_text(encoding="utf-8")
    assert "## Commercial comparison" not in written["fatigue"].read_text(encoding="utf-8")


def test_reports_fill_mac_from_npy_beside_the_dump(tmp_path: Path) -> None:
    dump = _dump(tmp_path / "matrix-run.json")
    np.save(tmp_path / "modal_abq_U_labels.npy", np.array([1, 2], dtype=np.int64))
    np.save(tmp_path / "modal_abq_U_mode001.npy", np.array([0.0, 1.0], dtype=float))
    written = write_limit_state_reports(dump, tmp_path / "docs", tmp_path / "media")
    stability = written["stability"].read_text(encoding="utf-8")
    assert "### Mode shape MAC" in stability
    assert "abaqus" in stability
    assert "1" in stability.split("### Mode shape MAC", 1)[1]
    assert "modal_abq_U_labels.npy" in stability
