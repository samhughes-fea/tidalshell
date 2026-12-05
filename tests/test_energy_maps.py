"""Energy by region and span, modal side-by-side, and through-stack critical ply."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from shell_fem import vibration_modes

from tests.test_result_levels import _beam, _run, _shell, _tiny_archive
from tidalshell.results.energy_maps import (
    CATALOGUE_MODAL_ENERGY,
    CATALOGUE_STATIC_ENERGY,
    ModalElementEnergy,
    critical_ply,
    evaluate_energy_maps,
    modal_from_beam,
    modal_from_shell,
    static_energy,
    stored_energy_dumps,
    with_energy_maps,
)
from tidalshell.results.limit_states import HubAssembly, record_tracks
from tidalshell.results.matrix_run import MatrixRun
from tidalshell.results.result_levels import ResultLevelsArchive


def test_static_energy_by_region_and_span_on_tiny_plate() -> None:
    archive, _solved = _tiny_archive()
    mapped = static_energy(archive)
    assert mapped["status"] == "loaded"
    for part in ("membrane", "bending", "coupling", "shear"):
        assert part in mapped["parts"]
    by_region = mapped["by_region"]
    assert "skin" in by_region
    skin = by_region["skin"]
    assert skin["n"] == int(archive.index["counts"]["element"])
    split = (skin["membrane"] + skin["bending"] + skin["coupling"] + skin["shear"]
             + skin.get("enrichment", 0.0) + skin.get("drilling", 0.0))
    total = float(np.sum(archive.arrays["element_energy_total"]))
    assert split == pytest.approx(total, rel=1e-7)
    assert mapped["by_span"]
    assert mapped["split_matches_total"] == pytest.approx(0.0, abs=1e-7)


def test_through_stack_critical_ply_beside_outer_face() -> None:
    archive, _solved = _tiny_archive()
    strength = critical_ply(archive)
    assert strength["status"] == "loaded"
    assert strength["partial_safety_factors"] is None
    assert strength["source"] == "stress_material"
    through = strength["through_stack"]
    outer = strength["outer_face"]
    assert through["ply_index"] >= 0
    assert np.isfinite(through["through_thickness_m"])
    assert through["partial_safety_factors"] is None
    assert abs(outer["through_thickness_m"]) >= abs(through["through_thickness_m"]) - 1e-12


def test_shell_modal_energy_by_region() -> None:
    shell = _shell()
    modes = vibration_modes(shell.mesh, shell.boundary, n_modes=2)
    modal = modal_from_shell(modes)
    assert modal is not None
    assert modal.energy.shape[1] == 2
    archive, _solved = _tiny_archive()
    block = evaluate_energy_maps(archive, modal_shell=modal)
    loaded = block["modal"]["shell"]
    assert loaded["status"] == "loaded"
    assert loaded["n_modes"] == 2
    first = loaded["modes"][0]
    assert "skin" in first["by_region"]
    assert first["by_region"]["skin"]["fraction"] == pytest.approx(1.0)
    assert first["energy"] > 0.0
    assert first["frequency_hz"] == pytest.approx(float(modes.frequencies_hz[0]), rel=1e-12)


def test_modal_side_by_side_and_beam_reader() -> None:
    archive, _solved = _tiny_archive()
    n = int(archive.index["counts"]["element"])
    shell = ModalElementEnergy(
        "shell-fem", np.array([1.0, 2.0]),
        archive.arrays["element_element_id"],
        np.vstack([np.full(n, 4.0), np.full(n, 1.0)]).T,
    )
    beam = ModalElementEnergy(
        "1d-fem", np.array([0.9, 1.8]),
        np.arange(4, dtype=np.int64),
        np.vstack([np.full(4, 2.0), np.full(4, 0.5)]).T,
        regions=np.array(["beam"] * 4),
    )
    block = evaluate_energy_maps(archive, modal_shell=shell, modal_beam=beam)
    side = block["modal"]["side_by_side"]
    assert side["status"] == "loaded"
    assert side["n_modes"] == 2
    assert side["modes"][0]["shell_by_region"]["skin"]["fraction"] == pytest.approx(1.0)
    assert side["modes"][0]["beam_by_region"]["beam"]["fraction"] == pytest.approx(1.0)
    class _Runner:
        modal_element_strain_energy = np.ones((4, 2))
    assert modal_from_beam(_Runner(), [0.1, 0.2]) is not None
    assert modal_from_beam(object(), [0.1]) is None


def test_archive_index_stores_the_block(tmp_path: Path) -> None:
    archive, _solved = _tiny_archive()
    stored = with_energy_maps(archive)
    assert stored.index["energy_maps"]["static"]["status"] == "loaded"
    dest = stored.dump(tmp_path / "levels.json")
    loaded = ResultLevelsArchive.load(dest)
    maps = loaded.index["energy_maps"]
    assert maps["strength"]["status"] == "loaded"
    assert maps["catalogue_static"]["status"] == "absent"
    assert maps["catalogue_modal"]["cells"] is None


def test_opt_in_path_writes_energy_maps(tmp_path: Path) -> None:
    run = record_tracks(
        _run(), shell=_shell(), beam=None, hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True, include_plies=True)
    path = run.dump(tmp_path / "run.json")
    loaded = MatrixRun.load(path)
    assert loaded.result_levels is not None
    archive = ResultLevelsArchive.load(path.parent / loaded.result_levels["1.1@V"])
    maps = archive.index["energy_maps"]
    assert maps["static"]["parts"]
    assert maps["strength"]["through_stack"]["ply_index"] >= 0
    assert maps["modal"]["shell"]["status"] == "absent"


def test_catalogue_rotor_cells_are_absent(tmp_path: Path) -> None:
    assert stored_energy_dumps() == []
    assert CATALOGUE_STATIC_ENERGY["status"] == "absent"
    assert CATALOGUE_STATIC_ENERGY["cells"] is None
    assert CATALOGUE_MODAL_ENERGY["status"] == "absent"
    beam_run = record_tracks(
        _run(), shell=None, beam=_beam(), hub=HubAssembly(10.0, 1.0, 1.0e6, "test hub"),
        blade_length_m=0.5, store_result_levels=True)
    path = beam_run.dump(tmp_path / "beam.json")
    loaded = MatrixRun.load(path)
    key = next(name for name in loaded.result_levels or () if str(name).endswith("1d-fem"))
    archive = ResultLevelsArchive.load(path.parent / loaded.result_levels[key])
    maps = archive.index["energy_maps"]
    assert maps["static"]["parts"] == ["total"]
    assert maps["strength"]["status"] == "absent"
    assert maps["catalogue_static"]["cells"] is None
