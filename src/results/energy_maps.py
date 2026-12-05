"""Static and modal strain energy by region and span, plus through-stack critical ply.

The numbers live on the result-levels archive index so the limit-state
Solve quality pages can read them without calling the solvers.

Static parts come from shell-fem ``ElementField`` (membrane, bending,
coupling, shear). Modal parts come from per-element ``1/2 φ_eᵀ K_e φ_e``
on shell-fem origin/main (#13) and 1d-fem origin/main (#71). Catalogue
rotors stay labelled absent until a stored dump exists. No allowable and no
partial factor is added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .result_levels import ResultLevelsArchive

STATIC_PARTS: tuple[str, ...] = ("membrane", "bending", "coupling", "shear")
_OPTIONAL_PARTS: tuple[str, ...] = ("enrichment", "drilling")
_STRESS_FLOOR = 1.0

# shell-fem #13 / 1d-fem #71 on origin/main, used for modal element energy
# (shell-fem as pinned in suite_manifest.toml).
SHELL_FEM_MODAL = "0acd0e3"
ONEDFEM_MODAL = "98f661104c222eaaca66fcb22d9458b4368c80fe"

CATALOGUE_STATIC_ENERGY: dict[str, Any] = {
    "status": "absent",
    "reason": "no stored catalogue-rotor result-levels archive",
    "cells": None,
}
CATALOGUE_MODAL_ENERGY: dict[str, Any] = {
    "status": "absent",
    "reason": "no stored catalogue-rotor modal dump with per-element strain energy",
    "cells": None,
}


@dataclass(frozen=True)
class ModalElementEnergy:
    """Per-element modal strain energy of one solver, one mesh."""

    solver: str
    frequencies_hz: np.ndarray
    element_ids: np.ndarray
    energy: np.ndarray  # (n_elements, n_modes)
    regions: np.ndarray | None = None


def evaluate_energy_maps(
        archive: ResultLevelsArchive,
        *,
        modal_shell: ModalElementEnergy | None = None,
        modal_beam: ModalElementEnergy | None = None,
        span_bins: int = 8,
) -> dict[str, Any]:
    """Build the stored block. Nothing here is a pass/fail gate."""
    static = static_energy(archive, span_bins=span_bins)
    strength = critical_ply(archive)
    modal = modal_energy(archive, modal_shell, modal_beam)
    return {
        "static": static,
        "modal": modal,
        "strength": strength,
        "catalogue_static": dict(CATALOGUE_STATIC_ENERGY),
        "catalogue_modal": dict(CATALOGUE_MODAL_ENERGY),
        "shell_fem_modal": SHELL_FEM_MODAL,
        "onedfem_modal": ONEDFEM_MODAL,
    }


def with_energy_maps(
        archive: ResultLevelsArchive,
        *,
        modal_shell: ModalElementEnergy | None = None,
        modal_beam: ModalElementEnergy | None = None,
        span_bins: int = 8,
) -> ResultLevelsArchive:
    """Write the block onto the archive index. The five groups are unchanged."""
    archive.index["energy_maps"] = evaluate_energy_maps(
        archive, modal_shell=modal_shell, modal_beam=modal_beam, span_bins=span_bins)
    return archive


def static_energy(archive: ResultLevelsArchive, *, span_bins: int = 8) -> dict[str, Any]:
    """Membrane, bending, coupling and shear by region and span."""
    arrays = archive.arrays
    n = int(np.asarray(arrays.get("element_element_id", np.zeros(0))).shape[0])
    if n == 0:
        return {"status": "absent", "reason": "the archive has no element rows", "parts": []}
    regions = np.array([str(v) for v in arrays["element_region"]])
    stations = np.asarray(arrays["element_station_m"], dtype=float)
    present = [part for part in STATIC_PARTS if f"element_energy_{part}" in arrays]
    optional = [part for part in _OPTIONAL_PARTS if f"element_energy_{part}" in arrays]
    if not present:
        total = np.asarray(arrays.get("element_energy_total", np.zeros(n)), dtype=float)
        return {
            "status": "loaded",
            "parts": ["total"],
            "by_region": _sum_groups({"total": total}, regions),
            "by_span": _sum_span({"total": total}, regions, stations, span_bins),
            "note": "element energy split is not stored (beam total only)",
        }
    parts = {part: np.asarray(arrays[f"element_energy_{part}"], dtype=float) for part in present}
    for part in optional:
        parts[part] = np.asarray(arrays[f"element_energy_{part}"], dtype=float)
    total = np.asarray(arrays.get("element_energy_total", np.zeros(n)), dtype=float)
    split_sum = np.zeros(n, dtype=float)
    for values in parts.values():
        split_sum = split_sum + values.reshape(n)
    residual = None
    if total.size == n:
        denom = max(float(np.sum(np.abs(total))), 1e-30)
        residual = float(np.sum(np.abs(split_sum - total.reshape(n))) / denom)
    return {
        "status": "loaded",
        "parts": list(parts),
        "by_region": _sum_groups(parts, regions),
        "by_span": _sum_span(parts, regions, stations, span_bins),
        "split_matches_total": residual,
    }


def modal_energy(
        archive: ResultLevelsArchive,
        shell: ModalElementEnergy | None,
        beam: ModalElementEnergy | None,
) -> dict[str, Any]:
    """Strain energy by region for each mode, shell and beam side by side."""
    return {
        "shell": _modal_block(archive, shell),
        "beam": _modal_block(archive, beam),
        "side_by_side": _side_by_side(archive, shell, beam),
        "catalogue_rotor": dict(CATALOGUE_MODAL_ENERGY),
    }


def critical_ply(archive: ResultLevelsArchive) -> dict[str, Any]:
    """Through-stack critical ply beside the outer-face row. No factor is added."""
    arrays = archive.arrays
    n = int(np.asarray(arrays.get("ply_element_id", np.zeros(0))).shape[0])
    if n == 0:
        return {
            "status": "absent",
            "reason": "ply group is empty (include_plies was off, or a beam archive)",
            "through_stack": None,
            "outer_face": None,
            "partial_safety_factors": None,
        }
    failure = np.asarray(arrays.get("ply_failure_index", np.full(n, np.nan)), dtype=float)
    stress = np.asarray(arrays["ply_stress_material"], dtype=float)
    magnitude = np.linalg.norm(stress.reshape(n, -1), axis=1)
    finite = np.isfinite(failure)
    if np.any(finite):
        score = np.where(finite, failure, -np.inf)
        source = "failure_index"
    else:
        score = magnitude
        source = "stress_material"
    through = _critical_row(archive, int(np.argmax(score)), source, score, magnitude)
    outer_idx = _outer_face_index(arrays, score)
    outer = None if outer_idx is None else _critical_row(
        archive, outer_idx, source, score, magnitude)
    same = (
        outer is not None
        and through["element_id"] == outer["element_id"]
        and through["ply_index"] == outer["ply_index"]
    )
    return {
        "status": "loaded",
        "source": source,
        "through_stack": through,
        "outer_face": outer,
        "same_ply": same,
        "partial_safety_factors": None,
    }


def stored_energy_dumps(root: str | Path | None = None) -> list[Path]:
    """Result-levels sidecars under a checkout, if any exist."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    found: list[Path] = []
    for folder in (base / "runs", base / "docs"):
        if folder.is_dir():
            found.extend(folder.glob("**/*-result-levels/*.json"))
    return found


def _modal_block(archive: ResultLevelsArchive, modal: ModalElementEnergy | None) -> dict[str, Any]:
    if modal is None:
        return {"status": "absent", "reason": "per-element modal strain energy was not supplied"}
    energy = np.asarray(modal.energy, dtype=float)
    if energy.ndim != 2 or energy.size == 0:
        return {"status": "absent", "reason": "modal energy array is empty"}
    regions = _regions_for(archive, modal)
    frequencies = np.asarray(modal.frequencies_hz, dtype=float).reshape(-1)
    n_modes = int(energy.shape[1])
    modes = []
    for k in range(n_modes):
        column = energy[:, k]
        total = float(np.sum(column))
        by_region = {}
        for region in sorted(set(regions)):
            value = float(np.sum(column[regions == region]))
            by_region[region] = {
                "energy": value,
                "fraction": value / total if abs(total) > 1e-30 else 0.0,
            }
        freq = float(frequencies[k]) if k < frequencies.size else None
        modes.append({"mode": k, "frequency_hz": freq, "energy": total, "by_region": by_region})
    return {
        "status": "loaded",
        "solver": modal.solver,
        "n_modes": n_modes,
        "modes": modes,
    }


def _side_by_side(
        archive: ResultLevelsArchive,
        shell: ModalElementEnergy | None,
        beam: ModalElementEnergy | None,
) -> dict[str, Any]:
    left = _modal_block(archive, shell)
    right = _modal_block(archive, beam)
    if left.get("status") != "loaded" or right.get("status") != "loaded":
        return {
            "status": "absent",
            "reason": "shell and beam modal energy are both needed for a side-by-side",
            "shell": left.get("status"),
            "beam": right.get("status"),
        }
    n = min(int(left["n_modes"]), int(right["n_modes"]))
    rows = []
    for k in range(n):
        rows.append({
            "mode": k,
            "shell_frequency_hz": left["modes"][k]["frequency_hz"],
            "beam_frequency_hz": right["modes"][k]["frequency_hz"],
            "shell_by_region": left["modes"][k]["by_region"],
            "beam_by_region": right["modes"][k]["by_region"],
        })
    return {"status": "loaded", "n_modes": n, "modes": rows}


def _regions_for(archive: ResultLevelsArchive, modal: ModalElementEnergy) -> np.ndarray:
    if modal.regions is not None:
        return np.array([str(v) for v in modal.regions])
    ids = np.asarray(modal.element_ids, dtype=np.int64).reshape(-1)
    stored_ids = np.asarray(archive.arrays.get("element_element_id", np.zeros(0)), dtype=np.int64)
    stored_regions = np.array(
        [str(v) for v in archive.arrays.get("element_region", np.zeros(0, dtype="U1"))])
    lookup = {
        int(eid): str(region)
        for eid, region in zip(stored_ids, stored_regions, strict=False)
    }
    fallback = "beam" if modal.solver == "1d-fem" else "skin"
    return np.array([lookup.get(int(eid), fallback) for eid in ids])


def _sum_groups(parts: Mapping[str, np.ndarray], regions: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for region in sorted(set(regions.tolist())):
        mask = regions == region
        out[region] = {part: float(np.sum(values[mask])) for part, values in parts.items()}
        out[region]["n"] = int(np.count_nonzero(mask))
    return out


def _sum_span(
        parts: Mapping[str, np.ndarray],
        regions: np.ndarray,
        stations: np.ndarray,
        n_bins: int,
) -> list[dict[str, Any]]:
    labels = _span_labels(stations, n_bins)
    rows = []
    for label in dict.fromkeys(labels.tolist()):
        mask = labels == label
        station = float(np.mean(stations[mask]))
        entry: dict[str, Any] = {"station_m": station, "n": int(np.count_nonzero(mask))}
        for region in sorted(set(regions[mask].tolist())):
            both = mask & (regions == region)
            entry[region] = {part: float(np.sum(values[both])) for part, values in parts.items()}
        rows.append(entry)
    rows.sort(key=lambda row: row["station_m"])
    return rows


def _span_labels(stations: np.ndarray, n_bins: int) -> np.ndarray:
    finite = stations[np.isfinite(stations)]
    if finite.size == 0:
        return np.array(["nan"] * len(stations))
    unique = np.unique(np.round(finite, 9))
    if unique.size <= max(int(n_bins), 1):
        return np.array([f"{float(s):.6g}" if np.isfinite(s) else "nan" for s in stations])
    edges = np.linspace(float(unique[0]), float(unique[-1]), int(n_bins) + 1)
    idx = np.clip(np.digitize(stations, edges[1:-1], right=False), 0, int(n_bins) - 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return np.array([f"{centres[i]:.6g}" for i in idx])


def _critical_row(
        archive: ResultLevelsArchive, index: int, source: str,
        score: np.ndarray, magnitude: np.ndarray,
) -> dict[str, Any]:
    arrays = archive.arrays
    return {
        "station_m": float(arrays["ply_station_m"][index]),
        "region": str(arrays["ply_region"][index]),
        "element_id": int(arrays["ply_element_id"][index]),
        "ply_index": int(arrays["ply_ply_index"][index]),
        "through_thickness_m": float(arrays["ply_through_thickness_m"][index]),
        "source": source,
        "index": float(score[index]) if np.isfinite(score[index]) else None,
        "stress_magnitude_pa": float(magnitude[index]),
        "partial_safety_factors": None,
    }


def _outer_face_index(arrays: Mapping[str, np.ndarray], score: np.ndarray) -> int | None:
    z = np.abs(np.asarray(arrays["ply_through_thickness_m"], dtype=float))
    eids = np.asarray(arrays["ply_element_id"], dtype=np.int64)
    if z.size == 0:
        return None
    outer_score = np.full(z.shape, -np.inf)
    for eid in np.unique(eids):
        rows = np.flatnonzero(eids == eid)
        peak = float(np.nanmax(z[rows]))
        on_face = rows[np.abs(z[rows] - peak) <= 1e-12 + 1e-9 * max(peak, 1.0)]
        if on_face.size:
            outer_score[on_face] = score[on_face]
    if not np.any(np.isfinite(outer_score) & (outer_score > -np.inf)):
        return int(np.argmax(z))
    return int(np.argmax(outer_score))


def modal_from_shell(
        modes: Any, *, regions: Sequence[str] | None = None,
) -> ModalElementEnergy | None:
    """Read ``VibrationModes.element_strain_energy`` from shell-fem #13."""
    energy = getattr(modes, "element_strain_energy", None)
    ids = getattr(modes, "element_ids", None)
    frequencies = getattr(modes, "frequencies_hz", None)
    if energy is None or ids is None or frequencies is None:
        return None
    region_arr = None if regions is None else np.asarray(list(regions))
    return ModalElementEnergy(
        "shell-fem", np.asarray(frequencies, dtype=float),
        np.asarray(ids, dtype=np.int64), np.asarray(energy, dtype=float), region_arr,
    )


def modal_from_beam(
        runner: Any, frequencies_hz: Sequence[float] | np.ndarray,
        *, element_ids: Sequence[int] | np.ndarray | None = None,
        regions: Sequence[str] | None = None,
) -> ModalElementEnergy | None:
    """Read ``modal_element_strain_energy`` from 1d-fem #71."""
    energy = getattr(runner, "modal_element_strain_energy", None)
    if energy is None:
        secondary = getattr(runner, "secondary_results", None)
        if isinstance(secondary, dict):
            energy = (secondary.get("element") or {}).get("modal_strain_energy")
    if energy is None:
        return None
    matrix = np.asarray(energy, dtype=float)
    if matrix.ndim != 2:
        return None
    ids = (np.arange(matrix.shape[0], dtype=np.int64) if element_ids is None
           else np.asarray(element_ids, dtype=np.int64))
    region_arr = None if regions is None else np.asarray(list(regions))
    return ModalElementEnergy(
        "1d-fem", np.asarray(frequencies_hz, dtype=float), ids, matrix, region_arr,
    )
