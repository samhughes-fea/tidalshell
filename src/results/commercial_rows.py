"""Finer commercial comparison rows from stored files only.

Mode-shape MAC uses Abaqus ODB ``U`` already written as ``.npy``, or MYSTRAN
OP2 shapes already extracted the same way. Span deflection is the station
profile, not the tip alone. MYSTRAN ply-mid stress at element centroids is
compared with shell-fem at the same element. No solver binary is launched.

A CalculiX ``.frd`` reader is not added. Published distributed series (test
data, measured strains) are supplied by the caller as ready blocks: each has a
``status``, an optional ``label`` and ``check``, and ``source``/``files`` when
loaded. Nothing is copied from a paper figure.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

FRD_ABSENT: dict[str, Any] = {
    "status": "absent",
    "reason": "no stored CalculiX .frd; no .frd reader is added",
    "cells": None,
}


def evaluate_commercial_rows(
        *,
        search_roots: Sequence[str | Path] = (),
        shell_modes: np.ndarray | None = None,
        shell_frequencies_hz: Sequence[float] | None = None,
        shell_stations_m: np.ndarray | None = None,
        shell_translation_m: np.ndarray | None = None,
        shell_ply_mid: Sequence[Mapping[str, Any]] | None = None,
        published: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the stored-or-absent block. Nothing here is a pass/fail gate.

    ``published`` maps a dataset key to its block (see the module docstring).
    """
    stored = find_stored_commercial(search_roots)
    return {
        "mac": mac_rows(shell_modes, shell_frequencies_hz, stored),
        "span_deflection": span_deflection_rows(
            shell_stations_m, shell_translation_m, stored),
        "ply_mid": ply_mid_rows(shell_ply_mid, stored),
        "published": {key: dict(item) for key, item in (published or {}).items()},
        "calculix_frd": dict(FRD_ABSENT) if not stored.calculix_frd else {
            "status": "absent",
            "reason": "a CalculiX .frd is named but no reader is registered",
            "path": str(stored.calculix_frd),
            "cells": None,
        },
        "files": stored.as_dict(),
    }


def ply_mid_from_archive(archive: Any) -> list[dict[str, Any]]:
    """One mid-thickness row per (element, ply) from a stored ply group."""
    arrays = getattr(archive, "arrays", None)
    if not isinstance(arrays, Mapping):
        return []
    eids = np.asarray(arrays.get("ply_element_id", np.zeros(0)), dtype=np.int64)
    n = int(eids.shape[0])
    if n == 0 or "ply_stress_material" not in arrays:
        return []
    plies = np.asarray(arrays["ply_ply_index"], dtype=np.int64)
    through = np.asarray(arrays["ply_through_thickness_m"], dtype=float)
    stress = np.asarray(arrays["ply_stress_material"], dtype=float).reshape(n, -1)
    stations = np.asarray(arrays.get("ply_station_m", np.full(n, np.nan)), dtype=float)
    regions = np.array([
        str(v) for v in arrays.get("ply_region", np.full(n, "", dtype="U8"))])
    chosen: dict[tuple[int, int], int] = {}
    for index in range(n):
        key = (int(eids[index]), int(plies[index]))
        prev = chosen.get(key)
        if prev is None or abs(float(through[index])) < abs(float(through[prev])):
            chosen[key] = index
    rows = []
    for (eid, ply), index in sorted(chosen.items()):
        rows.append({
            "element_id": eid,
            "ply_index": ply,
            "stress_pa": [float(v) for v in stress[index]],
            "station_m": float(stations[index]),
            "region": str(regions[index]),
            "through_thickness_m": float(through[index]),
        })
    return rows


def mac(phi_a: np.ndarray, phi_b: np.ndarray) -> float | None:
    """Unweighted MAC of two flattened mode vectors. Sizes must match."""
    left = np.asarray(phi_a, dtype=float).reshape(-1)
    right = np.asarray(phi_b, dtype=float).reshape(-1)
    if left.size == 0 or left.size != right.size:
        return None
    denom = float(np.dot(left, left) * np.dot(right, right))
    if denom <= 0.0:
        return None
    return float(np.dot(left, right) ** 2 / denom)


def find_stored_commercial(roots: Sequence[str | Path] = ()) -> StoredCommercial:
    """Locate already-written commercial files. The solvers are not run."""
    folders = [Path(root) for root in roots if root is not None]
    folders += default_search_roots()
    seen: set[Path] = set()
    unique: list[Path] = []
    for folder in folders:
        resolved = folder.expanduser()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        unique.append(resolved)
    abaqus_labels: Path | None = None
    abaqus_modes: list[Path] = []
    op2_labels: Path | None = None
    op2_modes: list[Path] = []
    mystran_op2: Path | None = None
    mystran_f06: Path | None = None
    calculix_frd: Path | None = None
    span_profile: Path | None = None
    ply_mid: Path | None = None
    for folder in unique:
        for path in _existing(folder.glob("*_U_labels.npy")):
            abaqus_labels = path
            stem = path.name.replace("_labels.npy", "")
            abaqus_modes = sorted(path.parent.glob(f"{stem}_mode*.npy"))
            break
        if abaqus_labels is None:
            for path in _existing(folder.glob("**/*_U_labels.npy")):
                abaqus_labels = path
                stem = path.name.replace("_labels.npy", "")
                abaqus_modes = sorted(path.parent.glob(f"{stem}_mode*.npy"))
                break
        for path in _existing(folder.glob("*_op2_labels.npy")):
            op2_labels = path
            op2_modes = sorted(path.parent.glob("*_op2_mode*.npy"))
            break
        if op2_labels is None:
            for path in _existing(folder.glob("**/*_op2_labels.npy")):
                op2_labels = path
                op2_modes = sorted(path.parent.glob("*_op2_mode*.npy"))
                break
        if mystran_op2 is None:
            mystran_op2 = _first(folder, ("*.op2", "*.OP2", "**/*.op2", "**/*.OP2"))
        if mystran_f06 is None:
            mystran_f06 = _first(folder, ("*.f06", "*.F06", "**/*.f06", "**/*.F06"))
        if calculix_frd is None:
            calculix_frd = _first(folder, ("*.frd", "*.FRD", "**/*.frd", "**/*.FRD"))
        if span_profile is None:
            span_profile = _first(folder, (
                "*span*deflection*.json", "*station*disp*.json",
                "**/*span*deflection*.json", "**/*station*disp*.json",
            ))
        if ply_mid is None:
            ply_mid = _first(folder, (
                "*ply-mid*.json", "*ply_mid*.json",
                "**/*ply-mid*.json", "**/*ply_mid*.json",
            ))
    return StoredCommercial(
        abaqus_labels=abaqus_labels,
        abaqus_modes=tuple(abaqus_modes),
        op2_labels=op2_labels,
        op2_modes=tuple(op2_modes),
        mystran_op2=mystran_op2,
        mystran_f06=mystran_f06,
        calculix_frd=calculix_frd,
        span_profile=span_profile,
        ply_mid=ply_mid,
    )


def default_search_roots() -> list[Path]:
    base = Path(__file__).resolve().parents[2]
    return [base / "runs", base / "docs"]


def mac_rows(
        shell_modes: np.ndarray | None,
        shell_frequencies_hz: Sequence[float] | None,
        stored: StoredCommercial,
) -> dict[str, Any]:
    shell = _mode_matrix(shell_modes)
    commercial, source, archive = _commercial_modes(stored)
    if shell is None:
        return {
            "status": "absent",
            "reason": "shell-fem mode shapes are not stored on this dump",
            "pairs": [],
            "archive": archive,
        }
    if commercial is None:
        return {
            "status": "absent",
            "reason": (
                "no stored Abaqus ODB U .npy or already-read MYSTRAN OP2 shapes"),
            "pairs": [],
            "archive": archive,
        }
    n = min(shell.shape[0], commercial.shape[0])
    if n == 0 or shell.shape[1] != commercial.shape[1]:
        return {
            "status": "absent",
            "reason": "shell and commercial mode vectors do not have the same length",
            "pairs": [],
            "archive": archive,
            "shell_n": int(shell.shape[0]),
            "commercial_n": int(commercial.shape[0]),
            "shell_dof": int(shell.shape[1]),
            "commercial_dof": int(commercial.shape[1]),
        }
    freqs = list(shell_frequencies_hz or ())
    pairs = []
    for index in range(n):
        value = mac(shell[index], commercial[index])
        hz = freqs[index] if index < len(freqs) else None
        pairs.append({
            "mode": index,
            "shell_frequency_hz": None if hz is None else float(hz),
            "mac": value,
            "source": source,
            "archive": archive,
            "locator": "nodal U",
        })
    return {
        "status": "loaded",
        "source": source,
        "archive": archive,
        "n_pairs": n,
        "pairs": pairs,
    }


def span_deflection_rows(
        shell_stations_m: np.ndarray | None,
        shell_translation_m: np.ndarray | None,
        stored: StoredCommercial,
) -> dict[str, Any]:
    stations, resultant = _shell_resultant(shell_stations_m, shell_translation_m)
    commercial, archive = _load_span_profile(stored.span_profile)
    if stations is None:
        return {
            "status": "absent",
            "reason": "the dump has no spanwise shell deflection profile",
            "stations": [],
            "archive": archive,
        }
    if commercial is None:
        return {
            "status": "absent",
            "reason": "no stored commercial span deflection profile",
            "stations": [],
            "archive": archive,
        }
    comm_z, comm_u = commercial
    rows = []
    for station, value in zip(stations, resultant, strict=True):
        other = float(np.interp(station, comm_z, comm_u))
        denom = max(abs(value), abs(other), 1e-30)
        rows.append({
            "station_m": float(station),
            "shell_m": float(value),
            "commercial_m": other,
            "relative": abs(float(value) - other) / denom,
            "archive": archive,
            "locator": {"station_m": float(station)},
        })
    return {
        "status": "loaded",
        "archive": archive,
        "n_stations": len(rows),
        "stations": rows,
    }


def ply_mid_rows(
        shell_ply_mid: Sequence[Mapping[str, Any]] | None,
        stored: StoredCommercial,
) -> dict[str, Any]:
    commercial, archive = _load_ply_mid(stored)
    if not shell_ply_mid:
        return {
            "status": "absent",
            "reason": "shell-fem ply-mid stresses at element centroids are not stored",
            "pairs": [],
            "archive": archive,
        }
    if commercial is None:
        return {
            "status": "absent",
            "reason": "no stored MYSTRAN ply-mid stress at element centroids",
            "pairs": [],
            "archive": archive,
        }
    lookup = {
        (int(row["element_id"]), int(row["ply_index"])): row
        for row in commercial
        if "element_id" in row and "ply_index" in row
    }
    pairs = []
    unpaired = 0
    for row in shell_ply_mid:
        key = (int(row["element_id"]), int(row["ply_index"]))
        other = lookup.get(key)
        if other is None:
            unpaired += 1
            continue
        shell = np.asarray(row.get("stress_pa", ()), dtype=float).reshape(-1)
        mine = np.asarray(other.get("stress_pa", ()), dtype=float).reshape(-1)
        n = min(shell.size, mine.size)
        relative = None
        if n:
            denom = max(float(np.linalg.norm(shell[:n])), float(np.linalg.norm(mine[:n])), 1e-30)
            relative = float(np.linalg.norm(shell[:n] - mine[:n]) / denom)
        pairs.append({
            "element_id": key[0],
            "ply_index": key[1],
            "relative": relative,
            "shell_stress_pa": [float(v) for v in shell[:n]],
            "mystran_stress_pa": [float(v) for v in mine[:n]],
            "archive": archive,
            "locator": {
                "element_id": key[0],
                "ply_index": key[1],
                "station_m": row.get("station_m"),
                "region": row.get("region"),
                "through_thickness_m": row.get("through_thickness_m"),
            },
        })
    if not pairs:
        return {
            "status": "absent",
            "reason": "no common (element, ply) between shell-fem and MYSTRAN ply-mid",
            "pairs": [],
            "n_unpaired": unpaired,
            "archive": archive,
        }
    return {
        "status": "loaded",
        "archive": archive,
        "n_pairs": len(pairs),
        "n_unpaired": unpaired,
        "pairs": pairs,
    }


def stored_calculix_frd(roots: Sequence[str | Path] = ()) -> list[Path]:
    """CalculiX ``.frd`` files, if any exist. The reader is not added."""
    stored = find_stored_commercial(roots)
    return [] if stored.calculix_frd is None else [stored.calculix_frd]


def matrix_rows(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Benchmark-matrix rows. Empty solver cells stay absent."""
    rows = [
        _matrix_row("mode", "mac_shell_abaqus", "Mode shape MAC (Abaqus ODB U)",
                    _mac_cell(block, "abaqus"), "abaqus"),
        _matrix_row("mode", "mac_shell_mystran", "Mode shape MAC (MYSTRAN OP2)",
                    _mac_cell(block, "mystran"), "nastran_mystran"),
        _matrix_row("tip", "span_deflection_profile", "Span deflection profile",
                    _span_cell(block), _span_column(block)),
        _matrix_row("stress", "ply_mid_stress", "MYSTRAN ply-mid vs shell-fem",
                    _ply_cell(block), "nastran_mystran"),
    ]
    published = block.get("published")
    if isinstance(published, Mapping):
        for key, item in published.items():
            item = item if isinstance(item, Mapping) else {}
            rows.append(_matrix_row(
                str(item.get("check", "load")), str(key), str(item.get("label", key)),
                _published_cell(block, str(key)), "published"))
    return rows


class StoredCommercial:
    """Paths of commercial files that already exist on disk."""

    def __init__(
            self, *,
            abaqus_labels: Path | None = None,
            abaqus_modes: Sequence[Path] = (),
            op2_labels: Path | None = None,
            op2_modes: Sequence[Path] = (),
            mystran_op2: Path | None = None,
            mystran_f06: Path | None = None,
            calculix_frd: Path | None = None,
            span_profile: Path | None = None,
            ply_mid: Path | None = None,
    ) -> None:
        self.abaqus_labels = abaqus_labels
        self.abaqus_modes = tuple(abaqus_modes)
        self.op2_labels = op2_labels
        self.op2_modes = tuple(op2_modes)
        self.mystran_op2 = mystran_op2
        self.mystran_f06 = mystran_f06
        self.calculix_frd = calculix_frd
        self.span_profile = span_profile
        self.ply_mid = ply_mid

    def as_dict(self) -> dict[str, Any]:
        return {
            "abaqus_labels": _path(self.abaqus_labels),
            "abaqus_modes": [_path(path) for path in self.abaqus_modes],
            "op2_labels": _path(self.op2_labels),
            "op2_modes": [_path(path) for path in self.op2_modes],
            "mystran_op2": _path(self.mystran_op2),
            "mystran_f06": _path(self.mystran_f06),
            "calculix_frd": _path(self.calculix_frd),
            "span_profile": _path(self.span_profile),
            "ply_mid": _path(self.ply_mid),
        }


def _commercial_modes(
        stored: StoredCommercial,
) -> tuple[np.ndarray | None, str | None, str | None]:
    if stored.abaqus_labels is not None and stored.abaqus_modes:
        stacked = _stack_npy(stored.abaqus_modes)
        return stacked, "abaqus", str(stored.abaqus_labels)
    if stored.op2_labels is not None and stored.op2_modes:
        stacked = _stack_npy(stored.op2_modes)
        return stacked, "mystran", str(stored.op2_labels)
    return None, None, _path(stored.mystran_op2)


def _stack_npy(paths: Sequence[Path]) -> np.ndarray | None:
    blocks = []
    for path in paths:
        array = np.load(path)
        blocks.append(np.asarray(array, dtype=float).reshape(-1))
    if not blocks:
        return None
    width = {block.size for block in blocks}
    if len(width) != 1:
        return None
    return np.stack(blocks, axis=0)


def _mode_matrix(modes: np.ndarray | None) -> np.ndarray | None:
    if modes is None:
        return None
    array = np.asarray(modes, dtype=float)
    if array.size == 0:
        return None
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim == 3:
        return array.reshape(array.shape[0], -1)
    return array


def _shell_resultant(
        stations: np.ndarray | None, translation: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if stations is None or translation is None:
        return None, None
    z = np.asarray(stations, dtype=float).reshape(-1)
    u = np.asarray(translation, dtype=float)
    if z.size == 0 or u.size == 0:
        return None, None
    if u.ndim == 1:
        resultant = np.abs(u.reshape(-1))
    else:
        resultant = np.linalg.norm(u.reshape(u.shape[0], -1)[:, :3], axis=1)
    n = min(z.size, resultant.size)
    return z[:n], resultant[:n]


def _load_span_profile(
        path: Path | None,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None, str(path)
    stations = raw.get("stations_m")
    translation = raw.get("translation_m", raw.get("resultant_m"))
    z, u = _shell_resultant(
        None if stations is None else np.asarray(stations, dtype=float),
        None if translation is None else np.asarray(translation, dtype=float),
    )
    if z is None or u is None:
        return None, str(path)
    order = np.argsort(z)
    return (z[order], u[order]), str(path)


def _load_ply_mid(
        stored: StoredCommercial,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if stored.ply_mid is not None and stored.ply_mid.is_file():
        raw = json.loads(stored.ply_mid.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("pairs"), list):
            pairs = [row for row in raw["pairs"] if isinstance(row, dict)]
            return pairs, str(stored.ply_mid)
        if isinstance(raw, list):
            pairs = [row for row in raw if isinstance(row, dict)]
            return pairs, str(stored.ply_mid)
    if stored.mystran_f06 is not None and stored.mystran_f06.is_file():
        from tidalshell.solvers.runner import SolverResult

        result = SolverResult(
            stored.mystran_f06, 0, True, stored.mystran_f06, None)
        tables = result.ply_stresses()
        if not tables:
            return None, str(stored.mystran_f06)
        subcase = tables[min(tables)]
        pairs = [
            {
                "element_id": int(eid),
                "ply_index": int(ply) - 1,
                "stress_pa": [float(v) for v in stress],
            }
            for (eid, ply), stress in subcase.items()
        ]
        return pairs, str(stored.mystran_f06)
    return None, None


def _existing(matches: Any) -> list[Path]:
    return [Path(path) for path in matches if Path(path).is_file()]


def _first(folder: Path, patterns: Sequence[str]) -> Path | None:
    for pattern in patterns:
        found = _existing(folder.glob(pattern))
        if found:
            return found[0]
    return None


def _path(path: Path | None) -> str | None:
    return None if path is None else str(path)


def _mac_cell(block: Mapping[str, Any], source: str) -> str | None:
    mac_block = block.get("mac") if isinstance(block.get("mac"), dict) else {}
    if mac_block.get("status") != "loaded" or mac_block.get("source") != source:
        return None
    pairs = mac_block.get("pairs") if isinstance(mac_block.get("pairs"), list) else []
    values = [
        pair.get("mac") for pair in pairs
        if isinstance(pair, dict) and isinstance(pair.get("mac"), (int, float))
    ]
    if not values:
        return None
    return f"{float(values[0]):.6g}"


def _span_cell(block: Mapping[str, Any]) -> str | None:
    span = block.get("span_deflection") if isinstance(block.get("span_deflection"), dict) else {}
    if span.get("status") != "loaded":
        return None
    n = span.get("n_stations")
    return None if not isinstance(n, int) else f"{n} stations"


def _span_column(block: Mapping[str, Any]) -> str | None:
    span = block.get("span_deflection") if isinstance(block.get("span_deflection"), dict) else {}
    if span.get("status") != "loaded":
        return None
    archive = str(span.get("archive") or "").lower()
    if "op2" in archive or "mystran" in archive:
        return "nastran_mystran"
    return "abaqus"


def _ply_cell(block: Mapping[str, Any]) -> str | None:
    ply = block.get("ply_mid") if isinstance(block.get("ply_mid"), dict) else {}
    if ply.get("status") != "loaded":
        return None
    n = ply.get("n_pairs")
    return None if not isinstance(n, int) else f"{n} pairs"


def _published_cell(block: Mapping[str, Any], name: str) -> str | None:
    published = block.get("published") if isinstance(block.get("published"), dict) else {}
    item = published.get(name) if isinstance(published.get(name), dict) else {}
    if item.get("status") != "loaded":
        return None
    files = item.get("files")
    if isinstance(files, list) and files:
        return ", ".join(str(name) for name in files)
    source = item.get("source")
    return str(source) if isinstance(source, str) and source else "held"


def _matrix_row(
        check: str, quantity: str, label: str, cell: str | None, column: str | None,
) -> dict[str, Any]:
    from .benchmark_matrix_schema import annotate_row, set_solver

    row = annotate_row(
        {
            "check": check,
            "convention": "commercial",
            "quantity": quantity,
            "label": label,
            "median": None,
            "worst": None,
            "worst_z": None,
            "gate": None,
            "gate_status": None,
            "pass": None,
            "detail": {"stored_only": True},
        }
    )
    if cell and column:
        set_solver(row, column, cell)
    return row
