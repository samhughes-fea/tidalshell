"""Shared shape of ``scripts/benchmark_matrix.py`` ``report.json``.

One matrix. Selection fields sit on each blade. Each row names the workflow
stage it checks and may carry solver columns. A missing publication, binary,
or deck leaves that solver cell absent. Absolute numbers are copied from a
publication or a stored result only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import yaml

# Same column keys as the reference-rotor table. Shell and beam are two models.
SOLVER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("published", "Published"),
    ("shell", "Tidalshell shell"),
    ("beam", "Tidalshell beam"),
    ("section_tool", "Section tool"),
    ("calculix", "CalculiX"),
    ("nastran_mystran", "Nastran or MYSTRAN"),
    ("abaqus", "Abaqus"),
    ("openfast_elastodyn", "OpenFAST ElastoDyn"),
    ("openfast_beamdyn", "OpenFAST BeamDyn"),
)
SOLVER_COLUMN_KEYS = frozenset(key for key, _label in SOLVER_COLUMNS)

DEFAULT_REPORT_PATH = Path("runs/benchmark_matrix/report.json")

_STAGE_BY_CHECK = {
    "section": "geometry/sections",
    "axis": "geometry/sections",
    "reference": "geometry/sections",
    "mass": "mass",
    "mode": "vibration",
    "buckling": "deflection/buckling/strength",
    "tip": "deflection/buckling/strength",
    "stress": "deflection/buckling/strength",
    "load": "loads",
}

_PUBLISHED_GLOBAL_KEYS = (
    "sections",
    "mass",
    "modes",
    "deflection",
    "buckling",
    "loads",
)


def workflow_stage(check: str) -> str:
    """Workflow stage the row validates."""
    return _STAGE_BY_CHECK.get(check, check)


def annotate_row(row: MutableMapping[str, Any]) -> dict[str, Any]:
    """Add ``stage`` and an empty ``solvers`` map when missing."""
    out = dict(row)
    check = str(out.get("check") or "")
    out["stage"] = out.get("stage") or workflow_stage(check)
    solvers = out.get("solvers")
    if not isinstance(solvers, dict):
        out["solvers"] = {}
    else:
        out["solvers"] = {key: value for key, value in solvers.items() if key in SOLVER_COLUMN_KEYS}
    return out


def set_solver(row: MutableMapping[str, Any], column: str, value: str) -> None:
    """Set one solver cell. ``column`` must be a known key."""
    if column not in SOLVER_COLUMN_KEYS:
        raise KeyError(column)
    solvers = row.setdefault("solvers", {})
    if not isinstance(solvers, dict):
        raise TypeError("solvers must be a dict")
    solvers[column] = value


def load_report(path: str | Path) -> dict[str, Any]:
    """Load ``report.json``. Missing file is an empty report."""
    report_path = Path(path)
    if not report_path.is_file():
        return {}
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    return doc if isinstance(doc, dict) else {}


def selection_for_blade(
    reference_root: str | Path,
    blade: str,
    *,
    element_count: int | None = None,
    length_m: float | None = None,
) -> dict[str, Any]:
    """Four selection fields for one catalogue blade.

    Absent files leave the matching field empty or ``held`` false. Nothing is
    invented: length and element count stay absent until a published length or
    a stored mesh count is supplied.
    """
    root = Path(reference_root)
    entry, folder = _catalogue_blade(root, blade)
    ply = _ply_book(folder, entry)
    published = _published_global(folder)
    deck = _openfast_deck(entry)
    size: dict[str, Any] = {}
    if length_m is not None:
        size["length_m"] = float(length_m)
    else:
        published_length = _published_length(folder)
        if published_length is not None:
            size["length_m"] = published_length
    if element_count is not None:
        size["element_count"] = int(element_count)
    return {
        "ply_book": ply,
        "published_global_results": published,
        "size": size,
        "openfast_deck": deck,
    }


def seed_published_rows(reference_root: str | Path, blade: str) -> list[dict[str, Any]]:
    """Rows whose only filled solver cell is ``published``, from reference_results.

    No mesh and no solve. A quantity with no published value is omitted.
    """
    root = Path(reference_root)
    _entry, folder = _catalogue_blade(root, blade)
    if folder is None:
        return []
    path = folder / "reference_results" / "reference_results.yaml"
    if not path.is_file():
        return []
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return []
    results = doc.get("results")
    if not isinstance(results, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        quantity = item.get("quantity")
        if not isinstance(quantity, str) or not quantity:
            continue
        check, stage = _published_check(quantity)
        cell = _published_cell(item)
        if cell is None:
            continue
        row = annotate_row(
            {
                "check": check,
                "stage": stage,
                "convention": "publication",
                "quantity": quantity,
                "median": None,
                "worst": None,
                "worst_z": None,
                "gate": None,
                "gate_status": None,
                "pass": None,
                "detail": {
                    "source": item.get("source"),
                    "units": item.get("units") or item.get("unit"),
                    "condition": item.get("condition"),
                },
            }
        )
        set_solver(row, "published", cell)
        rows.append(row)
    return rows


def attach_suite_solver_rows(
        stored: Mapping[str, Mapping[str, str]] | None,
) -> list[dict[str, Any]]:
    """Stored shell-fem / 1d-fem cells for the suite's own solvers.

    ``stored`` maps a quantity (see ``labels`` below) to its ``shell`` and
    ``beam`` figures, as text, from a stored case report. No solve; an empty or
    missing mapping gives no rows.
    """
    if not stored:
        return []
    rows: list[dict[str, Any]] = []
    labels = {
        "tip_translation_m": ("tip", "Tip translation (m)"),
        "comparison_station_m": ("tip", "Comparison station (m)"),
        "shell_to_beam_ratio": ("tip", "Shell-to-beam ratio"),
        "peak_stress_mpa": ("stress", "Peak stress (MPa)"),
        "peak_stress_station_m": ("stress", "Peak stress station (m)"),
        "peak_stress_difference_mpa": ("stress", "Peak stress difference (MPa)"),
        "buckling_load_factor": ("buckling", "Buckling load factor"),
        "first_frequency_hz": ("mode", "First frequency (Hz)"),
    }
    for key, values in stored.items():
        if key not in labels:
            continue
        check, label = labels[key]
        row = annotate_row(
            {
                "check": check,
                "convention": "suite",
                "quantity": key,
                "label": label,
                "median": None,
                "worst": None,
                "worst_z": None,
                "gate": None,
                "gate_status": None,
                "pass": None,
                "detail": {"case_id": "1.2@U_out"},
            }
        )
        for column, text in values.items():
            set_solver(row, column, text)
        rows.append(row)
    return rows


def published_cells_from_report(
    report: Mapping[str, Any],
    blade: str,
) -> tuple[tuple[str, str, str], ...]:
    """``(quantity_key, label, published_text)`` from the matrix report.

    Only rows with a ``solvers.published`` cell are returned. Empty frequency
    stays absent when the report has no published frequency.
    """
    block = _blade_block(report, blade)
    if block is None:
        return ()
    rows = block.get("rows")
    if not isinstance(rows, list):
        return ()
    out: list[tuple[str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        solvers = row.get("solvers")
        if not isinstance(solvers, dict):
            continue
        published = solvers.get("published")
        if not isinstance(published, str) or not published:
            continue
        quantity = row.get("quantity")
        if not isinstance(quantity, str) or not quantity:
            continue
        label = row.get("label")
        if not isinstance(label, str) or not label:
            label = quantity.replace("_", " ")
        out.append((quantity, label, published))
    return tuple(out)


def merge_case_report(
    prior: Mapping[str, Any] | None,
    *,
    selection: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    seconds: float | None = None,
    mesh: Mapping[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build one case block with selection, annotated rows, and mesh."""
    annotated = [annotate_row(dict(row)) for row in rows]
    out: dict[str, Any] = {
        "selection": dict(selection),
        "rows": annotated,
        "notes": notes,
    }
    if seconds is not None:
        out["seconds"] = float(seconds)
    if mesh is not None:
        out["mesh"] = dict(mesh)
        count = mesh.get("elements")
        if isinstance(count, int):
            size = out["selection"].setdefault("size", {})
            if isinstance(size, dict) and "element_count" not in size:
                size["element_count"] = count
    if prior:
        for key in ("seconds",):
            if key not in out and key in prior:
                out[key] = prior[key]
    return out


def _blade_block(report: Mapping[str, Any], blade: str) -> Mapping[str, Any] | None:
    if blade in report and isinstance(report[blade], dict):
        return report[blade]
    # Case names may be variants (<blade>_oml). Prefer exact, then prefix.
    if blade in report:
        block = report[blade]
        return block if isinstance(block, dict) else None
    matches = [
        report[name]
        for name, block in report.items()
        if isinstance(block, dict) and (name == blade or name.startswith(f"{blade}_"))
    ]
    return matches[0] if len(matches) == 1 else (matches[0] if matches else None)


def _catalogue_blade(
    root: Path, blade: str
) -> tuple[dict[str, Any] | None, Path | None]:
    catalogue = root / "catalogue.yaml"
    if not catalogue.is_file():
        return None, None
    doc = yaml.safe_load(catalogue.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return None, None
    blades = doc.get("blades")
    if not isinstance(blades, dict):
        return None, None
    entry = blades.get(blade)
    if not isinstance(entry, dict):
        return None, None
    folder_name = entry.get("folder")
    if not isinstance(folder_name, str) or not folder_name:
        return entry, None
    folder = root / folder_name
    return entry, folder if folder.is_dir() else None


def _ply_book(folder: Path | None, entry: dict[str, Any] | None) -> dict[str, Any]:
    if entry is None:
        return {"held": False, "detail": "blade not in the catalogue"}
    inputs = entry.get("inputs")
    if not isinstance(inputs, list):
        return {"held": False, "detail": "catalogue lists no inputs"}
    held_files: list[str] = []
    for item in inputs:
        if not isinstance(item, dict):
            continue
        fmt = item.get("format")
        name = item.get("file")
        if not isinstance(name, str) or not name:
            continue
        if fmt in {"sector_layup", "numad"}:
            held_files.append(f"{fmt}:{name}")
            continue
        if fmt == "windio" and folder is not None:
            path = folder / name
            if _windio_has_station_layup(path):
                held_files.append(f"windio:{name}")
    if held_files:
        return {"held": True, "detail": ", ".join(held_files)}
    return {"held": False, "detail": "no station layup on file"}


def _windio_has_station_layup(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(doc, dict):
        return False
    return _find_layer_stack(doc)


def _find_layer_stack(node: object) -> bool:
    if isinstance(node, dict):
        layers = node.get("layers")
        if isinstance(layers, list) and layers:
            first = layers[0]
            if isinstance(first, dict) and (
                "material" in first or "thickness" in first or "name" in first
            ):
                return True
        for value in node.values():
            if _find_layer_stack(value):
                return True
    elif isinstance(node, list):
        for item in node:
            if _find_layer_stack(item):
                return True
    return False


def _published_global(folder: Path | None) -> dict[str, bool]:
    flags = {key: False for key in _PUBLISHED_GLOBAL_KEYS}
    if folder is None:
        return flags
    path = folder / "reference_results" / "reference_results.yaml"
    if not path.is_file():
        return flags
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return flags
    if not isinstance(doc, dict):
        return flags
    results = doc.get("results")
    if not isinstance(results, list):
        return flags
    for item in results:
        if not isinstance(item, dict):
            continue
        quantity = item.get("quantity")
        if not isinstance(quantity, str):
            continue
        lower = quantity.lower()
        if "section" in lower:
            flags["sections"] = True
        if "mass" in lower:
            flags["mass"] = True
        if lower.startswith("frequency") or "mode" in lower:
            flags["modes"] = True
        if "deflection" in lower or "tip" in lower:
            flags["deflection"] = True
        if "buckl" in lower:
            flags["buckling"] = True
        if any(token in lower for token in ("load", "moment", "thrust", "power", "del")):
            flags["loads"] = True
    return flags


def _openfast_deck(entry: dict[str, Any] | None) -> dict[str, Any]:
    if entry is None:
        return {"held": False, "path": None}
    model = entry.get("model")
    if isinstance(model, str) and model:
        return {"held": True, "path": model}
    dlc = entry.get("dlc")
    if isinstance(dlc, dict):
        path = dlc.get("model")
        if isinstance(path, str) and path:
            return {"held": True, "path": path}
    return {"held": False, "path": None}


def _published_length(folder: Path | None) -> float | None:
    if folder is None:
        return None
    path = folder / "reference_results" / "reference_results.yaml"
    if not path.is_file():
        return None
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(doc, dict):
        return None
    results = doc.get("results")
    if not isinstance(results, list):
        return None
    for item in results:
        if not isinstance(item, dict):
            continue
        if item.get("quantity") != "blade_length":
            continue
        value = item.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _published_check(quantity: str) -> tuple[str, str]:
    lower = quantity.lower()
    if "section" in lower:
        return "section", "geometry/sections"
    if "mass" in lower:
        return "mass", "mass"
    if lower.startswith("frequency") or "mode" in lower:
        return "mode", "vibration"
    if "buckl" in lower:
        return "buckling", "deflection/buckling/strength"
    if "deflection" in lower or (lower.startswith("tip") and "force" not in lower):
        return "tip", "deflection/buckling/strength"
    if any(token in lower for token in ("load", "moment", "thrust", "power", "del")):
        return "load", "loads"
    return "reference", "geometry/sections"


def _published_cell(item: Mapping[str, Any]) -> str | None:
    value = item.get("value")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return f"{float(value):.6g}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    # File-backed publications (e.g. section_properties → published_sections.json)
    file_name = item.get("file")
    if isinstance(file_name, str) and file_name:
        source = item.get("source")
        where = ""
        if isinstance(source, dict) and isinstance(source.get("where"), str):
            where = source["where"]
        return where or file_name
    return None
