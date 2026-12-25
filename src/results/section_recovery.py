"""Section 6x6 comparison and ply-point recovery from anisotropic-section-model.

tidalshell records the sibling commit and, until this module, never called it.
The production integrator stays ``src/section/props.py``. This path builds a
6x6 from ``ThinWalledSectionAnalysis``, compares named terms with
``thin_wall_properties`` and with published matrices in the private blade
catalogue (``PRIVATE_DATA_DIR``), and
recovers ply stress at wall points from 1d-fem section forces through
``SaintVenantRecovery``.

The kernel is not imported. Ply angles stay on the wall laminate, not on
geometry. No laminate sizing and no partial factors. A full catalogue-rotor
shell+beam pair is not solved here; those ply-point cells stay labelled absent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..io.private_data import blade_folder, private_data_root
from .result_levels import Locator

#: Production stiffness integrator. This module does not replace it.
PRODUCTION_INTEGRATOR = "tidalshell.section.props.thin_wall_properties"

# 1d-fem tertiary CSV / archive row: SF = N,Vy,Vz; SM = T,My,Mz.
ONEDFEM_FORCES: tuple[str, ...] = ("N", "Vy", "Vz", "T", "My", "Mz")
# anisotropic-section-model STRAINS/FORCES.
ASM_FORCES: tuple[str, ...] = ("N", "M_y", "M_z", "V_y", "V_z", "T")
_ONEDFEM_TO_ASM = (0, 4, 5, 1, 2, 3)

NAMED_TERMS: tuple[str, ...] = (
    "EA", "EI_flap", "EI_edge", "GJ", "GA_edge", "GA_flap",
)
# The solver's (ThinWalledSectionAnalysis) engine K is F = K @ psi about (y, z) =
# (chord, suction): flap is M_y, edge is M_z.
_ASM_NAMED_INDEX: dict[str, int] = {
    "EA": 0, "EI_flap": 1, "EI_edge": 2, "GA_edge": 3, "GA_flap": 4, "GJ": 5,
}

# Section contract 3 (SectionAnalysis, frame B): forces [F_X, F_Y, N, M_X, M_Y, M_Z] with
# X flapwise (suction), Y edgewise (TE). Flap bending is M_Y, edge bending M_X.
B_FORCES: tuple[str, ...] = ("F_X", "F_Y", "N", "M_X", "M_Y", "M_Z")
_B_NAMED_INDEX: dict[str, int] = {
    "EA": 2, "EI_flap": 4, "EI_edge": 3, "GA_edge": 1, "GA_flap": 0, "GJ": 5,
}

# windIO/BeamDyn K6 order as stored in a catalogue blade's published_sections.json.
WINDIO_K6_ORDER: tuple[str, ...] = (
    "shear_x", "shear_y", "axial_z", "bending_x", "bending_y", "torsion_z",
)

PLY_POINT_ABSENT: dict[str, Any] = {
    "status": "absent",
    "reason": (
        "no stored catalogue-rotor shell+beam pair with ply-level archives; "
        "ply-point comparison is on a small station"
    ),
    "cells": None,
}

_PUBLISHED_FILE = Path("reference_results/published_sections.json")

_FLOOR = 1e-30


# --------------------------------------------------------------------------- catalogue


def load_published(blade: str, *, station: int = 0) -> dict[str, Any]:
    """Named terms and, when stored, the published 6x6 at one station.

    ``blade`` is a catalogue key; the file is the blade folder's
    ``reference_results/published_sections.json``. Missing files are labelled
    absent; nothing is invented.
    """
    root = private_data_root()
    if root is None:
        return {"status": "absent", "reason": "the private blade catalogue is not present",
                "blade": blade}
    folder = blade_folder(root, blade)
    if folder is None:
        return {"status": "absent", "reason": f"no catalogue folder for {blade}", "blade": blade}
    path = folder / _PUBLISHED_FILE
    if not path.is_file():
        return {"status": "absent", "reason": f"{path.name} is not in the catalogue",
                "blade": blade, "path": str(path)}
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {"status": "absent", "reason": "published file is not an object", "blade": blade}
    stations = raw.get("stations")
    if not isinstance(stations, list) or not stations:
        return {"status": "absent", "reason": "published file has no stations", "blade": blade}
    index = min(max(int(station), 0), len(stations) - 1)
    row = stations[index]
    if not isinstance(row, dict):
        return {"status": "absent", "reason": "published station is not an object", "blade": blade}
    k6 = _matrix6(row.get("K6"))
    if k6 is None and isinstance(row.get("published"), dict):
        k6 = _matrix6(row["published"].get("K"))
    named = {name: _finite_float(row.get(name)) for name in NAMED_TERMS}
    return {
        "status": "loaded",
        "blade": blade,
        "path": str(path),
        "frame": raw.get("frame"),
        "schema": raw.get("schema"),
        "station_index": index,
        "span_fraction": row.get("span_fraction"),
        "named": named,
        "k6": None if k6 is None else k6.tolist(),
        "k6_order": list(WINDIO_K6_ORDER) if k6 is not None else None,
        "has_k6": k6 is not None,
    }


# --------------------------------------------------------------------------- 6x6


def named_from_asm(stiffness: np.ndarray) -> dict[str, float]:
    """EA, EI, GJ and shear terms from a solver 6x6 in ``ASM_FORCES`` (engine) order.

    For ``ThinWalledSectionAnalysis.stiffness``. A contract ``SectionAnalysis`` is in
    frame B: read it with ``named_from_section``.
    """
    k = np.asarray(stiffness, dtype=float)
    if k.shape != (6, 6):
        raise ValueError(f"ASM stiffness must be 6x6, got {k.shape}")
    return {name: float(k[i, i]) for name, i in _ASM_NAMED_INDEX.items()}


def named_from_section(analysis: Any) -> dict[str, float]:
    """EA, EI, GJ and shear terms from a contract-3 ``SectionAnalysis`` (frame B)."""
    frame = getattr(analysis, "frame", None)
    if frame != "B":
        raise ValueError(f"SectionAnalysis must be in frame B (section contract 3), got {frame!r}")
    k = np.asarray(analysis.stiffness, dtype=float)
    if k.shape != (6, 6):
        raise ValueError(f"SectionAnalysis stiffness must be 6x6, got {k.shape}")
    return {name: float(k[i, i]) for name, i in _B_NAMED_INDEX.items()}


def named_from_props(props: Any) -> dict[str, float | None]:
    """Named terms props.py stores. Shear stiffness is not one of them."""
    return {
        "EA": float(props.ea),
        "EI_flap": float(props.ei_flap),
        "EI_edge": float(props.ei_edge),
        "GJ": float(props.gj),
        "GA_edge": None,
        "GA_flap": None,
    }


def analyse_thin_walled(section: Any, laminates: Mapping[int, Any], *, hoop: str = "deformable"):
    """Build a ``ThinWalledSectionAnalysis``. Does not touch ``props.py``."""
    from anisotropic_section_model.thin_walled import ThinWalledSectionAnalysis

    return ThinWalledSectionAnalysis(section, dict(laminates), hoop=hoop)


def asm_stiffness(section: Any, laminates: Mapping[int, Any], *,
                  hoop: str = "deformable") -> np.ndarray:
    """6x6 Timoshenko stiffness, order ``ASM_FORCES``."""
    return np.asarray(analyse_thin_walled(section, laminates, hoop=hoop).stiffness, dtype=float)


def coupling_terms(stiffness: np.ndarray, *, floor: float = 1e-12) -> list[dict[str, Any]]:
    """Off-diagonal entries that props.py cannot store."""
    k = np.asarray(stiffness, dtype=float)
    out: list[dict[str, Any]] = []
    for i in range(6):
        for j in range(i + 1, 6):
            scale = float(np.sqrt(abs(k[i, i] * k[j, j])))
            if abs(float(k[i, j])) <= floor * max(scale, 1.0):
                continue
            out.append({
                "i": ASM_FORCES[i], "j": ASM_FORCES[j],
                "value": float(k[i, j]),
                "normalized": float(k[i, j] / scale) if scale > _FLOOR else None,
            })
    return out


def compare_named(
        left: Mapping[str, float | None],
        right: Mapping[str, float | None],
        *,
        left_name: str,
        right_name: str,
) -> dict[str, Any]:
    """Relative difference on each named term both sides hold."""
    terms: dict[str, Any] = {}
    for name in NAMED_TERMS:
        a, b = left.get(name), right.get(name)
        if a is None or b is None:
            terms[name] = {
                "absent": True,
                "reason": f"{left_name if a is None else right_name} does not store {name}",
                "left": None if a is None else float(a),
                "right": None if b is None else float(b),
            }
            continue
        denom = max(abs(float(a)), abs(float(b)), _FLOOR)
        terms[name] = {
            "absent": False,
            "left": float(a),
            "right": float(b),
            "relative": abs(float(a) - float(b)) / denom,
        }
    return {"left": left_name, "right": right_name, "terms": terms}


def compare_asm_to_props(
        stiffness: np.ndarray, props: Any, *, couplings: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """ASM 6x6 against ``thin_wall_properties``. Production integrator is unchanged."""
    k = np.asarray(stiffness, dtype=float)
    found = list(couplings) if couplings is not None else coupling_terms(k)
    return {
        "production_integrator": PRODUCTION_INTEGRATOR,
        "asm_order": list(ASM_FORCES),
        "named": compare_named(
            named_from_asm(k), named_from_props(props),
            left_name="anisotropic-section-model", right_name="tidalshell.section.props",
        ),
        "asm_couplings": found,
        "props_couplings": [],
    }


def compare_asm_to_published(
        stiffness: np.ndarray | None, blade: str, *, station: int = 0,
) -> dict[str, Any]:
    """ASM 6x6 against a published station. Absent when this step does not build the blade."""
    published = load_published(blade, station=station)
    absent = {"status": "absent", "reason": f"{blade} ThinWalledSection is not built in this step"}
    if stiffness is None:
        return {"blade": blade, "asm_vs_published": absent, "published": published}
    if published.get("status") != "loaded":
        return {
            "blade": blade,
            "asm_vs_published": {
                "status": "absent",
                "reason": published.get("reason", "published station missing"),
            },
            "published": published,
        }
    named_pub = {
        name: published["named"].get(name) for name in NAMED_TERMS
    }
    return {
        "blade": blade,
        "asm_vs_published": compare_named(
            named_from_asm(stiffness), named_pub,
            left_name="anisotropic-section-model", right_name=f"published {blade}",
        ),
        "published": published,
    }


# --------------------------------------------------------------------------- forces and recovery


def forces_from_onedfem(row: np.ndarray) -> np.ndarray:
    """Map a 1d-fem section-force row onto ASM ``FORCES``."""
    fem = np.asarray(row, dtype=float).reshape(-1)
    if fem.size < 6:
        raise ValueError(f"1d-fem section forces need 6 entries, got {fem.size}")
    return np.asarray([fem[i] for i in _ONEDFEM_TO_ASM], dtype=float)


def section_forces_at_station(
        archive: Any, station_m: float, *, group: str = "element",
) -> np.ndarray:
    """Nearest-station 1d-fem row from a beam archive, already in ASM order."""
    stations = np.asarray(archive.arrays[f"{group}_station_m"], dtype=float)
    forces = np.asarray(archive.arrays[f"{group}_section_forces"], dtype=float)
    if stations.size == 0 or forces.size == 0:
        raise ValueError("beam archive has no section forces")
    index = int(np.argmin(np.abs(stations - station_m)))
    return forces_from_onedfem(forces[index])


def shell_forces_at_station(
        gauss: Any, station_m: float, width_m: float, *,
        span_axis: int = 0, station_tol: float = 0.02,
) -> np.ndarray:
    """ASM section forces from shell Gauss resultants averaged across the width."""
    xyz = np.asarray(gauss.xyz, dtype=float)
    mask = np.abs(xyz[:, span_axis] - station_m) <= station_tol
    if not np.any(mask):
        raise ValueError(f"no Gauss points within {station_tol} m of station {station_m}")
    nxx = float(np.mean(np.asarray(gauss.N, dtype=float)[mask, 0]))
    mxx = float(np.mean(np.asarray(gauss.M, dtype=float)[mask, 0]))
    q = np.asarray(gauss.Q, dtype=float)
    qxz = float(np.mean(q[mask, 1])) if q.shape[1] > 1 else 0.0
    # N, M_y, M_z, V_y, V_z, T. M_xx and Q_xz integrate across the width.
    return np.array([
        nxx * width_m, mxx * width_m, 0.0, 0.0, qxz * width_m, 0.0,
    ], dtype=float)


@dataclass(frozen=True)
class RecoveredPly:
    """One ply sample from ``SaintVenantRecovery`` / ``through_thickness``."""

    locator: Locator
    wall_id: int
    s: float
    position: np.ndarray
    stress_wall: np.ndarray
    stress_ply: np.ndarray


def recover_plies(
        analysis: Any,
        forces: np.ndarray,
        samples: Sequence[tuple[int, float, str]],
        *,
        station_m: float,
        points_per_ply: int = 3,
) -> list[RecoveredPly]:
    """Ply stress at wall points. ``samples`` are ``(wall_id, s, region)``."""
    from anisotropic_section_model.thin_walled.stress_recovery import SaintVenantRecovery

    recovery = SaintVenantRecovery(analysis)
    f = np.asarray(forces, dtype=float).reshape(6)
    out: list[RecoveredPly] = []
    for wall_id, s, region in samples:
        point = recovery.at(int(wall_id), float(s), f, points_per_ply=points_per_ply)
        for ply in point.plies:
            locator = Locator(
                float(station_m), str(region), int(wall_id),
                ply_index=int(ply.ply), through_thickness_m=float(ply.n),
            )
            out.append(RecoveredPly(
                locator, int(wall_id), float(s), np.asarray(point.position, dtype=float),
                np.asarray(ply.stress_wall, dtype=float),
                np.asarray(ply.stress_ply, dtype=float),
            ))
    return out


def wall_samples(
        analysis: Any, regions: Mapping[int, str], *, fraction: float = 0.5,
) -> list[tuple[int, float, str]]:
    """One interior point per wall, labelled by region (cap, skin, web)."""
    samples: list[tuple[int, float, str]] = []
    section = analysis.section
    for wall in section.walls:
        length = float(section.length(wall))
        s = float(np.clip(fraction, 1e-6, 1.0 - 1e-6) * length)
        region = regions.get(int(wall.wall_id), "skin")
        samples.append((int(wall.wall_id), s, region))
    return samples


def compare_ply_points(
        recovered: Sequence[RecoveredPly],
        shell: Mapping[str, np.ndarray] | Any,
        *,
        station_tol: float = 0.02,
        thickness_tol: float = 5e-5,
) -> dict[str, Any]:
    """Match recovered plies to shell ``PlyPointField`` / archive rows by locator."""
    stations, regions, ply_index, through, material, global_stress = _shell_ply_columns(shell)
    pairs: list[dict[str, Any]] = []
    unpaired = 0
    for row in recovered:
        loc = row.locator
        match = _nearest_shell(
            loc, stations, regions, ply_index, through, station_tol, thickness_tol)
        if match is None:
            unpaired += 1
            continue
        beam = np.asarray(row.stress_ply, dtype=float).reshape(-1)
        shell_m = np.asarray(material[match], dtype=float).reshape(-1)
        n = min(beam.size, shell_m.size)
        relative = _relative_vec(beam[:n], shell_m[:n])
        axial_beam = (
            float(row.stress_wall.reshape(-1)[0]) if row.stress_wall.size else float("nan"))
        if global_stress is None:
            axial_shell = float("nan")
        else:
            axial_shell = float(global_stress[match].reshape(-1)[0])
        pairs.append({
            "station_m": loc.station_m,
            "region": loc.region,
            "ply_index": loc.ply_index,
            "through_thickness_m": loc.through_thickness_m,
            "relative": relative,
            "relative_axial": _relative_scalar(axial_beam, axial_shell),
            "beam_stress_ply": [float(v) for v in beam[:n]],
            "shell_stress_material": [float(v) for v in shell_m[:n]],
            "beam_sigma_xx": axial_beam,
            "shell_sigma_xx": axial_shell,
        })
    return {
        "n_recovered": len(recovered),
        "n_pairs": len(pairs),
        "n_unpaired": unpaired,
        "by_region": _group_relative(pairs, "region"),
        "by_span": _group_span(pairs),
        "pairs": pairs,
        "catalogue_rotor": dict(PLY_POINT_ABSENT),
    }


def _shell_ply_columns(
        shell: Mapping[str, np.ndarray] | Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    arrays = getattr(shell, "arrays", None)
    if arrays is not None:
        return (
            np.asarray(arrays["ply_station_m"], dtype=float),
            np.asarray(arrays["ply_region"]),
            np.asarray(arrays["ply_ply_index"], dtype=int),
            np.asarray(arrays["ply_through_thickness_m"], dtype=float),
            np.asarray(arrays["ply_stress_material"], dtype=float),
            np.asarray(arrays["ply_stress_global"], dtype=float),
        )
    field = shell
    xyz = np.asarray(field.xyz, dtype=float)
    span = xyz[:, 0] if xyz.size else np.zeros(0)
    n = int(np.asarray(field.ply_index).shape[0])
    region = np.array(["skin"] * n)
    return (
        span,
        region,
        np.asarray(field.ply_index, dtype=int),
        np.asarray(field.z, dtype=float),
        np.asarray(field.stress_material, dtype=float),
        np.asarray(field.stress_global, dtype=float),
    )


def _nearest_shell(
        loc: Locator,
        stations: np.ndarray,
        regions: np.ndarray,
        ply_index: np.ndarray,
        through: np.ndarray,
        station_tol: float,
        thickness_tol: float,
) -> int | None:
    if stations.size == 0:
        return None
    ply_ok = ply_index == loc.ply_index
    region_ok = np.array([str(r) == loc.region for r in regions])
    station_ok = np.abs(stations - loc.station_m) <= station_tol
    thick_ok = np.abs(through - loc.through_thickness_m) <= thickness_tol
    hit = np.where(ply_ok & region_ok & station_ok & thick_ok)[0]
    if hit.size == 0:
        return None
    score = (
        np.abs(stations[hit] - loc.station_m)
        + np.abs(through[hit] - loc.through_thickness_m)
    )
    return int(hit[int(np.argmin(score))])


def _group_relative(pairs: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in pairs:
        groups.setdefault(str(row[key]), []).append(row)
    return {name: _relative_stats(rows) for name, rows in groups.items()}


def _group_span(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not pairs:
        return {}
    stations = sorted({round(float(row["station_m"]), 6) for row in pairs})
    out: dict[str, Any] = {}
    for station in stations:
        rows = [
            row for row in pairs
            if abs(float(row["station_m"]) - station) <= 1e-9
        ]
        if rows:
            out[f"{station:.6g}"] = _relative_stats(rows)
    return out


def _relative_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rel = [float(row["relative"]) for row in rows]
    axial = [float(row["relative_axial"]) for row in rows]
    return {
        "n": len(rows),
        "max_relative": max(rel),
        "mean_relative": float(np.mean(rel)),
        "max_relative_axial": max(axial),
        "mean_relative_axial": float(np.mean(axial)),
    }


def _relative_vec(left: np.ndarray, right: np.ndarray, floor: float = 1.0) -> float:
    denom = max(float(np.linalg.norm(right)), float(np.linalg.norm(left)), float(floor))
    return float(np.linalg.norm(np.asarray(left) - np.asarray(right)) / denom)


def _relative_scalar(left: float, right: float, floor: float = 1.0) -> float:
    if not np.isfinite(left) or not np.isfinite(right):
        return float("nan")
    denom = max(abs(float(left)), abs(float(right)), float(floor))
    return abs(float(left) - float(right)) / denom


def _matrix6(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.shape != (6, 6):
        return None
    return array


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number
