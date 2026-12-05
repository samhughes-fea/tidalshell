"""Condensed refined zigzag on the same 6-DOF mesh as FSDT.

The production shell stays FSDT with outer-face CLPT recovery. This module
builds the labelled variant: ``RefinedZigZagModel(condensed=True)`` and
through-thickness stress from the exact recoverer plus 3D equilibrium, at
the bottom, mid and top of every ply. It does not promote that rung and
does not invent allowables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..model_options import ModelOptions

_STACK_POSITIONS = ("bottom", "mid", "top")
_RECOVERER = "exact+equilibrium"


def kinematics_name(options: ModelOptions) -> str:
    """shell-fem kinematics class for the selected rung."""
    return options.shell_kinematics


def uses_stack_recovery(options: ModelOptions) -> bool:
    """True on the labelled zigzag rung. The FSDT default stays outer-face CLPT."""
    return options.shell_kinematics == "condensed_refined_zigzag"


@dataclass
class StackField:
    """Whole-stack ply samples in the same layout ``_ply`` already stores."""

    element_ids: np.ndarray
    face: np.ndarray
    ply_index: np.ndarray
    z: np.ndarray
    xyz: np.ndarray
    strain_global: np.ndarray
    strain_mechanical: np.ndarray
    strain_material: np.ndarray
    stress_global: np.ndarray
    stress_material: np.ndarray
    shear_global: np.ndarray
    shear_material: np.ndarray
    normal_stress: np.ndarray
    recoverer: str = _RECOVERER


def stack_stress_strain(solved: Any) -> StackField:
    """Exact in-plane stress and equilibrium transverse stress through every ply.

    Samples the element centroid, not only the outer faces. Failure indices are
    left to the caller from stored allowables; none are invented here.
    """
    from shell_fem import EquilibriumStressRecoverer

    shells = solved.mesh.shell_elements
    if not shells:
        raise ValueError("the mesh has no shell elements")
    recoverer = EquilibriumStressRecoverer(solved)
    rows: dict[str, list[Any]] = {key: [] for key in (
        "eid", "face", "ply", "z", "xyz", "eg", "em", "emat", "sg", "sm", "tg", "tm", "sz")}
    for element in shells:
        u = solved.element_displacements(element.element_id)
        xi, eta = element.NATURAL_CENTROID
        xyz = element.centroid
        for _ply_index, (z_bottom, z_top) in enumerate(element.laminate.ply_bounds()):
            z_bottom = float(z_bottom)
            z_top = float(z_top)
            samples = (
                (_STACK_POSITIONS[0], z_bottom, "above"),
                (_STACK_POSITIONS[1], 0.5 * (z_bottom + z_top), "above"),
                (_STACK_POSITIONS[2], z_top, "below"),
            )
            for face, z, side in samples:
                point = recoverer.recover(element, u, z, xi, eta, side=side)
                ply = element.laminate.plies[point.ply_index]
                rows["eid"].append(element.element_id)
                rows["face"].append(face)
                rows["ply"].append(point.ply_index)
                rows["z"].append(point.z)
                rows["xyz"].append(xyz)
                rows["eg"].append(point.strain_total)
                rows["em"].append(point.strain_mechanical)
                rows["emat"].append(ply.to_material_strain(point.strain_mechanical))
                rows["sg"].append(point.stress_global)
                rows["sm"].append(point.stress_material)
                rows["tg"].append(point.shear_global)
                rows["tm"].append(point.shear_material)
                rows["sz"].append(point.normal_stress)
    return StackField(
        np.asarray(rows["eid"]), np.asarray(rows["face"]), np.asarray(rows["ply"]),
        np.asarray(rows["z"], dtype=float), np.asarray(rows["xyz"], dtype=float),
        np.asarray(rows["eg"], dtype=float), np.asarray(rows["em"], dtype=float),
        np.asarray(rows["emat"], dtype=float), np.asarray(rows["sg"], dtype=float),
        np.asarray(rows["sm"], dtype=float), np.asarray(rows["tg"], dtype=float),
        np.asarray(rows["tm"], dtype=float), np.asarray(rows["sz"], dtype=float),
    )


def same_dof_as_fsdt(mesh: Any) -> bool:
    """Condensed zigzag keeps the FSDT six degrees of freedom per node."""
    elements = getattr(mesh, "elements", ()) or getattr(mesh, "shell_elements", ())
    if not elements:
        return False
    first = elements[0]
    return int(first.dofs_per_node) == 6 and int(first.n_enrichment) == 0


def overlay_from_tracks(run: Any, rung: str) -> dict[str, dict[str, dict[str, float]]]:
    """Fidelity overlay for the selected kinematics. Unstored quantities stay out."""
    held: dict[str, float] = {}
    hashin = _peak_hashin(run)
    if hashin is not None:
        held["peak_hashin"] = hashin
    deflection = _peak_shell_deflection(run)
    if deflection is not None:
        held["peak_shell_deflection_m"] = deflection
    frequency = _first_shell_frequency(run)
    if frequency is not None:
        held["first_shell_frequency_hz"] = frequency
    if not held:
        return {}
    return {"shell_kinematics": {rung: held}}


def _peak_hashin(run: Any) -> float | None:
    for case in getattr(run, "run_cases", ()):
        tracks = getattr(case, "tracks", {})
        stress = tracks.get("outer_ply_clpt_stress") if isinstance(tracks, dict) else None
        if not isinstance(stress, dict):
            continue
        indices = stress.get("failure_indices")
        values = indices.get("indices") if isinstance(indices, dict) else None
        if not isinstance(values, dict):
            continue
        hashin = values.get("hashin")
        if isinstance(hashin, (int, float)) and not isinstance(hashin, bool):
            return float(hashin)
    return None


def _peak_shell_deflection(run: Any) -> float | None:
    for case in getattr(run, "run_cases", ()):
        tracks = getattr(case, "tracks", {})
        motion = tracks.get("shell_deflection") if isinstance(tracks, dict) else None
        if not isinstance(motion, dict):
            continue
        peak = motion.get("peak_translation_m")
        if isinstance(peak, (int, float)) and not isinstance(peak, bool):
            return float(peak)
    return None


def _first_shell_frequency(run: Any) -> float | None:
    for case in getattr(run, "run_cases", ()):
        tracks = getattr(case, "tracks", {})
        vibration = tracks.get("blade_vibration") if isinstance(tracks, dict) else None
        if not isinstance(vibration, dict):
            continue
        shell = vibration.get("shell")
        if not isinstance(shell, dict):
            continue
        values = shell.get("frequencies_hz")
        if isinstance(values, list) and values and isinstance(values[0], (int, float)):
            return float(values[0])
    return None
