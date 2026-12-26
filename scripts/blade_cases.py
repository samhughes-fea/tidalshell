"""Mesh cases of the solver-report blade, and mode typing, shared by the scripts."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from tidalshell.app import BladeModel
from tidalshell.params import ModelParams

#: tip moment of the stiffness runs [N m]; the response is linear, so it only sets the scale
M0 = 1.0e4

#: zone boundaries forced in the "-shift" cases: inside the 2.23-4.0 m zone of the x1 mesh,
#: so the 2.4-3.9 m compliance hump either follows the boundaries (mesh) or stays (model)
SHIFT_BOUNDARIES = (3.0,)


def case_params(name: str) -> ModelParams:
    """``x<f>`` scales both element sizes by f; a ``-shift`` suffix forces extra zone
    boundaries."""
    from conftest import small_params

    p = small_params()
    parts = name.split("-")
    f = float(parts[0].lstrip("x"))
    m = replace(p.mesh, chord_element_size=p.mesh.chord_element_size * f,
                span_element_size=p.mesh.span_element_size * f)
    for extra in parts[1:]:
        if extra == "shift":
            m = replace(m, zone_boundaries=SHIFT_BOUNDARIES)
        else:
            raise ValueError(f"unknown case modifier {extra!r}")
    return replace(p, mesh=m)


def classify_shapes(model: BladeModel, xyz: np.ndarray, shapes: list[np.ndarray],
                    freqs: list[float]) -> list[dict[str, Any]]:
    """Flap / edge / torsion type of each mode from the mean tip motion (nodes within
    0.15 m of the tip, at positions ``xyz``) in the tip chord frame."""
    g = model.geometry
    sel = np.abs(xyz[:, 2] - g.span) < 0.15
    ang = g.twist_rad().scalar(g.span)
    c, s = np.cos(ang), np.sin(ang)
    p = xyz[sel, :2] - xyz[sel, :2].mean(0)
    out = []
    for k, u in enumerate(shapes):
        edge = float(np.mean(c * u[sel, 0] + s * u[sel, 1]))
        flap = float(np.mean(-s * u[sel, 0] + c * u[sel, 1]))
        twist = float(np.sum(p[:, 0] * u[sel, 1] - p[:, 1] * u[sel, 0])
                      / np.sum(p[:, 0] ** 2 + p[:, 1] ** 2)) * g.chord.scalar(g.span) / 2
        kind = max((("flap", abs(flap)), ("edge", abs(edge)), ("torsion", abs(twist))),
                   key=lambda t: t[1])[0]
        out.append({"mode": k + 1, "f": freqs[k], "kind": kind})
    return out
