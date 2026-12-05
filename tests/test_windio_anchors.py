"""windIO v2 parametric anchors on a circular section with closed-form arcs.

The section is a circle of radius R about the reference axis, ordered TE (+x) -> suction
(+y) -> LE (-x) -> pressure -> TE, so the point on the suction side at x' = o in the frame
rotated by theta lies at polar angle acos(o / R) - theta and arc fraction (that angle) / 2 pi.
"""

from __future__ import annotations

import numpy as np
import pytest

from tidalshell.core.errors import ParameterError
from tidalshell.io.windio_anchors import resolve, surface_arc

R = 2.0
PHI = np.linspace(0.0, 2.0 * np.pi, 2001)
CIRCLE = np.column_stack([R * np.cos(PHI), R * np.sin(PHI)])
L = 2.0 * np.pi * R
GRID = np.array([0.0, 0.5, 1.0])
TOL = 2e-5  # arc fraction: the polygon's chord error at 2000 segments


def _const(v: float) -> dict[str, list[float]]:
    return {"grid": [0.0, 1.0], "values": [v, v]}


@pytest.mark.parametrize("rot", [0.0, 10.0, -20.0])
@pytest.mark.parametrize("o", [-0.5, 0.0, 0.8])
def test_surface_arc_circle(o: float, rot: float) -> None:
    th = np.radians(rot)
    suction = (np.arccos(o / R) - th) / (2 * np.pi)
    pressure = (2 * np.pi - np.arccos(o / R) - th) / (2 * np.pi)
    assert surface_arc(CIRCLE, "suction", o, rot) == pytest.approx(suction, abs=TOL)
    assert surface_arc(CIRCLE, "pressure", o, rot) == pytest.approx(pressure, abs=TOL)


def test_surface_arc_rejects_unknown_side() -> None:
    with pytest.raises(ParameterError, match="side"):
        surface_arc(CIRCLE, "both", 0.0)


def test_resolve_web_cap_and_offsets() -> None:
    defs = {
        "web": {"plane_intersection": {"side": "both", "defines": ["start_nd_arc", "end_nd_arc"],
                                       "plane_type1": {"rotation": 0.0},
                                       "offset": _const(0.4)}},
        "cap": {"plane_intersection": {"side": "suction", "defines": ["midpoint_nd_arc"],
                                       "plane_type1": {"rotation": 0.0},
                                       "offset": _const(0.0)},
                "width": {"defines": ["start_nd_arc", "end_nd_arc"], "values": [1.0, 1.0],
                          "grid": [0.0, 1.0]}},
        "le_band": {"midpoint_nd_arc": {"anchor": {"name": "LE", "handle": "start_nd_arc"}},
                    "width": {"defines": ["start_nd_arc", "end_nd_arc"], **_const(0.6)}},
        "aft": {"offset_arc": {"anchor": {"name": "cap", "handle": "end_nd_arc"},
                               "defines": "start_nd_arc", **_const(0.3)},
                "width": {"defines": ["end_nd_arc"], **_const(0.2)}},
        "te": {"width": {"defines": ["end_nd_arc"], **_const(0.5)}},
    }
    known = {"LE": {"start_nd_arc": np.full(3, 0.5)}}
    out = resolve(defs, known, GRID, lambda s: CIRCLE)
    a = np.arccos(0.4 / R) / (2 * np.pi)
    np.testing.assert_allclose(out["web"]["start_nd_arc"], a, atol=TOL)
    np.testing.assert_allclose(out["web"]["end_nd_arc"], 1 - a, atol=TOL)
    np.testing.assert_allclose(out["cap"]["start_nd_arc"], 0.25 - 0.5 / L, atol=TOL)
    np.testing.assert_allclose(out["cap"]["end_nd_arc"], 0.25 + 0.5 / L, atol=TOL)
    np.testing.assert_allclose(out["le_band"]["start_nd_arc"], 0.5 - 0.3 / L, atol=TOL)
    np.testing.assert_allclose(out["le_band"]["end_nd_arc"], 0.5 + 0.3 / L, atol=TOL)
    # resolved after "cap" whatever the order: end = start + width
    np.testing.assert_allclose(out["aft"]["start_nd_arc"], 0.25 + 0.8 / L, atol=TOL)
    np.testing.assert_allclose(out["aft"]["end_nd_arc"], 0.25 + 1.0 / L, atol=TOL)
    np.testing.assert_allclose(out["te"]["end_nd_arc"], 0.5 / L, atol=TOL)


def test_resolve_reports_unresolved_references() -> None:
    defs = {"x": {"midpoint_nd_arc": {"anchor": {"name": "missing", "handle": "start_nd_arc"}},
                  "width": {"defines": ["start_nd_arc", "end_nd_arc"], **_const(0.1)}}}
    with pytest.raises(ParameterError, match="unresolved"):
        resolve(defs, {}, GRID, lambda s: CIRCLE)
