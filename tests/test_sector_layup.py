"""Sector-layup blade files (chordwise sectors -> windIO arc anchors) and non-structural
layers (mass without stiffness)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from tidalshell.composite.materials import (
    CLT,
    LayupLibrary,
    NonStructuralMaterial,
    OrthotropicMaterial,
    Ply,
)
from tidalshell.composite.properties import PropertyAssigner
from tidalshell.core.errors import ParameterError
from tidalshell.io.sector_layup import arc_of, read_sector_layup
from tidalshell.reference.arc import Loop
from tidalshell.structure import FeatureTable


def _naca00(t: float, n: int = 81) -> tuple[list[float], list[float]]:
    """Symmetric NACA 4-digit loop (blunt trailing edge, so its two corners are distinct
    points, as in the meshed sections), trailing edge -> upper -> leading edge -> lower."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3
                  - 0.1015 * x**4)  # blunt trailing edge
    xs = np.concatenate([x[::-1], x[1:]])
    ys = np.concatenate([yt[::-1], -yt[1:]])
    return xs.tolist(), ys.tolist()


def test_arc_of_symmetric_section() -> None:
    x, y = _naca00(0.12)
    lp = Loop.of(np.column_stack([x, y]))
    assert arc_of(lp, "suction", 1.0) == pytest.approx(0.0, abs=1e-9)
    assert arc_of(lp, "pressure", 1.0) == pytest.approx(1.0, abs=1e-9)
    assert arc_of(lp, "suction", 0.0) == pytest.approx(0.5, abs=1e-9)
    for xc in (0.1, 0.3, 0.56, 0.9):
        s, p = arc_of(lp, "suction", xc), arc_of(lp, "pressure", xc)
        assert s + p == pytest.approx(1.0, abs=1e-9)  # mirror images
        assert s < 0.5 < p
    assert arc_of(lp, "suction", 0.3) > arc_of(lp, "suction", 0.6)  # TE -> LE on suction
    with pytest.raises(ParameterError):
        arc_of(lp, "upper", 0.3)


def _file(tmp_path: Path, missing: bool = False) -> Path:
    x12, y12 = _naca00(0.12)
    x30, y30 = _naca00(0.30)
    law = {"z": [0.0, 4.0], "values": [0.002, 0.001]}
    doc = {
        "format": "sector_layup/1", "name": "test", "hub_radius": 0.5,
        "planform": {"z": [0.0, 4.0], "chord": [1.0, 0.5], "twist_deg": [5.0, 0.0],
                     "pitch_axis": {"z": [0.0, 4.0], "values": [0.3, 0.3]},
                     "rthick": {"z": [0.0, 4.0], "values": [0.30, 0.12]}},
        "airfoils": [{"name": "a12", "rthick": 0.12, "x": x12, "y": y12},
                     {"name": "a30", "rthick": 0.30, "x": x30, "y": y30}],
        "materials": [
            {"name": "gel", "non_structural": True, "rho": 1600.0},
            {"name": "db", "orth": 1, "E": [10e9, 10e9, 10e9], "G": [8e9, 0, 0],
             "nu": [0.3, 0.3, 0.3], "rho": 1800.0,
             **({"missing": ["G13"]} if missing else {})}],
        "layers": [
            {"name": "gel", "material": "gel",
             "region": {"from": ["suction", 1.0], "to": ["pressure", 1.0]},
             "thickness": {"z": [0.0, 4.0], "values": [4e-4, 4e-4]}},
            {"name": "cap", "material": "db",
             "region": {"from": ["suction", 0.5], "to": ["suction", 0.2]}, "thickness": law}],
        "webs": [{"name": "w", "x_c": 0.25, "span": [0.0, 4.0],
                  "layers": [{"name": "db", "material": "db", "thickness": law}]}],
    }
    p = tmp_path / "blade.yaml"
    p.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return p


def test_read_sector_layup_maps_sectors_to_anchors(tmp_path: Path) -> None:
    w = read_sector_layup(_file(tmp_path), n_z=11)
    assert w.length == pytest.approx(4.0) and w.hub_radius == pytest.approx(0.5)
    assert w.materials["gel"].non_structural and not w.materials["db"].non_structural
    gel, cap, web = w.layers
    assert gel.start_anchor.startswith("TE.suction") and gel.end_anchor.startswith("TE.pressure")
    s0, s1 = cap.start_arc(np.linspace(0, 1, 5)), cap.end_arc(np.linspace(0, 1, 5))
    assert np.all((s0 > 0.0) & (s0 < s1) & (s1 < 0.5))  # suction side, aft edge first
    assert web.web == "w" and w.webs[0].name == "w"
    # the web attaches at the same x/c on both surfaces: suction arc < LE < pressure arc
    le = w.anchors["LE"]["start_nd_arc"](0.5)
    assert w.webs[0].start_arc(0.5) < le < w.webs[0].end_arc(0.5)
    assert w.pitch_offset(0.0) == pytest.approx(0.3 * 1.0)  # chord fraction x chord


def test_missing_properties_are_refused(tmp_path: Path) -> None:
    p = _file(tmp_path, missing=True)
    with pytest.raises(ParameterError, match="not given by the source"):
        read_sector_layup(p, n_z=11)
    assert read_sector_layup(p, n_z=11, allow_missing=True).length == pytest.approx(4.0)


def test_non_structural_ply_adds_mass_not_stiffness() -> None:
    db = OrthotropicMaterial("db", 10e9, 10e9, 0.3, 8e9, 1800.0)
    lib = LayupLibrary({"db": db, "gel": NonStructuralMaterial("gel", 1600.0)}, {})
    clt = CLT(lib)
    bare = clt.laminate([Ply("db", 2e-3)])
    coated = clt.laminate([Ply("gel", 1e-3), Ply("db", 2e-3)])
    assert coated.a == pytest.approx(bare.a)  # membrane stiffness unchanged
    assert coated.areal_mass == pytest.approx(bare.areal_mass + 1.6)
    assert coated.thickness == pytest.approx(3e-3)
    assert np.abs(coated.b).max() > 0.0  # the structural ply is now off the mid-plane
    plies, nsm = PropertyAssigner(lib, FeatureTable())._structural(
        (Ply("db", 2e-3), Ply("gel", 1e-3)))
    assert plies == (Ply("db", 2e-3),) and nsm == pytest.approx(1.6)


def test_station_shapes_interpolate_linearly_in_z() -> None:
    from tidalshell.blade.airfoil import StationShapes

    a = ((1.0, 0.0), (0.0, 0.1), (1.0, -0.1))
    b = ((1.0, 0.0), (0.0, 0.3), (1.0, -0.3))
    sh = StationShapes((0.0, 2.0), (a, b))
    assert sh.at(1.0) == pytest.approx(np.array([[1.0, 0.0], [0.0, 0.2], [1.0, -0.2]]))
    assert sh.at(-1.0) == pytest.approx(np.asarray(a))  # held beyond the end stations
    assert sh.at(5.0) == pytest.approx(np.asarray(b))
    with pytest.raises(ValueError):
        StationShapes((1.0, 0.0), (a, b))
