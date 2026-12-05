"""Azimuth, wave, ply failure and sizing take section forces from the loop's bem case.

Site depth and the missing partial safety factors stay labelled as placeholders.
The internal hydrodynamic pipeline is not asked for those section forces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from bem import AerodynamicLoadCase, Inflow, OperatingPoint, aerodynamic_load_case

from tidalshell.design_loop import CM_PLACEHOLDER, blade_load_case, distributed_forces, outer_shape
from tidalshell.loads.cards import NodalForceLoad, PressureLoad
from tidalshell.loads.tidal import (
    PLACEHOLDER,
    SECTION_FORCES,
    DesignLoadBuilder,
    Site,
    placeholder_cases,
)
from tidalshell.mesh.shell import ShellMesh

ROOT = Path(__file__).resolve().parents[1]


class _Blade:
    hub_radius = 1.0
    span = 2.0


class _Aero:
    pitch_deg = 0.0


class _Params:
    aero = _Aero()


class _Geometry:
    hub_radius = 1.0


class _Foil:
    def __init__(self, name: str) -> None:
        self.name = name


class _Station:
    def __init__(self, z: float, chord: float, twist: float, name: str) -> None:
        self.z = z
        self.chord = chord
        self.twist = twist
        self.airfoil = _Foil(name)


class _KernelBlade:
    def __init__(self) -> None:
        self.stations = (_Station(0.0, 1.4, 6.0, "root"), _Station(2.0, 0.8, 1.0, "tip"))


class _Shell:
    def __init__(self, xyz: np.ndarray) -> None:
        self.nodes = xyz


class _Pipeline:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, *_args: object, **_kwargs: object) -> None:
        self.calls += 1
        raise AssertionError("the internal BEM supplied section forces")


def _mesh() -> tuple[ShellMesh, np.ndarray]:
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 0.2, 0.0],
        [0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [1.0, 0.2, 2.0], [0.0, 0.2, 2.0],
    ])
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    zeros = np.zeros(2, dtype=np.int32)
    mesh = ShellMesh(
        xyz, quads, zeros, zeros, zeros, np.ones(2, dtype=np.int8),
        np.array([0.0, 2.0]), np.array([0, 1, 2, 3], dtype=np.int32))
    return mesh, xyz


class _Model:
    def __init__(self) -> None:
        mesh, xyz = _mesh()
        self.mesh = mesh
        self.kernel_shell = _Shell(xyz)
        self.kernel_blade = _KernelBlade()
        self.geometry = _Geometry()
        self.blade = _Blade()
        self.params = _Params()


def _polar(name: str, alpha: float) -> tuple[float, float, float]:
    assert name in {"root", "tip"}
    assert np.isfinite(alpha)
    return 0.2, 0.05, 0.0


def _point() -> OperatingPoint:
    return OperatingPoint(
        inflow=Inflow(speed_m_s=2.5, density_kg_m3=1025.0),
        rotor_speed_rad_s=1.0, pitch_deg=0.0, n_blades=3)


def _traction(loads: tuple[object, ...]) -> NodalForceLoad:
    return next(x for x in loads if isinstance(x, NodalForceLoad))


def _pressure(loads: tuple[object, ...]) -> PressureLoad:
    return next(x for x in loads if isinstance(x, PressureLoad))


def test_section_forces_are_the_loop_load_case_and_the_site_stays_a_placeholder() -> None:
    model = _Model()
    pipeline = _Pipeline()
    load = blade_load_case(model, _point(), _polar)
    direct = aerodynamic_load_case(outer_shape(model), _point(), _polar)
    assert isinstance(load, AerodynamicLoadCase)
    assert load.force_y_n_per_m == pytest.approx(direct.force_y_n_per_m)
    assert load.force_x_n_per_m == pytest.approx(direct.force_x_n_per_m)
    builder = DesignLoadBuilder(pipeline, Site())
    rated = next(c for c in placeholder_cases() if c.name == "rated")
    top = builder.build(model, rated, section_load=load)  # type: ignore[arg-type]
    bottom = builder.build(model, rated.at(180.0), section_load=load)  # type: ignore[arg-type]
    assert pipeline.calls == 0
    nodes = model.kernel_shell.nodes
    expected = distributed_forces(nodes, load, model.blade.hub_radius)
    assert _traction(top.loads).forces == pytest.approx(expected)
    assert _traction(bottom.loads).forces == pytest.approx(expected)
    site = Site()
    depth = rated.depth_of(model.mesh.centroids(), model.blade.hub_radius, site)
    assert _pressure(top.loads).gauge_pressure == pytest.approx(site.rho * site.gravity * depth)
    other = rated.at(180.0).depth_of(model.mesh.centroids(), model.blade.hub_radius, site)
    assert not np.allclose(depth, other)
    assert _pressure(bottom.loads).gauge_pressure == pytest.approx(site.rho * site.gravity * other)
    for book in (top.summary, bottom.summary):
        assert book["placeholder"] == f"{PLACEHOLDER}; no partial safety factors"
        assert book["section_forces"] == SECTION_FORCES
        assert book["site_depth_m"] == 30.0
        assert "no partial safety factors" in book["placeholder"]
    assert site.depth == 30.0
    assert CM_PLACEHOLDER.startswith("pitch-moment coefficient is a placeholder")


def test_envelope_ply_failure_and_sizing_call_the_loop_load_case() -> None:
    envelope = (ROOT / "scripts" / "load_envelope.py").read_text(encoding="utf-8")
    cases = (ROOT / "scripts" / "design_cases.py").read_text(encoding="utf-8")
    ply = (ROOT / "scripts" / "ply_failure.py").read_text(encoding="utf-8")
    sizing = (ROOT / "scripts" / "size_laminate.py").read_text(encoding="utf-8")
    assert "loop_section_load" in envelope
    assert "section_load=section" in envelope
    assert "HydroLoadPipeline" not in envelope
    assert "def loop_section_load" in cases
    assert "section_load=section" in cases
    assert "HydroLoadPipeline" not in cases
    assert "loop_section_load" in ply
    assert "aerodynamic_load" in ply
    assert "_hydro" not in ply
    assert "run_matrix" in sizing
    assert "bem load case" in sizing
