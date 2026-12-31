"""T1: the implicit-geometry-kernel is wired in behind one adapter package."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest

from tidalshell.app import create_kernel_geometry
from tidalshell.core.interfaces import PartitionedShellMesh, ShellGeometry
from tidalshell.geometry import KERNEL_SERIES, KernelShellGeometry, geos_ready, kernel_version

SRC = Path(__file__).resolve().parents[1] / "src"


def test_only_the_adapter_imports_the_kernel() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level
                     else [])
            if any(n.split(".")[0] == "implicit_geometry_kernel" for n in names):
                found.append(path.relative_to(SRC).parts[0])
    assert found and set(found) == {"geometry"}


def test_kernel_version_is_in_the_supported_series() -> None:
    major, minor, patch = (int(x) for x in kernel_version().split("+")[0].split("."))
    assert (0, 9, 2) <= (major, minor, patch) < (0, 10, 0)
    assert geos_ready()


def _series_version(end: int, step: int = 0) -> str:
    major, minor, patch = KERNEL_SERIES[end]
    return f"{major}.{minor}.{patch + step}"


@pytest.mark.parametrize("label", ["", ".post1", "+fixes.1", "+g1a2b3c4", "+2"])
def test_a_patched_build_of_a_supported_kernel_is_accepted(
        monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    version = _series_version(0) + label
    monkeypatch.setattr("implicit_geometry_kernel.__version__", version)
    assert kernel_version() == version  # the label stays in what is reported


@pytest.mark.parametrize("version", [
    _series_version(0, -1) + "+fixes.1", _series_version(1), _series_version(1) + "+fixes.1",
    _series_version(1) + "rc1", _series_version(0) + ".dev1", _series_version(0) + "+", "unknown"])
def test_any_other_kernel_is_refused_by_name(
        monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.setattr("implicit_geometry_kernel.__version__", version)
    with pytest.raises(ImportError, match=re.escape(f"implicit-geometry-kernel {version} is")):
        kernel_version()


def _blade() -> object:
    from implicit_geometry_kernel import Airfoil, BladeGeometry, Station

    stations = [Station(0.0, 1.0, Airfoil.naca4("0024"), pitch_axis=0.3),
                Station(3.0, 0.6, Airfoil.naca4("0018"), pitch_axis=0.3)]
    return BladeGeometry(stations, "2D-F-LC-1R", 0.003, pitch_axis=0.3,
                         spar_cap_thickness=0.008, shear_web_thickness=0.002,
                         trailing_edge="pinch")


def test_kernel_shell_mesh_through_the_composition_root() -> None:
    geometry = create_kernel_geometry(_blade())
    assert isinstance(geometry, ShellGeometry) and isinstance(geometry, KernelShellGeometry)
    assert geometry.span == (0.0, 3.0)
    mesh = geometry.shell_mesh(element_size=0.1)
    assert isinstance(mesh, PartitionedShellMesh)
    n = len(mesh.elements)
    for field in (mesh.region, mesh.surface, mesh.partition, mesh.layers, mesh.layer_thicknesses):
        assert len(field) == n
    assert mesh.thickness.shape == mesh.eccentricity.shape == (n,)
    assert {"skin", "web", "rib", "tip_closure"} == set(mesh.surface)
    for e, s in zip(mesh.elements, mesh.surface, strict=True):
        # kernel 0.9.3 on: rib and tip-closure cells come as triangles
        assert len(e) == (4 if s in ("skin", "web") else 3)
    # one conforming sheet: open edges only on the root
    use: dict[tuple[int, int], int] = {}
    for e in mesh.elements:
        for a, b in zip(e, (*e[1:], e[0]), strict=True):
            key = (min(a, b), max(a, b))
            use[key] = use.get(key, 0) + 1
    open_edges = [k for k, v in use.items() if v == 1]
    assert open_edges and np.allclose(mesh.nodes[np.ravel(open_edges), 2], 0.0)
    # capped skin: cap then skin, eccentric by half the cap
    capped = [i for i, ls in enumerate(mesh.layers) if len(ls) == 2]
    assert capped and np.allclose(mesh.eccentricity[capped], 0.004)
    assert mesh.stations[0] == 0.0 and mesh.stations[-1] == pytest.approx(3.0)


def test_shell_mesh_needs_a_size() -> None:
    with pytest.raises(TypeError):
        create_kernel_geometry(_blade()).shell_mesh()  # type: ignore[call-arg]


def test_mid_span_laminate_station_samples_each_bay_at_its_middle() -> None:
    with pytest.raises(ValueError):
        KernelShellGeometry(_blade(), laminate_station="tip")
    root = KernelShellGeometry(_blade()).shell_mesh(element_size=0.1)
    mid = KernelShellGeometry(_blade(), laminate_station="mid").shell_mesh(element_size=0.1)
    assert len(root.elements) == len(mid.elements)
    stations = set(root.stations)
    walls = [i for i, s in enumerate(root.surface) if s in ("skin", "web")]
    assert all(root.owner[i] in stations for i in walls)
    # every wall element of the mid mesh is owned half-way between two stations
    assert all(mid.owner[i] not in stations for i in walls)
