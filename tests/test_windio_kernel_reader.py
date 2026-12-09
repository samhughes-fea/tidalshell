"""A windIO file's blade is built by the kernel's own reader (``blade_from_windio``).

Caps are the one-sided bands between the outer web feet, whatever their names, and
the skin gauge is every layer that covers the whole loop. A blade another format's
adapter built has no file and keeps tidalshell's own loft, with a deprecation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.io.windio import read_windio

GELCOAT, SKIN, LINING, CAP = 0.0005, 0.0015, 0.0008, 0.012


def _curve(value: float) -> dict[str, list[float]]:
    return {"grid": [0.0, 1.0], "values": [value, value]}


def _layer(name: str, thickness: float, start: float, end: float,
           web: str | None = None) -> dict[str, object]:
    layer: dict[str, object] = {
        "name": name, "material": "glass", "thickness": _curve(thickness),
        "fiber_orientation": _curve(0.0),
        "start_nd_arc": _curve(start), "end_nd_arc": _curve(end),
    }
    if web is not None:
        layer["web"] = web
    return layer


def _doc() -> dict[str, object]:
    phi = np.linspace(0.0, 2.0 * np.pi, 81)
    return {
        "name": "box",
        "assembly": {},
        "components": {
            "hub": {"diameter": 2.0},
            "blade": {
                "reference_axis": {"x": _curve(0.0), "y": _curve(0.0),
                                   "z": {"grid": [0.0, 1.0], "values": [0.0, 10.0]}},
                "outer_shape": {
                    "chord": _curve(1.5), "twist": _curve(0.0),
                    "section_offset_y": _curve(0.75), "rthick": _curve(0.2),
                    "airfoils": [{"name": "ell", "spanwise_position": 0.0},
                                 {"name": "ell", "spanwise_position": 1.0}]},
                "structure": {
                    "anchors": [],
                    "webs": [
                        {"name": "fore", "start_nd_arc": _curve(0.35), "end_nd_arc": _curve(0.65)},
                        {"name": "aft", "start_nd_arc": _curve(0.15), "end_nd_arc": _curve(0.85)}],
                    "layers": [
                        _layer("gelcoat", GELCOAT, 0.0, 1.0),
                        _layer("skin", SKIN, 0.0, 1.0),
                        _layer("box_ud_suction", CAP, 0.17, 0.33),
                        _layer("box_ud_pressure", CAP, 0.67, 0.83),
                        _layer("lining", LINING, 0.0, 1.0),
                        _layer("fore_skin", 0.004, 0.0, 1.0, "fore"),
                        _layer("aft_skin", 0.004, 0.0, 1.0, "aft")]}}},
        "airfoils": [{
            "name": "ell", "rthick": 0.2,
            "coordinates": {"x": (0.5 + 0.5 * np.cos(phi)).tolist(),
                            "y": (0.1 * np.sin(phi)).tolist()}}],
        "materials": [{"name": "glass", "orth": 0, "E": 20.0e9, "nu": 0.3, "rho": 1900.0}],
    }


@pytest.fixture(scope="module")
def blade_file(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    path = tmp_path_factory.mktemp("reader") / "blade.yaml"
    path.write_text(yaml.safe_dump(_doc()), encoding="utf-8")
    return path


def test_the_file_is_read_by_the_kernel_with_place_named_caps(blade_file) -> None:  # type: ignore[no-untyped-def]
    w = read_windio(blade_file)
    assert w.source == str(blade_file.resolve())
    blade = kernel_blade_from_windio(w)
    windows = blade._cap_windows_fn(5.0)
    assert set(windows) == {"suction", "pressure"}
    assert blade._inputs["spar_cap_thickness"](5.0) == pytest.approx(CAP)
    # every whole-loop layer places the skin's mid-surface, not only the one named "skin"
    assert blade._inputs["skin_thickness"](5.0) == pytest.approx(GELCOAT + SKIN + LINING)
    assert blade.partition_stacks is not None


def test_a_path_reads_the_same_blade(blade_file) -> None:  # type: ignore[no-untyped-def]
    by_path = kernel_blade_from_windio(blade_file)
    by_blade = kernel_blade_from_windio(read_windio(blade_file))
    a, b = by_path._cap_windows_fn(5.0), by_blade._cap_windows_fn(5.0)
    for side in ("suction", "pressure"):
        assert a[side] == pytest.approx(b[side])


def test_a_blade_with_no_file_keeps_the_old_loft_and_says_so(blade_file) -> None:  # type: ignore[no-untyped-def]
    w = replace(read_windio(blade_file), source=None)
    with pytest.warns(DeprecationWarning, match="no windIO file"):
        blade = kernel_blade_from_windio(w, n_stations=5, n_airfoil_points=31,
                                         oml_tolerance=2e-2)
    assert blade.partition_stacks is not None
