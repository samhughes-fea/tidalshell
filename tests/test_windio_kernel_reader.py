"""A windIO file's blade is built by the kernel's own reader (``blade_from_windio``).

In a file that names no caps they are the one-sided unidirectional layers of the web box, and
the skin gauge is every layer that covers the whole loop. tidalshell's own reader takes
the materials, polars and layer names, and leaves the geometry to the kernel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from tidalshell.core.errors import ParameterError
from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.io.windio import read_windio

GELCOAT, SKIN, LINING, CAP = 0.0005, 0.0015, 0.0008, 0.012


def _curve(value: float) -> dict[str, list[float]]:
    return {"grid": [0.0, 1.0], "values": [value, value]}


def _layer(name: str, thickness: float, start: float, end: float,
           web: str | None = None, material: str = "glass") -> dict[str, object]:
    layer: dict[str, object] = {
        "name": name, "material": material, "thickness": _curve(thickness),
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
                        _layer("box_ud_suction", CAP, 0.17, 0.33, material="ud"),
                        _layer("box_ud_pressure", CAP, 0.67, 0.83, material="ud"),
                        _layer("lining", LINING, 0.0, 1.0),
                        _layer("fore_skin", 0.004, 0.0, 1.0, "fore"),
                        _layer("aft_skin", 0.004, 0.0, 1.0, "aft")]}}},
        "airfoils": [{
            "name": "ell", "rthick": 0.2,
            "coordinates": {"x": (0.5 + 0.5 * np.cos(phi)).tolist(),
                            "y": (0.1 * np.sin(phi)).tolist()}}],
        "materials": [{"name": "glass", "orth": 0, "E": 20.0e9, "nu": 0.3, "rho": 1900.0},
                      {"name": "ud", "orth": 1, "E": [40.0e9, 10.0e9, 10.0e9],
                       "G": [4.0e9, 4.0e9, 4.0e9], "nu": [0.3, 0.3, 0.3], "rho": 1900.0}],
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
    assert blade._inputs["spar_cap_thickness"](5.0) == pytest.approx((CAP, CAP))
    # every whole-loop layer places the skin's mid-surface, not only the one named "skin"
    assert blade._inputs["skin_thickness"](5.0) == pytest.approx(GELCOAT + SKIN + LINING)
    assert {e.layer for e in blade.blade_layers.extents}


def test_a_path_reads_the_same_blade(blade_file) -> None:  # type: ignore[no-untyped-def]
    by_path = kernel_blade_from_windio(blade_file)
    by_blade = kernel_blade_from_windio(read_windio(blade_file))
    a, b = by_path._cap_windows_fn(5.0), by_blade._cap_windows_fn(5.0)
    for side in ("suction", "pressure"):
        assert a[side] == pytest.approx(b[side])


def test_materials_layers_and_polars_come_as_the_file_gives_them(tmp_path) -> None:  # type: ignore[no-untyped-def]
    doc = _doc()
    doc["materials"].append({"name": "gelcoat", "rho": 1200.0})  # type: ignore[attr-defined]
    table = {"grid": [-10.0, 0.0, 10.0], "values": [-1.0, 0.0, 1.0]}
    drag = {"grid": [-10.0, 10.0], "values": [0.03, 0.01]}
    doc["airfoils"][0]["polars"] = [  # type: ignore[index]
        {"re_sets": [{"re": 1.0e6, "cl": table, "cd": drag, "cm": drag}]}]
    path = tmp_path / "blade.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    w = read_windio(path)
    assert w.hub_radius == 1.0 and w.s(5.0) == pytest.approx(0.5)
    assert [(L.name, L.web) for L in w.layers][-2:] == [("fore_skin", "fore"), ("aft_skin", "aft")]
    assert w.layers[1].thickness(0.5) == pytest.approx(SKIN)
    assert w.materials["gelcoat"].non_structural and not w.materials["glass"].non_structural
    assert w.airfoils[0].polars[0].cd.tolist() == pytest.approx([0.03, 0.02, 0.01])


def test_a_version_1_file_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    doc = _doc()
    blade = doc["components"]["blade"]  # type: ignore[index]
    blade["outer_shape_bem"] = blade.pop("outer_shape")
    path = tmp_path / "v1.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ParameterError, match="windIO 2"):
        read_windio(path)


def test_a_layer_with_a_ply_thickness_is_in_whole_plies_on_mesh_and_walls(tmp_path: Path) -> None:
    """The ply book sets the thickness (plybook decision 0005): a cap that tapers from 20 to 10 mm
    in plies of 4 mm has 5, 4 and then 3. An element the cap covers in part carries that share of
    the plies, so each bay holds the cap's own width of them."""
    from tidalshell.geometry.layers import element_centroids

    ply = 0.004
    doc = _doc()
    doc["materials"][1]["ply_t"] = ply  # type: ignore[index]
    for layer in doc["components"]["blade"]["structure"]["layers"]:  # type: ignore[index]
        if layer["name"].startswith("box_ud"):
            layer["thickness"] = {"grid": [0.0, 1.0], "values": [0.020, 0.010]}
    path = tmp_path / "plies.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    blade = kernel_blade_from_windio(path)
    layers = blade.blade_layers

    cap = layers.whole_plies.row("box_ud_suction")
    assert (cap.ply_thickness, cap.max_plies) == (ply, 5)
    assert cap.max_difference <= ply / 2 + 1e-12
    assert layers.whole_plies.row("gelcoat").continuous
    # one extent per layer: the steps add no mesh station
    assert layers.drop_stations(0.0, 10.0) == ()

    mesh = layers.shell_mesh(blade, 1.0, edges="lines")
    z = element_centroids(mesh)[:, 2]
    nodes = np.asarray(mesh.nodes)
    counts = set()
    widths: dict[float, float] = {}
    for conn, keys, thicknesses, at in zip(mesh.elements, mesh.layers, mesh.layer_thicknesses, z,
                                          strict=True):
        for key, t in zip(keys, thicknesses, strict=True):
            if key == "box_ud_suction":
                plies = np.floor((0.020 - 0.001 * at) / ply + 0.5)
                share = t / (plies * ply)
                assert 0.0 < share <= 1.0 + 1e-9
                if share > 1.0 - 1e-9:
                    counts.add(round(t / ply, 9))
                corners = nodes[list(conn)]
                area = 0.5 * np.linalg.norm(np.cross(corners[2] - corners[0],
                                                     corners[3] - corners[1]))
                bay = round(float(at), 6)
                widths[bay] = widths.get(bay, 0.0) + share * area / np.ptp(corners[:, 2])
            elif key == "gelcoat":
                assert t == pytest.approx(GELCOAT)
    assert counts == {5.0, 4.0, 3.0}
    lo, hi = blade._cap_windows_fn(5.0)["suction"]
    assert list(widths.values()) == pytest.approx([1.5 * (hi - lo)] * len(widths), rel=0.01)

    wall = layers.segment_layers(blade)(blade.section_at(4.0))
    caps = [t for keys, ts in zip(wall.layers, wall.layer_thicknesses, strict=True)
            for k, t in zip(keys, ts, strict=True) if k == "box_ud_suction"]
    assert max(caps) == pytest.approx(4 * ply)
