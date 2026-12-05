"""windIO version 1 files: the mapping onto version 2 and a small v1 blade read end to end.

The blade has elliptical sections (semi-axes a = chord / 2 along the chord, b = 0.2 a) with
the pitch axis at mid-chord, so plane intersections have closed-form arcs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tidalshell.core.errors import ParameterError
from tidalshell.io import windio_v1
from tidalshell.io.windio import load_turbine, read_windio

T = 0.2  # b / a
#: arc fraction: the 400-segment polygon and Ramanujan's perimeter each ~1e-5 relative
PER_TOL = 2e-5


def _t(*v: float) -> dict[str, list[float]]:
    return {"grid": [0.0, 1.0], "values": [float(v[0]), float(v[-1])]}


def _ellipse(n: int = 401) -> dict[str, list[float]]:
    phi = np.linspace(0.0, 2.0 * np.pi, n)  # TE (x = 1) -> suction -> LE (x = 0) -> pressure
    return {"x": (0.5 + 0.5 * np.cos(phi)).tolist(), "y": (0.5 * T * np.sin(phi)).tolist()}


def _v1() -> dict[str, Any]:
    layer = {"material": "glass", "thickness": _t(0.01), "fiber_orientation": _t(0.0)}
    return {
        "name": "v1_test",
        "assembly": {"rated_power": 1.0e6},
        "components": {
            "hub": {"outer_shape_bem": {"diameter": 2.0, "cone_angle": float(np.radians(2.5))}},
            "blade": {
                "outer_shape_bem": {
                    "airfoil_position": {"grid": [0.0, 1.0], "labels": ["ell", "ell"]},
                    "chord": _t(2.0, 1.0), "twist": _t(np.radians(10.0), 0.0),
                    "pitch_axis": _t(0.5),
                    "reference_axis": {"x": _t(0.0), "y": _t(0.0), "z": _t(0.0, 20.0)}},
                "internal_structure_2d_fem": {
                    "reference_axis": {"x": _t(0.0), "y": _t(0.0), "z": _t(0.0, 20.0)},
                    "webs": [{"name": "web", "rotation": {"fixed": "twist"},
                              "offset_y_pa": _t(0.0)}],
                    "layers": [
                        {"name": "skin", **layer, "start_nd_arc": _t(0.0),
                         "end_nd_arc": _t(1.0)},
                        {"name": "cap_ss", **layer, "side": "suction",
                         "rotation": {"fixed": "twist"}, "offset_y_pa": _t(0.0),
                         "width": _t(0.3)},
                        {"name": "te_band", **layer, "midpoint_nd_arc": {"fixed": "TE"},
                         "width": _t(0.2)},
                        {"name": "te_ss", **layer, "start_nd_arc": {"fixed": "TE"},
                         "width": _t(0.2)},
                        {"name": "filler", **layer, "start_nd_arc": {"fixed": "te_ss"},
                         "end_nd_arc": {"fixed": "cap_ss"}},
                        {"name": "web_skin", **layer, "web": "web"}]},
                "elastic_properties_mb": {"six_x_six": {
                    "stiff_matrix": {"grid": [0.0, 1.0],
                                     "values": [list(range(1, 22)), list(range(2, 23))]},
                    "inertia_matrix": {"grid": [0.0, 1.0],
                                       "values": [[3.0] + [0.0] * 20, [4.0] + [0.0] * 20]}}}}},
        "airfoils": [{"name": "ell", "relative_thickness": T, "coordinates": _ellipse(),
                      "polars": [{"configuration": "default", "re": 1.0e6,
                                  "c_l": {"grid": [-np.pi, np.pi], "values": [0.0, 0.0]},
                                  "c_d": {"grid": [-np.pi, np.pi], "values": [0.1, 0.1]},
                                  "c_m": {"grid": [-np.pi, np.pi], "values": [0.0, 0.0]}}]}],
        "materials": [{"name": "glass", "orth": 0, "E": 20e9, "G": 8e9, "nu": 0.3,
                       "rho": 1900.0}],
        "control": {"torque": {"VS_minspd": 1.0, "VS_maxspd": 2.0, "tsr": 8.0},
                    "pitch": {"min_pitch": 0.0}},
    }


def _write(tmp_path: Path, d: dict[str, Any]) -> Path:
    p = tmp_path / "v1.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


def test_mapping_units_and_matrices() -> None:
    d = windio_v1.to_v2(_v1())
    os_ = d["components"]["blade"]["outer_shape"]
    assert os_["twist"]["values"] == pytest.approx([10.0, 0.0])
    assert os_["section_offset_y"]["values"] == pytest.approx([1.0, 0.5])
    assert os_["rthick"]["values"] == pytest.approx([T, T])
    assert d["components"]["hub"]["cone_angle"] == pytest.approx(2.5)
    assert d["control"]["min_rotor_speed"] == pytest.approx(30.0 / np.pi)
    re = d["airfoils"][0]["polars"][0]["re_sets"][0]
    assert re["cl"]["grid"] == pytest.approx([-180.0, 180.0])
    ep = d["components"]["blade"]["structure"]["elastic_properties"]
    k = ep["stiffness_matrix"]
    assert (k["K11"], k["K33"], k["K44"], k["K55"], k["K66"]) == (
        [1.0, 2.0], [12.0, 13.0], [16.0, 17.0], [19.0, 20.0], [21.0, 22.0])
    assert ep["inertia_matrix"]["mass"] == [3.0, 4.0]


def test_fixed_edges_reference_neighbours() -> None:
    st = windio_v1.to_v2(_v1())["components"]["blade"]["structure"]
    filler = next(L for L in st["layers"] if L["name"] == "filler")
    # a start fixed to X is X's end; an end fixed to X is X's start
    assert filler["start_nd_arc"]["anchor"] == {"name": "te_ss", "handle": "end_nd_arc"}
    assert filler["end_nd_arc"]["anchor"] == {"name": "cap_ss", "handle": "start_nd_arc"}
    te_ss = next(a for a in st["anchors"] if a["name"] == "te_ss")
    assert te_ss["start_nd_arc"]["anchor"] == {"name": "TE", "handle": "start_nd_arc"}
    assert te_ss["width"]["defines"] == ["end_nd_arc"]


def test_read_v1_blade(tmp_path: Path) -> None:
    w = read_windio(_write(tmp_path, _v1()))
    assert w.twist_deg(np.array([0.0]))[0] == pytest.approx(10.0)
    s = np.array([0.0, 0.5, 1.0])
    chord = 2.0 - s
    per = np.pi * (3 * (1 + T) - np.sqrt((3 + T) * (1 + 3 * T))) * chord / 2  # Ramanujan
    web = next(x for x in w.webs if x.name == "web")
    # plane through the mid-chord pitch axis: the ellipse's minor axis, arc 1/4 and 3/4
    np.testing.assert_allclose(web.start_arc(s), 0.25, atol=2e-4)
    np.testing.assert_allclose(web.end_arc(s), 0.75, atol=2e-4)
    names = [L.name for L in w.layers]
    assert "te_band" not in names and {"te_band~ps", "te_band~ss"} <= set(names)
    ps = next(L for L in w.layers if L.name == "te_band~ps")
    ss = next(L for L in w.layers if L.name == "te_band~ss")
    np.testing.assert_allclose(ps.start_arc(s), 1.0 - 0.1 / per, atol=PER_TOL)
    np.testing.assert_allclose(ps.end_arc(s), 1.0)
    np.testing.assert_allclose(ss.start_arc(s), 0.0)
    np.testing.assert_allclose(ss.end_arc(s), 0.1 / per, atol=PER_TOL)
    cap = next(L for L in w.layers if L.name == "cap_ss")
    np.testing.assert_allclose(cap.start_arc(s), 0.25 - 0.15 / per, atol=2e-4)
    filler = next(L for L in w.layers if L.name == "filler")
    np.testing.assert_allclose(filler.start_arc(s), 0.2 / per, atol=PER_TOL)
    np.testing.assert_allclose(filler.end_arc(s), cap.start_arc(s))
    k = load_turbine(_write(tmp_path, _v1()))["components"]["blade"]["structure"]
    assert k["elastic_properties"]["stiffness_matrix"]["K33"] == [12.0, 13.0]


def test_refuses_what_it_cannot_map() -> None:
    d = _v1()
    d["components"]["blade"]["internal_structure_2d_fem"]["webs"][0]["rotation"] = _t(0.1)
    with pytest.raises(ParameterError, match="fixed: twist"):
        windio_v1.to_v2(d)
    d = _v1()
    d["components"]["blade"]["internal_structure_2d_fem"]["layers"][0][
        "fiber_orientation"] = _t(45.0)
    with pytest.raises(ParameterError, match="fibre orientation"):
        windio_v1.to_v2(d)
    d = _v1()
    d["components"]["blade"]["internal_structure_2d_fem"]["webs"] = [{"name": "web"}]
    with pytest.raises(ParameterError, match="no position"):
        windio_v1.to_v2(d)
