"""T6: a windIO blade's PCOMP is each element's own layers.

The reference-surface laws are one number per wall kind, so the nodes stay on
the skin mid-surface. They are not the gauges written on the elements: each element
carries the file's layers that cover it (the kernel's layer extents, with an edge that
crosses an element as its covered share), so a leading-edge build-up, a thicker
suction cap and a thicker web do not spread onto the other partitions.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from tidalshell.composite.materials import LayupLibrary
from tidalshell.core.features import FeatureTable
from tidalshell.core.types import FeatureClass
from tidalshell.export.bdf import ExportModel, PropertyCards
from tidalshell.export.fields import format_float
from tidalshell.geometry import KernelShellGeometry, kernel_blade_from_windio
from tidalshell.geometry.production import mesh_from_kernel, properties_from_kernel
from tidalshell.params import StructureParams
from tidalshell.reference.materials import material_from_windio

SKIN, LE, CAP_SU, CAP_PR, WEB_FORE, WEB_AFT = 0.004, 0.008, 0.020, 0.008, 0.015, 0.005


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


def _blade() -> dict[str, object]:
    phi = np.linspace(0.0, 2.0 * np.pi, 81)
    return {
        "name": "stacks",
        "assembly": {},
        "components": {
            "hub": {"diameter": 2.0},
            "blade": {
                "reference_axis": {"x": _curve(0.0), "y": _curve(0.0), "z": _curve(0.0) | {
                    "values": [0.0, 10.0]}},
                "outer_shape": {
                    "chord": _curve(1.5), "twist": _curve(0.0),
                    "section_offset_y": _curve(0.75), "rthick": _curve(0.2),
                    "airfoils": [{"name": "ell", "spanwise_position": 0.0},
                                 {"name": "ell", "spanwise_position": 1.0}]},
                "structure": {
                    "anchors": [],
                    "webs": [
                        {"name": "web_fore", "start_nd_arc": _curve(0.35),
                         "end_nd_arc": _curve(0.65)},
                        {"name": "web_aft", "start_nd_arc": _curve(0.15),
                         "end_nd_arc": _curve(0.85)}],
                    "layers": [
                        _layer("skin", SKIN, 0.0, 1.0),
                        _layer("le_pad", LE, 0.42, 0.58),
                        _layer("cap_suction", CAP_SU, 0.12, 0.28),
                        _layer("cap_pressure", CAP_PR, 0.72, 0.88),
                        _layer("web_fore_skin", WEB_FORE, 0.0, 1.0, "web_fore"),
                        _layer("web_aft_skin", WEB_AFT, 0.0, 1.0, "web_aft")]}}},
        "airfoils": [{
            "name": "ell", "rthick": 0.2,
            "coordinates": {"x": (0.5 + 0.5 * np.cos(phi)).tolist(),
                            "y": (0.1 * np.sin(phi)).tolist()}}],
        "materials": [{"name": "glass", "orth": 0, "E": 20.0e9, "nu": 0.3, "rho": 1900.0}],
    }


@pytest.fixture(scope="module")
def stacked(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    doc = _blade()
    path = tmp_path_factory.mktemp("stack") / "blade.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    from tidalshell.io.windio import read_windio
    w = read_windio(path)
    blade = kernel_blade_from_windio(w, n_airfoil_points=31)
    return w, blade, KernelShellGeometry(blade).shell_mesh(element_size=2.0)


def test_each_element_carries_the_layers_that_cover_it(stacked) -> None:  # type: ignore[no-untyped-def]
    _w, _blade, part = stacked
    total = np.array([sum(t) for t in part.layer_thicknesses])
    on = {name: [i for i, keys in enumerate(part.layers) if name in keys]
          for name in ("skin", "le_pad", "cap_suction", "cap_pressure",
                       "web_fore_skin", "web_aft_skin")}
    loop = [i for i, s in enumerate(part.surface) if s == "skin"]
    assert loop and all("skin" in part.layers[i] for i in loop)
    for name, extra in (("le_pad", LE), ("cap_suction", CAP_SU), ("cap_pressure", CAP_PR)):
        assert on[name]
        # an element the layer covers whole has the skin and the layer; one its edge
        # crosses has the layer's covered share
        assert max(total[i] for i in on[name]) == pytest.approx(SKIN + extra, rel=1e-6)
        assert all(SKIN < total[i] <= SKIN + extra + 1e-12 for i in on[name])
    for name, gauge in (("web_fore_skin", WEB_FORE), ("web_aft_skin", WEB_AFT)):
        assert on[name]
        assert all(part.layers[i] == (name,) for i in on[name])
        assert all(total[i] == pytest.approx(gauge, rel=1e-6) for i in on[name])
    # the stack's outer face stays on the outer mould line: a skin element's nodes are on
    # the whole-loop skin's mid-surface, and anything thicker lies inward
    for i in loop:
        assert part.eccentricity[i] == pytest.approx(0.5 * (total[i] - SKIN), abs=1e-9)


def test_pcomp_writes_the_stack_and_z0(stacked) -> None:  # type: ignore[no-untyped-def]
    w, blade, part = stacked
    assert set(part.surface) <= {"skin", "web", "rib", "tip_closure"}
    table = FeatureTable()
    table.add("skin", FeatureClass.SKIN, "skin")
    table.add("cap_ss", FeatureClass.SPAR_CAP, "cap")
    table.add("cap_ps", FeatureClass.SPAR_CAP, "cap")
    table.add("web_fore", FeatureClass.WEB, "web")
    table.add("web_aft", FeatureClass.WEB, "web")
    library = LayupLibrary({n: material_from_windio(m) for n, m in w.materials.items()}, {})
    mesh, parent = mesh_from_kernel(part, table, StructureParams())
    props = properties_from_kernel(
        part, mesh, parent, library, table, StructureParams(), np.zeros(mesh.n_elements),
        element_plies=blade.blade_layers.element_plies(part, blade))
    by_pid = {p.pid: p for p in props.properties}
    capped = 0
    for e, src in enumerate(parent):
        src = int(src)
        if part.surface[src] == "tip_closure":
            continue
        prop = by_pid[int(props.element_pid[e])]
        stack = sum(part.layer_thicknesses[src])
        assert prop.thickness == pytest.approx(stack, rel=1e-6)
        assert props.element_thickness[e] == pytest.approx(stack, rel=1e-6)
        assert prop.offset * prop.thickness == pytest.approx(part.eccentricity[src], abs=1e-9)
        capped += "cap_suction" in part.layers[src]
    assert capped
    closure = [int(p) for e, p in enumerate(parent) if part.surface[int(p)] == "tip_closure"]
    for src in closure:
        # the tip closure takes the skin that covers the whole loop
        e = int(np.flatnonzero(parent == src)[0])
        assert by_pid[int(props.element_pid[e])].thickness == pytest.approx(SKIN, rel=1e-6)
    cards = "\n".join(PropertyCards().lines(ExportModel(mesh, props)))
    for prop in props.properties:
        if not prop.offset:
            continue
        z0 = -(0.5 + prop.offset) * prop.thickness
        assert z0 < -0.5 * prop.thickness
        assert format_float(z0) in cards
