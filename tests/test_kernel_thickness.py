"""T6: a partition's PCOMP thickness is its own laminate stack.

The reference-surface laws are one number per wall kind, so the nodes stay on
the skin mid-surface. They are not the gauges written on the elements: a
leading-edge build-up, a thicker suction cap and a thicker web do not spread
onto the other partitions.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from tidalshell.composite.materials import LayupLibrary
from tidalshell.core.types import FeatureClass
from tidalshell.export.bdf import ExportModel, PropertyCards
from tidalshell.export.fields import format_float
from tidalshell.geometry import KernelShellGeometry, kernel_blade_from_windio
from tidalshell.geometry.production import mesh_from_kernel, properties_from_kernel
from tidalshell.params import StructureParams
from tidalshell.reference.domain import material_from_windio
from tidalshell.structure.model import FeatureTable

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
    blade = kernel_blade_from_windio(w, n_stations=5, n_airfoil_points=31, oml_tolerance=2e-2)
    return w, blade


def _distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    best = np.full(len(points), np.inf)
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i + 1]
        ab = b - a
        length = float(ab @ ab)
        if length < 1e-30:
            d = np.linalg.norm(points - a, axis=1)
        else:
            t = np.clip(((points - a) @ ab) / length, 0.0, 1.0)
            d = np.linalg.norm(points - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


def test_each_partition_keeps_its_own_stack(stacked) -> None:  # type: ignore[no-untyped-def]
    _w, blade = stacked
    graph = blade.section_at(5.0).shell_graph()
    oml = np.asarray(blade.oml_polyline(5.0))[:, :2]
    skin = [run for run in graph.loop if "spar_cap" not in run.name]
    assert skin

    def station(run: object) -> float:
        pts = np.asarray(run.points)[:, :2]  # type: ignore[attr-defined]
        return float(np.linalg.norm(pts.mean(axis=0) - oml[int(np.argmin(oml[:, 0]))]))

    le_run = min(skin, key=station)
    panel = max(skin, key=lambda run: float(run.thickness))
    thin = min(skin, key=lambda run: float(run.thickness))
    assert float(le_run.thickness) == pytest.approx(SKIN + LE, rel=1e-6)
    assert float(thin.thickness) == pytest.approx(SKIN, rel=1e-6)
    assert float(panel.thickness) == pytest.approx(SKIN + LE, rel=1e-6)
    caps = {run.name: run for run in graph.loop if "spar_cap" in run.name}
    assert set(caps) >= {"spar_cap_suction_surface", "spar_cap_pressure_surface"}
    su, pr = caps["spar_cap_suction_surface"], caps["spar_cap_pressure_surface"]
    assert sum(su.layer_thicknesses_m) == pytest.approx(SKIN + CAP_SU, rel=1e-6)
    assert sum(pr.layer_thicknesses_m) == pytest.approx(SKIN + CAP_PR, rel=1e-6)
    assert su.eccentricity_m == pytest.approx(0.5 * CAP_SU, rel=1e-6)
    assert pr.eccentricity_m == pytest.approx(0.5 * CAP_PR, rel=1e-6)
    for run in (su, pr):
        gap = _distance(np.asarray(run.points)[:, :2], oml)
        # nodes on the ubiquitous skin's mid-surface, not the cap's own mid-plane
        assert gap.mean() == pytest.approx(0.5 * SKIN, rel=0.25, abs=1e-3)
        assert gap.mean() < 0.5 * (SKIN + CAP_PR)
    webs = {run.name: run for run in graph.webs}
    assert float(webs["shear_web_0"].thickness) != float(webs["shear_web_1"].thickness)
    assert {round(float(webs["shear_web_0"].thickness), 6),
            round(float(webs["shear_web_1"].thickness), 6)} == {WEB_FORE, WEB_AFT}


def test_pcomp_writes_the_stack_and_z0(stacked) -> None:  # type: ignore[no-untyped-def]
    w, blade = stacked
    part = KernelShellGeometry(blade).shell_mesh(element_size=2.0)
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
        blade.partition_stacks.plies)
    by_pid = {p.pid: p for p in props.properties}
    su = pr = None
    for e, partition in enumerate(part.partition):
        # parent maps child elements; compare on the kernel elements directly
        del e
        if partition == "spar_cap_suction_surface":
            su = partition
        if partition == "spar_cap_pressure_surface":
            pr = partition
    assert su and pr
    # child elements inherit the parent partition's stack
    found = {"spar_cap_suction_surface": False, "spar_cap_pressure_surface": False}
    for e, src in enumerate(parent):
        partition = part.partition[int(src)]
        if partition not in found:
            continue
        prop = by_pid[int(props.element_pid[e])]
        stack = SKIN + (CAP_SU if "suction" in partition else CAP_PR)
        cap = CAP_SU if "suction" in partition else CAP_PR
        assert prop.thickness == pytest.approx(stack, rel=1e-6)
        assert props.element_thickness[e] == pytest.approx(stack, rel=1e-6)
        assert prop.offset * prop.thickness == pytest.approx(0.5 * cap, rel=1e-6)
        found[partition] = True
    assert all(found.values())
    cards = "\n".join(PropertyCards().lines(ExportModel(mesh, props)))
    for prop in props.properties:
        if not prop.offset:
            continue
        z0 = -(0.5 + prop.offset) * prop.thickness
        assert z0 < -0.5 * prop.thickness
        assert format_float(z0) in cards

