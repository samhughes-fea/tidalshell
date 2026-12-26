"""T2: the kernel's blade built from tidalshell's parametric blade."""

from __future__ import annotations

import dataclasses as dc

import numpy as np
import pytest

from tidalshell.app import create_kernel_geometry_from_params
from tidalshell.core.errors import ParameterError
from tidalshell.core.interfaces import ShellGeometry
from tidalshell.factories import geometry_from_params, library_from_params
from tidalshell.geometry import KernelShellGeometry, kernel_blade_from_params
from tidalshell.geometry.blade import OML_TOLERANCE, oml_gap
from tidalshell.geometry.outer_shape import section_at, unit_coordinates
from tidalshell.params import CapParams, LawSpec, ModelParams, WebParams

H = 0.5  # element size [m] of the meshes checked here


@pytest.fixture(scope="module")
def params() -> ModelParams:
    return ModelParams()


@pytest.fixture(scope="module")
def blade(params: ModelParams) -> object:
    return kernel_blade_from_params(params)


@pytest.fixture(scope="module")
def mesh(blade: object):  # type: ignore[no-untyped-def]
    return KernelShellGeometry(blade).shell_mesh(element_size=H)


def _local(g, points: np.ndarray) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Blade-frame points in tidalshell's section frame (pitch axis origin, untwisted)."""
    z = points[:, 2]
    t = np.radians(g.twist_deg(z))
    x, y = points[:, 0] - g.prebend_x(z), points[:, 1] - g.prebend_y(z)
    return np.column_stack([np.cos(t) * x + np.sin(t) * y, -np.sin(t) * x + np.cos(t) * y])


def _nodes(mesh, partition: str) -> np.ndarray:  # type: ignore[no-untyped-def]
    ids = sorted({k for e, p in zip(mesh.elements, mesh.partition, strict=True)
                  if p == partition for k in e})
    return np.asarray(mesh.nodes[ids])


def test_oml_matches_tidalshell_along_the_span(params: ModelParams, blade) -> None:  # type: ignore[no-untyped-def]
    g = geometry_from_params(params.blade)
    zs = np.array([s.z for s in blade.stations])
    # every station, and eight points inside every interval (the refinement probes three)
    probes = np.concatenate([zs, *(zs[:-1] + f * np.diff(zs) for f in np.arange(1, 8) / 8)])
    gaps = np.array([oml_gap(g, blade, float(z)) for z in probes])
    assert gaps.max() <= OML_TOLERANCE, f"{gaps.max() * 1e3:.3f} mm at z = {probes[gaps.argmax()]}"


def test_sections_have_the_inputs_shape(params: ModelParams) -> None:
    """The unit section is the CST shape with the asked thickness and trailing edge, and the
    root is a circle about the pitch axis."""
    from math import comb

    b = params.blade
    g = geometry_from_params(b)
    z = 8.0
    unit = unit_coordinates(g, z)
    n = b.n_airfoil_points
    x, yu, yl = unit[:n, 0][::-1], unit[:n, 1][::-1], np.concatenate([[unit[n - 1, 1]],
                                                                     unit[n:, 1]])
    te = g.te_thickness.scalar(z)
    assert yu[-1] - yl[-1] == pytest.approx(te, abs=1e-9)
    base = [np.sqrt(x) * (1 - x) * sum(w * comb(5, i) * x**i * (1 - x) ** (5 - i)
                                       for i, w in enumerate(ws))
            for ws in (b.cst_upper, b.cst_lower)]
    camber, half = 0.5 * (base[0] + base[1]), 0.5 * (base[0] - base[1])
    half *= g.thickness_ratio.scalar(z) / (2.0 * half.max())
    assert np.abs(yu - (camber + half + 0.5 * te * x)).max() < 5e-5
    assert np.abs(yl - (camber - half - 0.5 * te * x)).max() < 5e-5
    root = np.asarray(section_at(g, 0.0).contour_points(n))
    assert np.hypot(root[:, 0] - g.pivot(0.0), root[:, 1]) == pytest.approx(0.5, abs=1e-5)


def test_stations_include_the_law_knots_and_topology_events(params: ModelParams, blade) -> None:  # type: ignore[no-untyped-def]
    zs = {round(s.z, 9) for s in blade.stations}
    b = params.blade
    for z in (*b.chord.z, *b.twist_deg.z, *b.thickness_ratio.z, *b.pitch_axis.z,
              b.root_cylinder_end, b.transition_end, *(r.z for r in params.structure.ribs)):
        assert round(z, 9) in zs
    assert min(zs) == 0.0 and max(zs) == b.span


def test_webs_lie_at_tidalshell_chord_positions(params: ModelParams, mesh) -> None:  # type: ignore[no-untyped-def]
    g = geometry_from_params(params.blade)
    webs = sorted(params.structure.webs, key=lambda w: w.position.values[0])
    stations = np.asarray(mesh.stations)
    for j, web in enumerate(webs):
        p = _nodes(mesh, f"shear_web_{j}")
        on = np.min(np.abs(p[:, 2][:, None] - stations[None]), axis=1) < 1e-9
        p = p[on]
        x = _local(g, p)[:, 0]
        want = (web.position.to_law()(p[:, 2]) - g.pitch_axis(p[:, 2])) * g.chord(p[:, 2])
        # chord-normal, at tidalshell's x (to the kernel's section polylines: about 10 um)
        assert np.abs(x - want).max() < OML_TOLERANCE, web.name
        assert np.ptp(p[:, 2]) == pytest.approx(params.blade.span)


def test_caps_are_stacked_on_the_skin_with_the_layup_thicknesses(params: ModelParams,
                                                                 mesh) -> None:  # type: ignore[no-untyped-def]
    lib = library_from_params(params)
    skin, cap = lib.layup("skin"), lib.layup("spar_cap")
    seen = set()
    for z, part, layers, ts in zip(mesh.owner, mesh.partition, mesh.layers,
                                   mesh.layer_thicknesses, strict=True):
        if not part.startswith("spar_cap_"):
            continue
        seen.add(part)
        assert len(layers) == 2 and layers[0] == part and layers[1].startswith("skin_")
        assert ts[1] == pytest.approx(float(skin.thickness(np.array([z]))[0]), rel=1e-9)
        assert ts[0] + ts[1] == pytest.approx(float(cap.thickness(np.array([z]))[0]), rel=1e-9)
    assert seen == {"spar_cap_suction_surface", "spar_cap_pressure_surface"}


def _polyline_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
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


def test_cap_nodes_stay_on_the_skin_and_the_stack_is_the_layup(params: ModelParams,
                                                               blade) -> None:  # type: ignore[no-untyped-def]
    """T6: the cap's nodes are the skin mid-surface. Its stack is the layup,
    and its eccentricity is half the cap plies only."""
    lib = library_from_params(params)
    z = 6.0
    skin_t = float(lib.layup("skin").thickness(np.array([z]))[0])
    cap_t = float(lib.layup("spar_cap").thickness(np.array([z]))[0])
    graph = blade.section_at(z).shell_graph()
    oml = np.asarray(blade.oml_polyline(z))[:, :2]
    caps = [run for run in graph.loop if "spar_cap" in run.name]
    assert caps
    for run in caps:
        gap = _polyline_distance(np.asarray(run.points)[:, :2], oml)
        assert gap.mean() == pytest.approx(0.5 * skin_t, rel=0.2, abs=5e-4)
        assert gap.mean() < 0.5 * cap_t
        assert run.eccentricity_m == pytest.approx(0.5 * (cap_t - skin_t), rel=1e-6)
        assert sum(run.layer_thicknesses_m) == pytest.approx(cap_t, rel=1e-6)
        assert float(run.thickness) == pytest.approx(skin_t, rel=1e-6)
    root = float(lib.layup("skin").thickness(np.array([1.0]))[0])
    outboard = float(lib.layup("skin").thickness(np.array([4.0]))[0])
    assert root > outboard
    for station, want in ((1.0, root), (4.0, outboard)):
        skins = [run for run in blade.section_at(station).shell_graph().loop
                 if "spar_cap" not in run.name]
        assert skins and all(float(run.thickness) == pytest.approx(want, rel=1e-6) for run in skins)


def test_ribs_and_tip_closure(params: ModelParams, mesh) -> None:  # type: ignore[no-untyped-def]
    for rib in params.structure.ribs:
        p = _nodes(mesh, rib.name)
        assert len(p) and np.allclose(p[:, 2], rib.z)
    tip = [e for e, s in zip(mesh.elements, mesh.surface, strict=True) if s == "tip_closure"]
    parts = {p for p, s in zip(mesh.partition, mesh.surface, strict=True) if s == "tip_closure"}
    assert tip and parts == {"skin"}
    assert np.allclose(mesh.nodes[sorted({k for e in tip for k in e})][:, 2], params.blade.span)


def test_partial_span_web(params: ModelParams) -> None:
    webs = (WebParams("web_fore", LawSpec.const(0.25)),
            WebParams("web_aft", LawSpec.const(0.40), z_start=1.0, z_end=8.0))
    p = dc.replace(params, structure=dc.replace(params.structure, webs=webs))
    mesh = KernelShellGeometry(kernel_blade_from_params(p)).shell_mesh(element_size=H)
    z = _nodes(mesh, "shear_web_1")[:, 2]
    assert z.min() == pytest.approx(1.0) and z.max() == pytest.approx(8.0)
    assert {1.0, 8.0} <= set(mesh.stations)
    assert np.ptp(_nodes(mesh, "shear_web_0")[:, 2]) == pytest.approx(params.blade.span)


def test_tilt_distinct_caps_oml_and_a_varying_stringer_build(params: ModelParams) -> None:
    """G12–G15: the kernel carries these. A coarse loft only checks that the call stands."""
    from tidalshell.params import StringerParams

    webs = (WebParams("web_fore", LawSpec.const(0.25), tilt_deg=5.0, layup="web"),
            WebParams("web_aft", LawSpec.const(0.55), layup="skin"))
    caps = (CapParams("cap_ss", "suction"),
            CapParams("cap_ps", "pressure", center=LawSpec.const(0.45)))
    stringers = (StringerParams(
        "stringer", position=LawSpec.table((0.0, 12.0), (0.55, 0.7)),
        height=LawSpec.table((0.0, 12.0), (0.02, 0.05)),
    ),)
    structure = dc.replace(params.structure, webs=webs, caps=caps, wall_reference="oml",
                           stringers=stringers)
    blade = kernel_blade_from_params(dc.replace(params, structure=structure),
                                     oml_tolerance=1.0, n_stations=5)
    assert blade.wall_reference == "oml"
    assert blade.twist_sense == "nose_down"
    assert blade._web_tilt_fn(6.0) == (5.0, 0.0)


def test_a_cap_layup_that_is_not_on_the_skin_still_raises(params: ModelParams) -> None:
    layups = tuple(dc.replace(L, base=None) if L.name == "spar_cap" else L for L in params.layups)
    with pytest.raises(ParameterError, match="stacked"):
        kernel_blade_from_params(dc.replace(params, layups=layups))


def test_through_the_composition_root(params: ModelParams) -> None:
    geometry = create_kernel_geometry_from_params(params)
    assert isinstance(geometry, ShellGeometry)
    assert geometry.span == (0.0, params.blade.span)
