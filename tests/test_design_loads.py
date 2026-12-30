"""Design load cases (plan Step 4): environment, BEM extensions and load assembly."""

from __future__ import annotations

from dataclasses import MISSING, fields, replace
from pathlib import Path

import numpy as np
import pytest
from bem import StallAwareCpProvider, ThinAerofoilCpProvider, thin_aerofoil_polar

from tests.tidal_rows import tidal_cases
from tidalshell.aero.pipeline import HydroLoadPipeline
from tidalshell.aero.polars import (
    AnalyticPolarProvider,
    StalledAnalyticPolarSource,
    StationPolarSet,
)
from tidalshell.aero.rotor import OperatingPoint, RotorGeometry, solve_rotor
from tidalshell.app import BladeModel, create_exporter
from tidalshell.loads.cards import (
    SID_TRACTION,
    CentrifugalLoad,
    CombinedLoad,
    GravityLoad,
    NodalForceLoad,
    PressureLoad,
    rotor_to_blade,
)
from tidalshell.loads.envelope import (
    LoadPoint,
    critical_states,
    directions_2d,
    directions_3d,
    hull_2d,
)
from tidalshell.loads.tidal import (
    CurrentProfile,
    DesignLoadBuilder,
    DesignLoadCase,
    LinearWave,
    Site,
)
from tidalshell.loads.wind import WindLoadCase, WindSite
from tidalshell.solvers.runner import MYSTRAN_DIALECT, MystranRunner

G = 9.81


# ----------------------------------------------------------------------------- environment
def test_dispersion_relation_and_limits() -> None:
    w = LinearWave(2.0, 8.0)
    for d in (5.0, 30.0, 500.0):
        k = w.wavenumber(d)
        assert G * k * np.tanh(k * d) == pytest.approx((2 * np.pi / 8.0) ** 2, rel=1e-12)
    assert w.wavenumber(500.0) == pytest.approx((2 * np.pi / 8.0) ** 2 / G, rel=1e-9)
    shallow = LinearWave(0.1, 200.0)
    assert shallow.wavenumber(5.0) == pytest.approx(2 * np.pi / 200.0 / np.sqrt(G * 5.0),
                                                    rel=1e-3)


def test_wave_orbital_velocity() -> None:
    w = LinearWave(2.0, 8.0)
    # deep water: pi H / T at the surface, decaying as exp(k z)
    k = w.wavenumber(500.0)
    assert w.horizontal_velocity(np.array([0.0]), 500.0)[0] == pytest.approx(np.pi * 2.0 / 8.0,
                                                                             rel=1e-9)
    assert w.horizontal_velocity(np.array([-10.0]), 500.0)[0] == pytest.approx(
        np.pi * 2.0 / 8.0 * np.exp(-10.0 * k), rel=1e-9)
    # finite depth: monotone decay towards the bed, non-zero there
    u = w.horizontal_velocity(np.linspace(-30.0, 0.0, 7), 30.0)
    assert np.all(np.diff(u) > 0) and u[0] > 0


def test_current_profile_and_inflow_with_azimuth() -> None:
    site = Site()
    cur = CurrentProfile(2.5)
    assert cur.velocity(np.array([site.hub_height()]), site.hub_height())[0] == 2.5
    top = DesignLoadCase("t", "", cur, None, 0.0)
    bottom = top.at(180.0)
    side = top.at(90.0)
    r = np.array([2.0, 8.0, 13.0])
    vt, vb, vs = top.inflow(site)(r), bottom.inflow(site)(r), side.inflow(site)(r)
    assert np.all(np.diff(vt) > 0) and np.all(np.diff(vb) < 0)  # shear: faster higher up
    assert vs == pytest.approx(np.full(3, 2.5))  # horizontal blade: all at hub height
    assert top.depth_at(r, site) == pytest.approx(site.hub_depth - r)
    with_wave = replace(top, wave=LinearWave(2.0, 8.0)).inflow(site)(r)
    assert np.all(with_wave > vt)
    assert top.gravity_direction() == pytest.approx((0.0, 0.0, -1.0))
    assert bottom.gravity_direction() == pytest.approx((0.0, 0.0, 1.0))
    # at 90 deg the tip has moved towards the blade's -x at top dead centre, so up = +x
    assert side.gravity_direction() == pytest.approx((-1.0, 0.0, 0.0))
    # points off the blade axis: depth uses the full position
    pts = np.array([[0.3, 0.1, 4.0]])
    assert side.depth_of(pts, 1.0, site)[0] == pytest.approx(site.hub_depth - 0.3)
    assert top.depth_of(pts, 1.0, site)[0] == pytest.approx(site.hub_depth - 5.0)


def test_placeholder_rotor_fits_the_water_column() -> None:
    site = Site()
    r_tip = 13.0
    assert site.hub_depth - r_tip > 0.0 and site.hub_depth + r_tip < site.depth
    for case in tidal_cases().values():
        if case.wave is not None:
            assert case.wave.steepness(site.depth) < 1.0 / 7.0


# ----------------------------------------------------------------------------- BEM
def _rotor() -> RotorGeometry:
    r = np.linspace(3.0, 12.5, 12)
    return RotorGeometry(r, np.full(12, 0.8), np.full(12, 1.0), np.radians(np.linspace(15, 2, 12)),
                         3, 1.0, 13.0)


def test_uniform_array_inflow_matches_scalar() -> None:
    geom = _rotor()
    polars = AnalyticPolarProvider(cd0=0.01, k=0.01)
    a = solve_rotor(polars, geom, OperatingPoint(2.5, 1.05))
    b = solve_rotor(polars, geom, OperatingPoint(np.full(12, 2.5), 1.05))
    assert b.thrust == pytest.approx(a.thrust, rel=1e-12)
    assert b.cp == pytest.approx(a.cp, rel=1e-12)


def test_reversed_in_plane_inflow_takes_free_stream_loads() -> None:
    """Yawed inflow whose in-plane component exceeds omega r (root annuli) is outside the
    windmill momentum domain: those annuli take the free-stream (parked) section loads and
    are flagged; the others are solved as without them."""
    geom = _rotor()
    polar = thin_aerofoil_polar()
    polars = StationPolarSet([0.0], [polar])
    omega = 0.3
    tang = np.where(geom.r < 6.0, -2.0 * omega * geom.r, 0.0)  # reverses the inner annuli
    res = solve_rotor(polars, geom, OperatingPoint(3.0, omega, 0.0, 1025.0, tang))
    free = geom.r < 6.0
    assert res.free_stream is not None and np.array_equal(res.free_stream, free)
    vt = omega * geom.r + tang
    phi = np.arctan2(3.0, vt)
    cl, cd = polar.at(phi - geom.twist)
    q = 0.5 * 1025.0 * (9.0 + vt**2) * geom.chord
    assert res.dfn_dr[free] == pytest.approx((q * (cl * np.cos(phi) + cd * np.sin(phi)))[free],
                                             rel=1e-12)
    assert np.all(res.a[free] == 0.0) and not res.used_fallback[free].any()
    plain = solve_rotor(polars, geom, OperatingPoint(3.0, omega, 0.0, 1025.0))
    assert res.dfn_dr[~free] == pytest.approx(plain.dfn_dr[~free], rel=1e-6)


def test_parked_rotor_is_free_stream_drag() -> None:
    """Parked: phi = 90 deg, alpha = 90 - twist, no induction; section normal force is
    q c (cl cos phi + cd sin phi) = q c cd."""
    geom = _rotor()
    polar = thin_aerofoil_polar()
    v = np.linspace(3.0, 4.0, 12)
    res = solve_rotor(StationPolarSet([0.0], [polar]), geom, OperatingPoint(v, 0.0))
    alpha = 0.5 * np.pi - geom.twist
    cl, cd = polar.at(alpha)
    assert res.alpha == pytest.approx(alpha)
    assert res.dfn_dr == pytest.approx(0.5 * 1025.0 * v**2 * geom.chord * cd, rel=1e-12)
    assert res.dft_dr == pytest.approx(0.5 * 1025.0 * v**2 * geom.chord * cl, rel=1e-12)
    assert res.power == 0.0 and np.all(res.a == 0.0)


# ----------------------------------------------------------------------------- loads
@pytest.fixture(scope="module")
def builder() -> DesignLoadBuilder:
    return DesignLoadBuilder(HydroLoadPipeline(StalledAnalyticPolarSource(),
                                               StallAwareCpProvider(ThinAerofoilCpProvider())))


def _pressure(loads: tuple[object, ...]) -> PressureLoad:
    return next(x for x in loads if isinstance(x, PressureLoad))


@pytest.mark.parametrize(("name", "azimuth"), [("rated", 0.0), ("parked", 0.0),
                                               ("parked", 180.0), ("rated", 90.0)])
def test_case_loads_are_consistent(model: BladeModel, builder: DesignLoadBuilder,
                                   name: str, azimuth: float) -> None:
    case = tidal_cases()[name].at(azimuth)
    m = model.mesh
    dry = builder.build(model, replace(case, hydrostatic=False))
    p = _pressure(dry.loads)
    e = np.asarray(p.element_ids) - 1
    fy = float((p.gauge_pressure * -m.normals()[e, 1] * m.areas()[e]).sum())
    # the mapped pressure reproduces the BEM thrust of one blade over the loaded range
    per_blade = dry.hydro.bem.thrust / model.params.aero.n_blades
    assert fy == pytest.approx(per_blade, rel=0.05)
    wet = builder.build(model, case)
    # the mapped elements come first, then the plate that closes the tip: water pressure only
    q = _pressure(wet.loads)
    tip = m.tags["tip_elements"]
    assert np.array_equal(q.element_ids, np.concatenate([p.element_ids, tip + 1]))
    hs = q.gauge_pressure - np.concatenate([p.gauge_pressure, np.zeros(tip.size)])
    depth = case.depth_of(m.centroids()[np.concatenate([e, tip])], model.blade.hub_radius, Site())
    assert hs == pytest.approx(1025.0 * G * depth, rel=1e-12)
    grav = next(x for x in wet.loads if isinstance(x, GravityLoad))
    assert grav.direction == case.gravity_direction()
    rotating = any(isinstance(x, CentrifugalLoad) for x in wet.loads)
    assert rotating == (case.omega is None or case.omega > 0)


@pytest.mark.parametrize("azimuth", [0.0, 90.0, 180.0])
def test_water_pressure_on_the_sealed_blade_is_its_buoyancy(model: BladeModel,
                                                            azimuth: float) -> None:
    """Archimedes: on the skin, the tip plate and the root plane together, the still water's
    pressure is ``rho g V`` upwards. The tip plate alone carries depth pressure times area."""
    from bem import AerodynamicLoadCase

    m, site = model.mesh, Site()
    case = replace(tidal_cases()["parked"], omega=0.0).at(azimuth)
    hub, zero = model.blade.hub_radius, np.zeros(2)
    still = AerodynamicLoadCase(
        **{f.name: zero for f in fields(AerodynamicLoadCase)
           if f.default is MISSING and f.default_factory is MISSING}
        | {"r_m": np.array([hub, hub + model.blade.span])})
    load = _pressure(DesignLoadBuilder(None, site).build(model, case, section_load=still).loads)
    e = np.asarray(load.element_ids) - 1
    n, area, c = m.normals(), m.areas(), m.corners()
    force = -load.gauge_pressure[:, None] * n[e] * area[e][:, None]

    tip = np.isin(e, m.tags["tip_elements"])
    assert tip.sum() == m.tags["tip_elements"].size > 0
    assert n[e[tip], 2] == pytest.approx(1.0)
    tip_area = area[e[tip]].sum()
    centre = (m.centroids()[e[tip]] * area[e[tip], None]).sum(axis=0) / tip_area
    depth = float(case.depth_of(centre, model.blade.hub_radius, site)[0])
    assert force[tip].sum(axis=0) == pytest.approx([0.0, 0.0, -site.rho * G * depth * tip_area])

    # the skin's own edge at each end, apart from the plates that close them
    ends = _edge_loops(m.quads[e[~tip]], m.xyz, model.blade.span)
    assert tip_area == pytest.approx(-_loop_area(ends["tip"]), rel=1e-9)

    # close the root with triangles on its edge loop, from its centre (the origin)
    a, b = ends["root"][:, 0], ends["root"][:, 1]
    down = np.cross(b, a) / 2.0  # area times the outward normal, -z
    assert down[:, 2].sum() == pytest.approx(-_loop_area(ends["root"]), rel=1e-9)
    force_sum, moment = force.sum(axis=0), np.cross(m.centroids()[e], force).sum(axis=0)
    for point in (a / 2.0, b / 2.0, (a + b) / 2.0):  # exact for a quadratic integrand
        q = site.rho * G * case.depth_of(point, hub, site)
        part = -(q / 3.0)[:, None] * down
        force_sum = force_sum + part.sum(axis=0)
        moment = moment + np.cross(point, part).sum(axis=0)

    # the volume inside, from tetrahedra on the origin (none stands on the root plane)
    x = np.concatenate([c[e][:, [0, 1, 2]], c[e][:, [0, 2, 3]]])
    six = np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2]))
    volume = six.sum() / 6.0
    middle = (six[:, None] * x.sum(axis=1)).sum(axis=0) / 24.0 / volume
    buoyancy = site.rho * G * volume
    assert force_sum == pytest.approx(buoyancy * case.up(), abs=5e-4 * buoyancy)
    assert moment == pytest.approx(np.cross(middle, buoyancy * case.up()),
                                   abs=5e-4 * buoyancy * model.blade.span)


def _edge_loops(quads: np.ndarray, xyz: np.ndarray, span: float) -> dict[str, np.ndarray]:
    """The directed free edges ``(n, 2, 3)`` of the skin at its root and its tip."""
    edges = {(int(q[k]), int(q[(k + 1) % 4])) for q in quads for k in range(4)}
    assert quads.min() >= 0  # the skin is quads only
    free = np.array([edge for edge in edges if edge[::-1] not in edges])
    ends = xyz[free]
    tip = np.isclose(ends[:, :, 2], span).all(axis=1)
    root = np.isclose(ends[:, :, 2], 0.0).all(axis=1)
    assert (tip | root).all()
    return {"tip": ends[tip], "root": ends[root]}


def _loop_area(edges: np.ndarray) -> float:
    """The area inside directed edges, positive when they run counter-clockwise about +z."""
    return float(np.cross(edges[:, 0], edges[:, 1])[:, 2].sum() / 2.0)


def test_the_summary_says_what_the_tip_closure_does_not_carry(
        model: BladeModel, builder: DesignLoadBuilder) -> None:
    case = tidal_cases()["rated"].at(0.0)
    built = builder.build(model, case)
    area = model.mesh.areas()[model.mesh.tags["tip_elements"]].sum()
    r_tip = model.blade.hub_radius + model.blade.span
    speed2 = float(case.inflow(Site())(np.array([r_tip]))[0]) ** 2 + (built.omega * r_tip) ** 2
    left_out = built.summary["tip_closure_hydrodynamic"]
    assert left_out["applied"] is False
    assert left_out["up_to_N"] == pytest.approx(0.5 * 1025.0 * speed2 * area)


def test_flooded_blade_has_no_water_pressure_on_its_tip(model: BladeModel,
                                                        builder: DesignLoadBuilder) -> None:
    case = replace(tidal_cases()["parked"], hydrostatic=False)
    ids = np.asarray(_pressure(builder.build(model, case).loads).element_ids) - 1
    assert not np.isin(ids, model.mesh.tags["tip_elements"]).any()


# ----------------------------------------------------------------------------- wind cases
def test_rotor_to_blade_follows_the_twist_sense() -> None:
    """Pitch turns the blade like twist (counter-clockwise about +z, towards feather): at 90
    deg the chord (blade +x, towards the TE) lies along the rotor axis (+y), so a rotor-plane
    force (+x) is flapwise (-y) in the blade."""
    r = rotor_to_blade(90.0)
    assert r @ np.array([0.0, 1.0, 0.0]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-15)
    assert r @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, -1.0, 0.0], abs=1e-15)
    assert r @ r.T == pytest.approx(np.eye(3), abs=1e-15)


def _wind(model: BladeModel) -> tuple[DesignLoadBuilder, WindLoadCase]:
    r_tip = model.blade.hub_radius + model.blade.span
    site = WindSite(hub_height=3.0 * r_tip, rotor_diameter=2.0 * r_tip)
    pipe = HydroLoadPipeline(StalledAnalyticPolarSource(),
                             StallAwareCpProvider(ThinAerofoilCpProvider()))
    case = WindLoadCase("w", "1.3", "pitched, rotating, factored", 40.0, 6.0 / r_tip * 40.0,
                        20.0, 1.35, yaw_deg=20.0, azimuth_deg=90.0)
    return DesignLoadBuilder(pipe, site), case  # type: ignore[arg-type]


def test_wind_case_loads_in_the_pitched_blade_frame(model: BladeModel) -> None:
    builder, case = _wind(model)
    cl = builder.build(model, case)
    to_blade = rotor_to_blade(case.pitch_deg)
    m = model.mesh
    p = _pressure(cl.loads)
    e = np.asarray(p.element_ids) - 1
    fp = (-np.asarray(p.gauge_pressure)[:, None] * m.normals()[e] * m.areas()[e][:, None]).sum(0)
    tr = next(x for x in cl.loads if isinstance(x, NodalForceLoad) and x.load_set == SID_TRACTION)
    total = fp + np.asarray(tr.forces).sum(0)
    # pressure + traction = the BEM loading (both components), turned into the blade frame
    b = cl.hydro.bem
    edges = model.blade.hub_radius + builder.pipeline.annulus_edges(
        model.blade, model.params.aero.n_stations)
    from tidalshell.aero.pressure_map import integrate_linear
    bem = np.array([-integrate_linear(b.r, b.dft_dr, edges[0], edges[-1]),
                    integrate_linear(b.r, b.dfn_dr, edges[0], edges[-1]), 0.0])
    assert total[:2] == pytest.approx(case.load_factor * (to_blade @ bem)[:2], rel=1e-9)
    grav = next(x for x in cl.loads if isinstance(x, GravityLoad))
    assert grav.direction == pytest.approx(to_blade @ np.asarray(case.gravity_direction()))
    cen = next(x for x in cl.loads if isinstance(x, CentrifugalLoad))
    assert cen.axis == pytest.approx(to_blade @ np.array([0.0, -1.0, 0.0]))
    comb = next(x for x in cl.loads if isinstance(x, CombinedLoad))
    assert SID_TRACTION in comb.sets
    # the partial load factor sits in the sources (unit LOAD card)
    gf = case.load_factor
    assert gf == 1.35
    assert grav.g == pytest.approx(gf * 9.81)
    assert cen.omega_effective**2 == pytest.approx(gf * case.omega**2)


def test_root_loads_carry_the_partial_load_factor(model: BladeModel) -> None:
    builder, case = _wind(model)
    n = builder.root_loads(model, builder.build(model, case))
    a = builder.root_loads(model, builder.build(model, replace(case, load_factor=1.1)))
    ratio = 1.35 / 1.1
    assert n.flap == pytest.approx(ratio * a.flap, rel=1e-12)
    assert n.edge == pytest.approx(ratio * a.edge, rel=1e-12)
    assert n.force == pytest.approx(ratio * a.force, rel=1e-12)


# ----------------------------------------------------------------------------- envelope
def _points(xy: np.ndarray) -> list[LoadPoint]:
    return [LoadPoint(f"p{i}", "c", 0.0, np.array([x, y, t]), np.zeros(3))
            for i, (x, y, t) in enumerate(xy)]


def test_hull_and_critical_states_on_a_circle() -> None:
    a = np.radians(np.arange(0.0, 360.0, 10.0))
    pts = _points(np.column_stack([2e6 * np.cos(a), 1e6 * np.sin(a), np.zeros(a.size)]))
    pts.append(LoadPoint("inside", "c", 0.0, np.array([1e5, 1e5, 0.0]), np.zeros(3)))
    hull = hull_2d(pts)
    assert len(hull) == 37  # 36 ellipse points, closed; the interior point is not on it
    crit = critical_states(pts, directions_2d(4))
    assert [c.point.label for c in crit] == ["p0", "p9", "p18", "p27"]


def test_critical_states_include_torsion_extremes() -> None:
    xy = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.02], [0.0, 0.0, -0.02],
                   [-1.0, -1.0, 0.0]])
    crit = {c.point.label for c in critical_states(_points(xy), directions_3d())}
    # torsion is tiny in absolute terms but normalised per axis, so its extremes count
    assert {"p2", "p3"} <= crit


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["tidal", "wind"])
def test_root_loads_match_solver_reactions(model: BladeModel, builder: DesignLoadBuilder,
                                           tmp_path: Path, kind: str) -> None:
    """Statics of the applied loads equal minus MYSTRAN's root reactions (rotating, blade
    horizontal: pressure, traction, gravity and centrifugal all contribute; the wind case is
    pitched and carries a partial load factor on the LOAD card)."""
    runner = MystranRunner()
    if not runner.available:
        pytest.skip("MYSTRAN not available")
    if kind == "tidal":
        case = tidal_cases()["rated"].at(90.0)
    else:
        builder, case = _wind(model)  # type: ignore[assignment]
    cl = builder.build(model, case)
    rl = builder.root_loads(model, cl)
    create_exporter(MYSTRAN_DIALECT).export(model, tmp_path, list(cl.loads))
    spc = runner.run(tmp_path / "model_static.bdf").raise_on_failure().read_op2().spc_forces[4]
    nid = spc.node_gridtype[:, 0]
    keep = nid <= model.mesh.n_nodes
    f = spc.data[0][keep, :3]
    mom = spc.data[0][keep, 3:]
    x = model.mesh.xyz[nid[keep] - 1]
    reaction = np.cross(x, f).sum(axis=0) + mom.sum(axis=0)
    applied = np.array([-rl.flap, -rl.edge, rl.torsion])  # back to (Mx, My, Mz)
    scale = np.abs(applied).max()
    assert np.abs(reaction + applied).max() <= 2e-3 * scale
    assert f.sum(axis=0) == pytest.approx(-rl.force, abs=2e-3 * np.abs(rl.force).max())
