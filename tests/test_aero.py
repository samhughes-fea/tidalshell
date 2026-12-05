"""The aero chain through bem: rotor adapter checks and pressure mapping.

The BEM solver, polars, Viterna, XFOIL driver and Cp shapes live in the bem package and are
tested there (including parity with the solver tidalshell used to carry). Here: tidalshell's
rotor description reaches bem with the right units and frames, and the Cp bem returns maps
onto the mesh reproducing bem's loads.
"""

from __future__ import annotations

import numpy as np
import pytest
from bem import ThinAerofoilCpProvider

from tidalshell.aero.pipeline import HydroLoadPipeline
from tidalshell.aero.polars import AnalyticPolarProvider, AnalyticPolarSource
from tidalshell.aero.pressure_map import integrate_linear
from tidalshell.aero.rotor import OperatingPoint, RotorGeometry, solve_rotor
from tidalshell.app import BladeModel

# Glauert optimum rotor power coefficient with wake rotation (Manwell et al., Table 3.2)
GLAUERT_CP = {5.0: 0.570, 7.5: 0.582, 10.0: 0.585}


def glauert_rotor(tsr: float, n: int = 200, b: int = 3, cl_design: float = 1.0
                  ) -> tuple[RotorGeometry, OperatingPoint, AnalyticPolarProvider]:
    """Ideal rotor with wake rotation (optimum twist and chord), Cd = 0, no losses."""
    r_tip, v = 10.0, 1.0
    omega = tsr * v / r_tip
    edges = np.linspace(0.02 * r_tip, r_tip, n + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    lam_r = tsr * r / r_tip
    phi = 2.0 / 3.0 * np.arctan(1.0 / lam_r)
    chord = 8 * np.pi * r / (b * cl_design) * (1 - np.cos(phi))
    polar = AnalyticPolarProvider(cl_alpha=2 * np.pi)
    alpha_d = cl_design / (2 * np.pi)
    geom = RotorGeometry(r, np.diff(edges), chord, phi - alpha_d, b, edges[0], r_tip)
    return geom, OperatingPoint(v, omega, 0.0, 1.0), polar


@pytest.mark.parametrize("tsr", sorted(GLAUERT_CP))
def test_adapter_recovers_glauert_optimum(tsr: float) -> None:
    """Twist in radians, pitch and annulus widths reach bem correctly: Glauert's Cp."""
    geom, op, polar = glauert_rotor(tsr)
    res = solve_rotor(polar, geom, op, loss_model="none")
    outer = res.r > 0.5 * geom.r_tip
    assert np.all(np.abs(res.a[outer] - 1 / 3) < 0.02)
    assert res.cp == pytest.approx(GLAUERT_CP[tsr], abs=0.01)
    assert res.cp < 16 / 27
    np.testing.assert_allclose(res.alpha, res.phi - geom.twist, atol=1e-12)


def test_adapter_reads_rotor_plane_loads_and_totals() -> None:
    """Thrust and torque are the blade count times bem's rotor-plane loads over the annuli."""
    geom, op, polar = glauert_rotor(6.0, n=40)
    res = solve_rotor(polar, geom, op, loss_model="none")
    assert res.thrust == pytest.approx(3 * np.sum(res.dfn_dr * geom.dr), rel=1e-12)
    assert res.torque == pytest.approx(3 * np.sum(res.dft_dr * geom.r * geom.dr), rel=1e-12)
    assert res.power == pytest.approx(res.torque * op.omega, rel=1e-12)
    q = 0.5 * op.rho * res.w**2 * geom.chord
    np.testing.assert_allclose(res.dfn_dr, q * (res.cl * np.cos(res.phi)
                                                + res.cd * np.sin(res.phi)), rtol=1e-12)
    assert res.case.operating_point.pitch_deg == 0.0


@pytest.fixture(scope="module")
def hydro(model: BladeModel):  # type: ignore[no-untyped-def]
    pipe = HydroLoadPipeline(AnalyticPolarSource(), ThinAerofoilCpProvider())
    return pipe.run(model.geometry, model.dag.table, model.mesh, model.params.aero)


def test_pressure_integrates_to_bem_thrust(model: BladeModel, hydro) -> None:  # type: ignore[no-untyped-def]
    """Per station band, pressure plus surface traction reproduce both BEM components:
    thrust (+y) and the in-plane driving force (-x)."""
    m = model.mesh
    pr = hydro.pressure
    e = pr.element_ids - 1
    f = -pr.gauge_pressure[:, None] * m.normals()[e] * m.areas()[e][:, None]
    band = m.station[e]
    g = model.geometry
    edges = g.hub_radius + HydroLoadPipeline.annulus_edges(None, g,  # type: ignore[arg-type]
                                                           model.params.aero.n_stations)
    total = 0.0
    for k in np.unique(band):
        sel = band == k
        ra = max(g.radius(m.stations[k]), edges[0])
        rb = min(g.radius(m.stations[k + 1]), edges[-1])
        fy = f[sel, 1].sum() + pr.band_traction[k, 1]
        fx = f[sel, 0].sum() + pr.band_traction[k, 0]
        target = integrate_linear(hydro.bem.r, hydro.bem.dfn_dr, ra, rb)
        driving = integrate_linear(hydro.bem.r, hydro.bem.dft_dr, ra, rb)
        assert fy == pytest.approx(target, rel=1e-9, abs=1e-9)
        assert -fx == pytest.approx(driving, rel=1e-9, abs=1e-9)
        total += fy
    # the nodal traction forces carry exactly the band remainders
    assert pr.traction_forces.sum(0) == pytest.approx(pr.band_traction.sum(0), abs=1e-6)
    # the PLOAD4 set integrates the continuous BEM loading exactly; it differs from the
    # BEM's own midpoint-rule thrust sum only by that sum's quadrature error
    exact = integrate_linear(hydro.bem.r, hydro.bem.dfn_dr, edges[0], edges[-1])
    assert total == pytest.approx(exact, rel=1e-9)
    assert total == pytest.approx(hydro.bem.thrust / model.params.aero.n_blades, rel=0.03)


def test_unscaled_pressure_is_close_to_bem(model: BladeModel, hydro) -> None:  # type: ignore[no-untyped-def]
    """The Cp mapping alone (before rescaling) already reproduces BEM within a few %."""
    s = hydro.pressure.band_scale
    active = s != 1.0
    assert np.all(np.abs(s[active] - 1.0) < 0.15)


def test_hydro_summary_physical(hydro) -> None:  # type: ignore[no-untyped-def]
    s = hydro.summary()
    assert 0.2 < s["cp"] < 16 / 27
    assert 0.3 < s["ct"] < 1.0
    assert s["thrust_N"] > 0 and s["power_W"] > 0
