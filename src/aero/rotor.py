"""The rotor as tidalshell describes it, solved by the bem package.

tidalshell describes a rotor by annuli between spanwise edges (radius, width,
chord, twist in radians) and an operating point in radians with a free stream
that may vary along the blade. :func:`solve_rotor` hands that to
:func:`bem.aerodynamic_load_case` (Prandtl tip and hub loss with Buhl's
correction, Ning's fallback) and :func:`bem.rotor_loads`, and returns the
rotor-plane quantities the pressure mapping and the load summaries read.
No blade-element momentum is solved here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bem import (
    FALLBACK_NING,
    LOSS_PRANDTL_BUHL,
    AerodynamicLoadCase,
    CpProvider,
    Inflow,
    OuterShape,
    RotorLoads,
    SectionPolar,
    StationInflow,
    aerodynamic_load_case,
    rotor_loads,
)
from bem import OperatingPoint as BemOperatingPoint

from ..core.interfaces import PolarProvider
from ..core.types import AnyArray, FloatArray


@dataclass(frozen=True)
class RotorGeometry:
    r: FloatArray  # annulus centre radii [m]
    dr: FloatArray  # annulus widths [m]
    chord: FloatArray
    twist: FloatArray  # [rad]
    n_blades: int
    r_hub: float
    r_tip: float


@dataclass(frozen=True)
class OperatingPoint:
    """Axial free stream ``velocity`` is a scalar or one value per annulus (sheared current,
    wave orbital velocity along the blade's own line at a given azimuth)."""

    velocity: float | FloatArray  # axial free stream [m/s]
    omega: float  # rotor speed [rad/s]; 0 = parked
    pitch: float = 0.0  # [rad]
    rho: float = 1025.0
    #: in-plane free-stream component along the section's tangential direction [m/s],
    #: positive where it adds to the relative velocity Omega r of the rotation (yawed or
    #: skewed inflow at the loaded blade's azimuth); scalar or one value per annulus
    tangential: float | FloatArray = 0.0

    def axial(self, r: FloatArray) -> FloatArray:
        """Axial free stream at the annulus radii ``r``."""
        return np.asarray(np.broadcast_to(np.asarray(self.velocity, dtype=np.float64),
                                          np.shape(r)), dtype=np.float64)

    def in_plane(self, r: FloatArray) -> FloatArray:
        """The tangential free stream at the annulus radii ``r`` (``Ω r`` not included)."""
        return np.asarray(np.broadcast_to(np.asarray(self.tangential, dtype=np.float64),
                                          np.shape(r)), dtype=np.float64)


@dataclass(frozen=True)
class RotorBem:
    """bem's solution in the rotor plane, per blade, at the annulus centres.

    ``dfn_dr`` is along the rotor axis (thrust) and ``dft_dr`` in the plane of
    rotation (driving torque). Totals are bem's :class:`~bem.RotorLoads`.
    ``case`` is bem's load case itself.
    """

    r: FloatArray
    a: FloatArray
    a_prime: FloatArray
    phi: FloatArray
    alpha: FloatArray
    w: FloatArray
    cl: FloatArray
    cd: FloatArray
    dfn_dr: FloatArray
    dft_dr: FloatArray
    thrust: float
    torque: float
    power: float
    cp: float
    ct: float
    used_fallback: AnyArray
    free_stream: AnyArray
    case: AerodynamicLoadCase


def rotor_from_edges(z_edges: FloatArray, chord: FloatArray, twist: FloatArray,
                     hub_radius: float, span: float, n_blades: int) -> RotorGeometry:
    """Annuli between consecutive spanwise edges; section data given at annulus centres."""
    r_edges = hub_radius + np.asarray(z_edges, dtype=np.float64)
    r = 0.5 * (r_edges[1:] + r_edges[:-1])
    return RotorGeometry(r, np.diff(r_edges), chord, twist, n_blades, hub_radius,
                         hub_radius + span)


def station_labels(n: int) -> list[str]:
    """One aerofoil label per annulus: its polar and section are looked up by it."""
    return [f"annulus {k}" for k in range(n)]


def outer_shape(geom: RotorGeometry) -> OuterShape:
    """The annuli as bem's outer shape (radius, width, chord, twist in degrees)."""
    return OuterShape(
        z_m=tuple(float(v) for v in geom.r),
        chord_m=tuple(float(v) for v in geom.chord),
        twist_deg=tuple(float(v) for v in np.degrees(geom.twist)),
        aerofoil=tuple(station_labels(len(geom.r))),
        hub_radius_m=float(geom.r_hub),
        tip_radius_m=float(geom.r_tip),
        width_m=tuple(float(v) for v in geom.dr),
    )


def operating_point(geom: RotorGeometry, op: OperatingPoint,
                    viscosity: float | None = None) -> BemOperatingPoint:
    """bem's operating point with the free stream at every annulus.

    The reference speed recorded on bem's ``Inflow`` is the disc-averaged
    axial free stream (weighted by ``r dr``); bem normalises Cp and Ct by the
    same average. A disc whose average axial stream is not positive records
    zero: the stations carry their own speeds.
    """
    axial = op.axial(geom.r)
    weight = np.asarray(geom.r) * np.asarray(geom.dr)
    reference = float(np.sum(axial * weight) / np.sum(weight))
    return BemOperatingPoint(
        inflow=Inflow(max(reference, 0.0), op.rho, viscosity),
        rotor_speed_rad_s=float(op.omega),
        pitch_deg=float(np.degrees(op.pitch)),
        n_blades=int(geom.n_blades),
        station_inflow=StationInflow(axial.tolist(), op.in_plane(geom.r).tolist()),
    )


def section_polar(provider: PolarProvider, shape: OuterShape) -> SectionPolar:
    """``(aerofoil, alpha) -> (Cl, Cd, Cm)`` from a :class:`PolarProvider`.

    Each aerofoil label is looked up at the radius of its station. ``Cm``
    comes from :meth:`PolarProvider.pitching_moment`; a provider without one
    returns 0, a polar without a moment, not a measured zero.
    """
    radii: dict[str, float] = {}
    for name, z in zip(shape.aerofoil, shape.z_m, strict=True):
        radius = float(z)
        previous = radii.get(name)
        if previous is not None and previous != radius:
            raise ValueError(f"aerofoil {name!r} is used at more than one radius")
        radii[name] = radius

    def polar(aerofoil: str, alpha_rad: float) -> tuple[float, float, float]:
        if aerofoil not in radii:
            raise ValueError(f"no station for aerofoil {aerofoil!r}")
        alpha = np.asarray([alpha_rad], dtype=np.float64)
        radius = np.asarray([radii[aerofoil]], dtype=np.float64)
        cl, cd = provider.coefficients(alpha, radius)
        cm = provider.pitching_moment(alpha, radius)
        return (float(np.asarray(cl, dtype=np.float64).reshape(-1)[0]),
                float(np.asarray(cd, dtype=np.float64).reshape(-1)[0]),
                float(np.asarray(cm, dtype=np.float64).reshape(-1)[0]))

    return polar


def solve_rotor(polars: PolarProvider, geom: RotorGeometry, op: OperatingPoint, *,
                viscosity: float | None = None, pressure: CpProvider | None = None,
                loss_model: str = LOSS_PRANDTL_BUHL) -> RotorBem:
    """Solve the annuli with bem and read the rotor-plane loads and totals.

    ``pressure`` asks bem for the chordwise Cp of each annulus at its solved
    angle of attack (on the case's ``pressure``); it needs ``viscosity``.
    """
    shape = outer_shape(geom)
    case = aerodynamic_load_case(shape, operating_point(geom, op, viscosity),
                                 section_polar(polars, shape), loss_model=loss_model,
                                 fallback=FALLBACK_NING, pressure=pressure)
    totals: RotorLoads = rotor_loads(case, shape)
    return RotorBem(
        r=case.z_m, a=case.axial_induction, a_prime=case.tangential_induction,
        phi=case.inflow_angle_rad, alpha=case.angle_of_attack_rad,
        w=np.asarray(case.relative_speed_m_s), cl=np.asarray(case.lift_coefficient),
        cd=np.asarray(case.drag_coefficient), dfn_dr=np.asarray(case.normal_force_n_per_m),
        dft_dr=np.asarray(case.tangential_force_n_per_m), thrust=totals.thrust_n,
        torque=totals.torque_nm, power=totals.power_w, cp=totals.power_coefficient,
        ct=totals.thrust_coefficient, used_fallback=np.asarray(case.used_fallback),
        free_stream=np.asarray(case.free_stream), case=case)
