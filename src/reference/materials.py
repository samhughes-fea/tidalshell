"""windIO materials as tidalshell material cards."""

from __future__ import annotations

from ..composite.materials import (
    IsotropicMaterial,
    Material,
    NonStructuralMaterial,
    OrthotropicMaterial,
)

Strengths = tuple[float, float, float, float, float]  # Xt, Xc, Yt, Yc, S12 [Pa]


def material_from_windio(m: object, shear: float | None = None,
                         strengths: Strengths | None = None) -> Material:
    """windIO material -> MAT8 (orthotropic) or MAT1; absent strengths stay zero.
    ``strengths`` replaces the file's allowables (Xt, Xc, Yt, Yc, S12)."""
    from ..io.windio import Material as WMat

    assert isinstance(m, WMat)
    if m.non_structural:
        return NonStructuralMaterial(m.name, m.rho)
    if not m.orth:
        return IsotropicMaterial(m.name, m.e[0], m.nu[0], m.rho)
    s12 = m.s[0] if m.s else (shear or 0.0)

    def at(v: tuple[float, ...], i: int) -> float:
        return float(v[i]) if len(v) > i else 0.0

    xt, xc, yt, yc, s = (strengths if strengths is not None
                         else (at(m.xt, 0), at(m.xc, 0), at(m.xt, 1), at(m.xc, 1), float(s12)))
    return OrthotropicMaterial(m.name, at(m.e, 0), at(m.e, 1), at(m.nu, 0), at(m.g, 0), m.rho,
                               at(m.g, 1) or None, at(m.g, 2) or None,
                               xt=xt, xc=xc, yt=yt, yc=yc, s=s)
