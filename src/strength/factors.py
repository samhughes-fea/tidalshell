"""Partial material safety factors for composite blade laminates.

``gl2010_material_factor`` uses the product form of the GL Guideline (2010) section 5.5.5 for
the short-term (ultimate) strength of fibre-reinforced plastics, gamma_Ma = gamma_M0 * prod
C_ia, with the values below. IEC 61400-5 and DNV-ST-0376 decompose gamma_m differently but
arrive at similar totals (about 2.0 for infused post-cured UD); check the values against the
licensed standard used for certification before relying on them.
"""

from __future__ import annotations

GAMMA_M0 = 1.35  # base factor, short-term strength
C_AGEING = 1.35  # C1a
C_TEMPERATURE = 1.1  # C2a
C_FABRIC = {True: 1.0, False: 1.1}  # C3a: unidirectional / other fabrics
C_POSTCURE = {True: 1.0, False: 1.1}  # C4a: post-cured / not
C_PROCESS = {"infusion": 1.0, "prepreg": 1.0, "pultrusion": 1.0, "winding": 1.0,
             "hand": 1.1}  # C5a


def gl2010_material_factor(unidirectional: bool, postcured: bool = True,
                           process: str = "infusion") -> float:
    """gamma_Ma for the ultimate strength of a laminate (GL 2010 product form)."""
    return (GAMMA_M0 * C_AGEING * C_TEMPERATURE * C_FABRIC[unidirectional]
            * C_POSTCURE[postcured] * C_PROCESS[process])
