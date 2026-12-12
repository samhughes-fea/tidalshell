"""A synthetic section record for the beam-against-shell benchmark tests.

A made-up blade: a cambered 24 % thick profile with a small trailing-edge gap, glass skins
on a foam core, carbon caps, two webs and a trailing-edge web (which the idealisation
leaves out), and a monolithic root. No real blade's data.
"""

from __future__ import annotations

import numpy as np

MATERIALS = {
    "glass": {"E1": 40e9, "E2": 10e9, "G12": 4e9, "nu12": 0.3, "rho": 1900.0},
    "foam": {"E1": 0.15e9, "E2": 0.15e9, "G12": 0.05e9, "nu12": 0.3, "rho": 100.0},
    "carbon": {"E1": 120e9, "E2": 8e9, "G12": 4.5e9, "nu12": 0.3, "rho": 1600.0},
}
CORE, CAP = "foam", "carbon"
TE_GAP = 0.004  # of the chord: closed by the idealisation


def profile(n: int = 81, thickness: float = 0.24, camber: float = 0.02) -> dict:
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    half = (
        5
        * thickness
        * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )
    yc = camber * 4.0 * x * (1.0 - x)
    half = half + 0.5 * (TE_GAP - half[-1]) * x  # an open trailing edge of TE_GAP
    return {"x": x.tolist(), "y_upper": (yc + half).tolist(), "y_lower": (yc - half).tolist()}


def _ply(material: str, t: float) -> list:
    return [material, t, 0.0]


SANDWICH = [_ply("glass", 0.003), _ply(CORE, 0.025), _ply("glass", 0.003)]  # outside first
CAP_SECTOR = [_ply("glass", 0.003), _ply(CAP, 0.02), _ply("glass", 0.003)]
WEB = [_ply("glass", 0.002), _ply(CORE, 0.02), _ply("glass", 0.002)]


def station(index: int, r: float, chord: float, twist: float, monolithic: bool = False) -> dict:
    upper = [[_ply("glass", 0.002), _ply("glass", 0.04)]] if monolithic else [SANDWICH, CAP_SECTOR]
    webs = {"loc": [], "laminae": []} if monolithic else {"loc": [0.2, 0.5, 1.0], "laminae": [WEB]}
    return {
        "index": index,
        "r": r,
        "chord": chord,
        "twist_deg": twist,
        "pitch_axis": 0.3,
        "profile": profile(),
        "upper": {"laminae": upper},
        "webs": webs,
    }


def record_data() -> dict:
    return {
        "materials": MATERIALS,
        "stations": [
            station(0, 1.0, 1.6, 8.0, monolithic=True),
            station(1, 6.0, 1.5, 3.0),
            station(2, 10.0, 1.2, -1.0),
        ],
    }


def record():
    from benchmarks.beam_vs_shell.station_record import SectionRecord

    return SectionRecord(record_data(), core=CORE, cap=CAP)
