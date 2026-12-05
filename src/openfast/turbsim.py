"""TurbSim full-field turbulence (IEC Kaimal) for OpenFAST, from a template input file.

``FullField`` is a wind input for :class:`tidalshell.openfast.cases.FastCase` (InflowWind
WindType = 3). The template's grid, time step and spectral settings are kept; the case sets
the hub speed, seed, IEC turbulence type and category, and the usable length.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .deck import InputFile

DEFAULT_EXE = Path(__file__).resolve().parents[2] / "tools" / "openfast" / "TurbSim.exe"


@dataclass(frozen=True)
class FullField:
    """A TurbSim binary full-field file."""

    bts: Path


@dataclass(frozen=True)
class TurbSimCase:
    name: str
    v_hub: float
    seed: int
    wind_type: str = "NTM"  # "NTM", or e.g. "1ETM" (turbine class 1)
    turbulence: str = "B"
    usable_s: float = 600.0


class TurbSimError(RuntimeError):
    pass


@dataclass(frozen=True)
class TurbSimRunner:
    template: Path
    exe: Path = Path(os.environ.get("TIDALSHELL_TURBSIM", str(DEFAULT_EXE)))

    @property
    def available(self) -> bool:
        return self.exe.exists()

    def write(self, case: TurbSimCase, root: str | Path) -> Path:
        f = InputFile(self.template)
        f.set("RandSeed1", int(case.seed)).set("URef", float(case.v_hub))
        f.set("IEC_WindType", f'"{case.wind_type}"').set("IECturbc", f'"{case.turbulence}"')
        f.set("UsableTime", float(case.usable_s)).set("AnalysisTime", float(case.usable_s))
        f.set("WrADTWR", True)  # tower points below the grid (tower aerodynamics need them)
        return f.write(Path(root).resolve() / f"{case.name}.inp")

    def run(self, case: TurbSimCase, root: str | Path, timeout: float = 3600.0) -> FullField:
        inp = self.write(case, root)
        bts = inp.with_suffix(".bts")
        if bts.exists() and bts.stat().st_mtime >= inp.stat().st_mtime:
            return FullField(bts)  # same inputs: reuse the field
        log = inp.with_suffix(".log")
        with log.open("w", encoding="latin-1") as fh:
            proc = subprocess.run([str(self.exe), inp.name], cwd=inp.parent, stdout=fh,
                                  stderr=subprocess.STDOUT, timeout=timeout, check=False)
        if proc.returncode != 0 or not bts.exists():
            tail = "\n".join(log.read_text(encoding="latin-1").splitlines()[-15:])
            raise TurbSimError(f"{inp.name}: TurbSim failed (exit {proc.returncode}):\n{tail}")
        return FullField(bts)
