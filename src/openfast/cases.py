"""Case decks from a base OpenFAST deck: operating or parked, with a uniform-wind event.

Only the inputs a case changes are copied (glue ``.fst``, ElastoDyn, ServoDyn, InflowWind,
AeroDyn); every other reference resolves to the base deck (:meth:`InputFile.write`).

* operating: the base deck's controller (e.g. a Bladed-style DLL), initial rotor speed and
  pitch from the steady schedule;
* parked (IEC DLC 6.x): rotor held by the high-speed-shaft brake
  (generator DOF off, zero speed; the drivetrain stays torsionally flexible), blades
  feathered with pitch control off and the pitch actuator's neutral position at the
  feathered pitch, no induction (``Wake_Mod`` = 0), at a rotor azimuth.

Yaw misalignment enters as the wind direction (constant in the wind file). Wind is a
uniform-wind event (:mod:`~tidalshell.openfast.wind`) or a TurbSim full field
(:mod:`~tidalshell.openfast.turbsim`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .deck import InputFile
from .turbsim import FullField
from .wind import UniformWind

#: root moments and out-of-plane deflection of all three blades
BLADE_OUTPUTS = ("RootMxb1", "RootMyb1", "RootMzb1", "RootMxb2", "RootMyb2", "RootMzb2",
                 "RootMxb3", "RootMyb3", "RootMzb3", "OoPDefl1", "OoPDefl2", "OoPDefl3",
                 "IPDefl1", "BldPitch1", "RotSpeed", "Azimuth")


@dataclass(frozen=True)
class Operating:
    rpm: float
    pitch_deg: float


@dataclass(frozen=True)
class Parked:
    azimuth_deg: float = 0.0
    pitch_deg: float = 90.0


@dataclass(frozen=True)
class FastCase:
    name: str
    state: Operating | Parked
    wind: UniformWind | FullField
    t_max: float
    t_start: float = 0.0  # output start (after the settling period)


class CaseBuilder:
    """``blade_damping_pct`` overrides the ElastoDyn blade modal damping (flap 1, 2 and edge
    1, percent of critical), e.g. 1.5 % where a reference model's lower damping makes
    parked extreme-wind simulations unstable."""

    def __init__(self, base_fst: str | Path, blade_damping_pct: float | None = None,
                 aerodyn: dict[str, object] | None = None) -> None:
        self.base = Path(base_fst).resolve()
        self.fst = InputFile(self.base)
        self.blade_damping_pct = blade_damping_pct
        self.aerodyn = dict(aerodyn or {})  # AeroDyn input overrides, e.g. skew model

    def _ref(self, key: str) -> Path:
        return (self.base.parent / self.fst.get(key).strip('"')).resolve()

    def write(self, case: FastCase, root: str | Path) -> Path:
        d = Path(root).resolve() / case.name
        d.mkdir(parents=True, exist_ok=True)

        ed = InputFile(self._ref("EDFile"))
        sd = InputFile(self._ref("ServoFile"))
        ifw = InputFile(self._ref("InflowFile"))
        ad = InputFile(self._ref("AeroFile"))
        st = case.state
        if isinstance(st, Operating):
            ed.set("RotSpeed", st.rpm)
            for k in (1, 2, 3):
                ed.set(f"BlPitch({k})", st.pitch_deg)
        else:
            ed.set("RotSpeed", 0.0).set("GenDOF", False).set("Azimuth", st.azimuth_deg)
            for k in (1, 2, 3):
                ed.set(f"BlPitch({k})", st.pitch_deg)
            sd.set("PCMode", 0).set("VSContrl", 0).set("HSSBrMode", 0)
            for k in (1, 2, 3):
                # the pitch actuator is a stiff spring about PitNeut: with pitch control off
                # it holds the blades there, not at ElastoDyn's initial pitch
                sd.set(f"PitNeut({k})", st.pitch_deg)
            ad.set("Wake_Mod", 0)
        ed.set("NacYaw", 0.0).add_outputs(BLADE_OUTPUTS)
        if self.blade_damping_pct is not None:
            for k in (1, 2, 3):
                bld = InputFile((ed.path.parent / ed.get(f"BldFile({k})").strip('"')).resolve())
                for key in ("BldFlDmp(1)", "BldFlDmp(2)", "BldEdDmp(1)"):
                    bld.set(key, self.blade_damping_pct)
                ed.set(f"BldFile({k})", str(bld.write(d / f"Blade{k}.dat")))
        if isinstance(case.wind, FullField):
            ifw.set("WindType", 3).set("FileName_BTS", str(case.wind.bts.resolve()))
        else:
            wind_file = case.wind.write(d / "wind.wnd", case.name)
            ifw.set("WindType", 2).set("FileName_Uni", str(wind_file))
        for key, value in self.aerodyn.items():
            ad.set(key, value)

        fst = InputFile(self.base)
        fst.set("TMax", case.t_max).set("TStart", case.t_start)
        fst.set("EDFile", str(ed.write(d / "ElastoDyn.dat")))
        fst.set("ServoFile", str(sd.write(d / "ServoDyn.dat")))
        fst.set("InflowFile", str(ifw.write(d / "InflowWind.dat")))
        fst.set("AeroFile", str(ad.write(d / "AeroDyn.dat")))
        return fst.write(d / f"{case.name}.fst")
