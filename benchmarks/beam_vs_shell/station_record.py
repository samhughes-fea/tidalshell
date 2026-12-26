"""Blade stations from a section record, idealised for the beam-against-shell studies.

The studies take their blade at run time: nothing here names a blade or holds its data.
The caller passes a **section record**, a JSON file of a blade's stations as PreComp sees
them (a reference database can hold one), and names the two materials the idealisation
needs a role for: the sandwich **core** and the spar-cap **cap** material. The record is::

    {"materials": {name: {"E1", "E2", "G12", "nu12", "rho"}, ...},
     "stations": [{"index", "r", "chord", "twist_deg", "pitch_axis",
                   "profile": {"x", "y_upper", "y_lower"},     # chord units, LE to TE
                   "upper": {"laminae": [sector, ...]},        # sector: [[material, t, angle], ...]
                   "webs": {"loc": [...], "laminae": [sector, ...]}}, ...]}

with each sector listed outside first. implicit-geometry-kernel builds a station with one
skin thickness per section, so every model compared runs on this idealisation:

- **Skin:** the first upper-surface sector that holds the core, all round. A station with
  no core sector is monolithic: its first upper sector, no caps and no webs.
- **Spar caps:** the cap-material plies of the first upper sector that holds them, inside
  the skin between the webs.
- **Webs:** the first web sector at the station's two web positions (positions at or
  past 99 % of the chord are trailing-edge webs and are left out).
- A trailing-edge gap under 1.5 % of the chord is closed over the last 10 % of the chord.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NU23 = 0.3  # transversely isotropic plies, as laminate-constitutive-model takes them
TE_CLOSE = 0.015  # trailing-edge gaps below this fraction of the chord are closed
TE_WEB = 0.99  # web positions at or past this chord fraction are trailing-edge webs
REPO_ROOT = Path(__file__).resolve().parents[2]


def output_dir(path: str | Path) -> Path:
    """``path``, created; refused inside this repository, which keeps no blade results."""
    out = Path(path).resolve()
    if out == REPO_ROOT or REPO_ROOT in out.parents:
        raise ValueError(
            f"{out} is inside the repository: results of a real blade stay private, "
            "so write them to a directory outside it"
        )
    out.mkdir(parents=True, exist_ok=True)
    return out


@dataclass
class StationModel:
    index: int
    name: str
    r: float
    chord: float
    twist_deg: float
    pitch_axis: float
    layout: str
    web_positions: tuple[float, ...]
    laminae: dict[str, list[tuple[str, float]]]  # kind -> (material, thickness), inside out

    @property
    def thickness(self) -> dict[str, float]:
        return {k: sum(t for _, t in v) for k, v in self.laminae.items()}


def _inside_out(sector) -> list[tuple[str, float]]:
    return [(m, float(t)) for m, t, _ in reversed(sector) if t > 1e-4]


def _holds(sector, material: str) -> bool:
    return any(m == material and t > 1e-3 for m, t, _ in sector)


class SectionRecord:
    """A section record (see the module docstring) with its core and cap materials named."""

    def __init__(self, data: dict[str, Any], *, core: str, cap: str):
        missing = {core, cap} - set(data["materials"])
        if missing:
            raise KeyError(f"materials not in the record: {sorted(missing)}")
        self.data, self.core, self.cap = data, core, cap

    @classmethod
    def from_file(cls, path: str | Path, *, core: str, cap: str) -> SectionRecord:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), core=core, cap=cap)

    @property
    def materials(self) -> dict[str, dict[str, float]]:
        return self.data["materials"]

    def station(self, index: int) -> dict[str, Any]:
        try:
            return next(s for s in self.data["stations"] if s["index"] == index)
        except StopIteration:
            raise KeyError(f"no station {index} in the record") from None

    def _sector(self, st, material: str):
        for lam in st["upper"]["laminae"]:
            if _holds(lam, material):
                return lam
        raise KeyError(f"station {st['index']}: no {material} sector on the upper surface")

    def station_model(self, index: int) -> StationModel:
        st = self.station(index)
        common = dict(
            index=index,
            name=f"station {index}",
            r=float(st.get("r", 0.0)),
            chord=float(st["chord"]),
            twist_deg=float(st.get("twist_deg", 0.0)),
            pitch_axis=float(st["pitch_axis"]),
        )
        if not any(_holds(lam, self.core) for lam in st["upper"]["laminae"]):
            skin = st["upper"]["laminae"][0]
            return StationModel(
                **common, layout="0A-LC-0R", web_positions=(), laminae={"skin": _inside_out(skin)}
            )
        skin = self._sector(st, self.core)
        cap = [p for p in self._sector(st, self.cap) if p[0] == self.cap]
        webs = tuple(float(x) for x in st["webs"]["loc"] if x < TE_WEB)
        if len(webs) != 2:
            raise ValueError(f"station {index}: the idealisation needs two webs, not {len(webs)}")
        return StationModel(
            **common,
            layout="2D-F-LC-0R",
            web_positions=webs,
            laminae={
                "skin": _inside_out(skin),
                "cap": _inside_out(cap),
                "web": _inside_out(st["webs"]["laminae"][0]),
            },
        )

    def airfoil_points(self, index: int) -> np.ndarray:
        """Closed profile (chord units), upper surface from the trailing edge, then lower."""
        p = self.station(index)["profile"]
        x = np.array(p["x"], float)
        yu, yl = np.array(p["y_upper"], float), np.array(p["y_lower"], float)
        gap = yu[-1] - yl[-1]
        if 0.0 < abs(gap) < TE_CLOSE:
            ramp = np.clip((x - 0.9) / (x[-1] - 0.9), 0.0, 1.0)
            yu, yl = yu - 0.5 * gap * ramp, yl + 0.5 * gap * ramp
        upper = np.column_stack([x[::-1], yu[::-1]])
        return np.vstack([upper, np.column_stack([x[1:], yl[1:]])])

    def airfoil(self, index: int):
        from implicit_geometry_kernel import Airfoil

        return Airfoil(self.airfoil_points(index), f"station {index}")

    def blade_geometry(self, model: StationModel, stations):
        """An IGK ``BladeGeometry`` of ``stations`` with ``model``'s walls."""
        from implicit_geometry_kernel import BladeGeometry

        t = model.thickness
        kw = {"web_positions": model.web_positions} if model.web_positions else {}
        return BladeGeometry(
            stations,
            model.layout,
            t["skin"],
            t.get("cap", 0.0),
            t.get("web", 0.0),
            pitch_axis=model.pitch_axis,
            trailing_edge="pinch",
            **kw,
        )

    def geometry(self, index: int, length: float = 1.0):
        """A prismatic IGK ``BladeGeometry`` of the station, ``length`` long (z from 0)."""
        from implicit_geometry_kernel import Station

        m = self.station_model(index)
        af = self.airfoil(index)
        sts = [Station(z, m.chord, af, pitch_axis=m.pitch_axis) for z in (0.0, length)]
        return self.blade_geometry(m, sts)

    def ply_materials(self) -> dict[str, Any]:
        """laminate-constitutive-model ``MaterialCard`` per material (``nu23 = 0.3``), without
        strengths."""
        from laminate_constitutive_model.laminate_materials import MaterialCard
        from laminate_constitutive_model.laminate_materials_3d import ElasticProperties3D

        return {
            name: MaterialCard(
                name,
                ElasticProperties3D.from_ply_constants(
                    p["E1"], p["E2"], p["nu12"], p["G12"], p["G12"], p["E2"] / (2.0 * (1.0 + NU23))
                ),
                None,
                density=p["rho"],
            )
            for name, p in self.materials.items()
        }

    def laminates(self, model: StationModel, materials=None) -> dict[str, Any]:
        """anisotropic-section-model ``WallLaminate`` per wall kind (``materials`` by name
        replaces :meth:`ply_materials`)."""
        from anisotropic_section_model.thin_walled import WallLaminate
        from laminate_constitutive_model.laminate_mechanics import Ply

        mats = materials or self.ply_materials()
        return {
            k: WallLaminate([Ply(mats[m], t, 0.0) for m, t in v]) for k, v in model.laminae.items()
        }

    def shell_laminates(self, model: StationModel) -> dict[str, Any]:
        """shell-fem laminates per wall kind, inside first (the bottom face of an
        outward-normal shell)."""
        from laminate_constitutive_model import Laminate, Ply
        from laminate_constitutive_model.laminate_materials import MaterialCard
        from laminate_constitutive_model.laminate_materials_3d import (
            ElasticProperties3D,
            StrengthProperties3D,
        )

        big = 1e12  # strengths are not used
        cards = {
            n: MaterialCard(
                n,
                ElasticProperties3D.transversely_isotropic(
                    p["E1"], p["E2"], p["nu12"], p["G12"], NU23
                ),
                StrengthProperties3D(big, big, big, big, big),
                density=p["rho"],
            )
            for n, p in self.materials.items()
        }
        return {
            k: Laminate([Ply(cards[n], t, 0.0) for n, t in v]) for k, v in model.laminae.items()
        }


def add_record_arguments(parser) -> None:
    """The arguments every study takes to find and read its section record."""
    parser.add_argument("--record", required=True, help="section record JSON (see station_record)")
    parser.add_argument("--core", required=True, help="the record's sandwich core material")
    parser.add_argument("--cap", required=True, help="the record's spar-cap material")
    parser.add_argument("--out", required=True, help="output directory, outside this repository")


def record_from_args(args) -> SectionRecord:
    return SectionRecord.from_file(args.record, core=args.core, cap=args.cap)
