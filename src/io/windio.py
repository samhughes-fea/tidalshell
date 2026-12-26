"""The parts of a windIO 2 file that are not geometry.

The kernel builds the blade from the file (``geometry.kernel_blade_from_windio``) and plybook
reads its ply angles. What is left for tidalshell is what neither needs:

* **materials** as the file gives them, for solver cards;
* **polars** (cl, cd, cm against alpha in degrees, per Reynolds number) with the relative
  thickness law that picks them along the span;
* **layers** by name, material, web, thickness and fibre angle, for reports of the published
  laminate. Where a layer lies on the section is the kernel's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import ParameterError
from ..core.types import FloatArray


@dataclass(frozen=True)
class Curve:
    """A quantity on a non-dimensional span grid (0 root, 1 tip)."""

    grid: FloatArray
    values: FloatArray

    def __call__(self, s: FloatArray | float) -> FloatArray:
        return np.asarray(np.interp(s, self.grid, self.values))

    @classmethod
    def of(cls, d: Mapping[str, Any]) -> Curve:
        g = np.asarray(d["grid"], dtype=np.float64)
        v = np.asarray(d["values"], dtype=np.float64)
        if g.size != v.size:
            raise ParameterError("grid and values differ in length")
        return cls(g, v)


@dataclass(frozen=True)
class Polar:
    re: float
    alpha_deg: FloatArray
    cl: FloatArray
    cd: FloatArray
    cm: FloatArray


@dataclass(frozen=True)
class Airfoil:
    name: str
    rthick: float
    xy: FloatArray  # the file's coordinates, unit chord, in the file's order
    polars: tuple[Polar, ...]


@dataclass(frozen=True)
class Layer:
    name: str
    material: str
    thickness: Curve
    fiber_deg: Curve
    web: str | None = None


@dataclass(frozen=True)
class Material:
    name: str
    orth: bool
    e: tuple[float, ...]
    g: tuple[float, ...]
    nu: tuple[float, ...]
    rho: float
    xt: tuple[float, ...]
    xc: tuple[float, ...]
    s: tuple[float, ...] | None
    ply_t: float | None
    #: mass and thickness only: the file gives no modulus, and none is invented for it
    non_structural: bool = False


@dataclass(frozen=True)
class WindIOBlade:
    name: str
    hub_radius: float
    ref_z: Curve  # z [m] against the non-dimensional grid
    rthick: Curve
    airfoils: tuple[Airfoil, ...]
    layers: tuple[Layer, ...]  # outer to inner, in file order
    materials: Mapping[str, Material]
    #: the file; the kernel's own reader builds the geometry from it
    source: str

    def s(self, z: FloatArray | float) -> FloatArray:
        return np.asarray(np.interp(z, self.ref_z.values, self.ref_z.grid))


def _tuple(v: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in v) if isinstance(v, list) else (float(v),)


def _polars(airfoil: Mapping[str, Any]) -> tuple[Polar, ...]:
    out = []
    for p in airfoil.get("polars", []):
        for rs in p.get("re_sets", []):
            alpha = np.asarray(rs["cl"]["grid"], float)
            cd, cm = (np.interp(alpha, rs[k]["grid"], rs[k]["values"]) for k in ("cd", "cm"))
            out.append(Polar(float(rs["re"]), alpha, np.asarray(rs["cl"]["values"], float), cd, cm))
    return tuple(out)


def _material(m: Mapping[str, Any]) -> Material:
    structural = "E" in m
    return Material(
        m["name"], bool(m.get("orth", 0)), _tuple(m["E"]) if structural else (0.0,),
        _tuple(m.get("G", 0.0)), _tuple(m.get("nu", 0.3)), float(m["rho"]),
        _tuple(m.get("Xt", 0.0)), _tuple(m.get("Xc", 0.0)),
        _tuple(m["S"]) if m.get("S") is not None else None,
        float(m["ply_t"]) if "ply_t" in m else None, not structural)


def read_windio(path: str | Path) -> WindIOBlade:
    """Read a windIO 2 file. Version 1 files are refused, as the kernel refuses them."""
    import yaml

    path = Path(path).resolve()
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    blade = d["components"]["blade"]
    if "outer_shape" not in blade:
        raise ParameterError(f"{path.name} is not a windIO 2 file (no outer_shape); convert it "
                             "with windIO's v1-to-v2 converter")
    airfoils = tuple(
        Airfoil(a["name"], float(a["rthick"]),
                np.column_stack([a["coordinates"]["x"], a["coordinates"]["y"]]).astype(float),
                _polars(a)) for a in d["airfoils"])
    layers = tuple(
        Layer(L["name"], L["material"], Curve.of(L["thickness"]),
              Curve.of(L["fiber_orientation"]), L.get("web"))
        for L in blade.get("structure", {}).get("layers", ()))
    return WindIOBlade(
        name=str(d.get("name", path.stem)),
        hub_radius=0.5 * float(d["components"].get("hub", {}).get("diameter", 0.0)),
        ref_z=Curve.of(blade["reference_axis"]["z"]),
        rthick=Curve.of(blade["outer_shape"]["rthick"]),
        airfoils=airfoils, layers=layers,
        materials={m["name"]: _material(m) for m in d["materials"]}, source=str(path))
