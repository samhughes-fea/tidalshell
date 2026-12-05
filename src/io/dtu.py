"""Loader interface for tabular blade definitions (planform and layup CSVs).

The synthetic default blade is used until reference data is supplied. A planform CSV
(columns ``z, chord, twist_deg, thickness_ratio, pitch_axis``; z from the root in metres)
replaces the blade laws; a layup CSV (``layup, material, thickness, angle, n_start,
z_start, z_end, n_end``) replaces/extends the layup table.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from ..core.errors import ParameterError
from ..params import LawSpec, LayupSpec, ModelParams, PlyGroupSpec


class ReferenceBladeLoader(ABC):
    """Applies reference data on top of a parameter set."""

    @abstractmethod
    def apply(self, params: ModelParams) -> ModelParams: ...


class PlanformCsvLoader(ReferenceBladeLoader):
    REQUIRED = ("z", "chord", "twist_deg", "thickness_ratio", "pitch_axis")

    def __init__(self, path: str | Path, kind: str = "pchip") -> None:
        self.path = Path(path)
        self.kind = kind

    def apply(self, params: ModelParams) -> ModelParams:
        with self.path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ParameterError(f"{self.path}: no rows")
        missing = [c for c in self.REQUIRED if c not in rows[0]]
        if missing:
            raise ParameterError(f"{self.path}: missing columns {missing}")
        col = {c: tuple(float(r[c]) for r in rows) for c in self.REQUIRED}
        z = col["z"]
        blade = replace(
            params.blade, span=max(z) - min(z),
            chord=LawSpec(z, col["chord"], self.kind),
            twist_deg=LawSpec(z, col["twist_deg"], self.kind),
            thickness_ratio=LawSpec(z, col["thickness_ratio"], self.kind),
            pitch_axis=LawSpec(z, col["pitch_axis"], self.kind))
        return replace(params, blade=blade)


class LayupCsvLoader(ReferenceBladeLoader):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def apply(self, params: ModelParams) -> ModelParams:
        groups: dict[str, list[PlyGroupSpec]] = defaultdict(list)
        with self.path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                groups[r["layup"]].append(PlyGroupSpec(
                    r["material"], float(r["thickness"]), float(r.get("angle", 0) or 0),
                    int(r.get("n_start", 1) or 1), float(r.get("z_start", 0) or 0),
                    float(r.get("z_end", 1e3) or 1e3),
                    int(r["n_end"]) if r.get("n_end") else None))
        keep = [s for s in params.layups if s.name not in groups]
        new = [LayupSpec(name, tuple(g)) for name, g in groups.items()]
        return replace(params, layups=tuple(keep + new))
