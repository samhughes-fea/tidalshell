"""The blade both models are built from, and the loads both of them carry.

A blade is a windIO file, named by its path or by its key in the blade catalogue
(``PRIVATE_DATA_DIR``). The kernel lofts it and places its layers
(``kernel_blade_from_windio``); plybook names each layer's material and fibre angle. The
shell takes each element's layers and the beam's sections take each wall segment's, so
the two models share one geometry and one layup.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

GRAVITY = 9.81
#: Peak line load, N/m (forces) or N m/m (torque); it grows linearly from zero at the root.
LINE_LOAD = 1e3
#: Static cases in the kernel's blade frame B (X flapwise to the suction side, Y edgewise to the
#: trailing edge, Z root to tip): self weight along X and Y, line loads ``LINE_LOAD z / L``
#: through the reference axis along X and Y, and a line torque of the same shape about Z.
GRAVITY_CASES: dict[str, int] = {"gX": 0, "gY": 1}
LINE_CASES: dict[str, int] = {"qX": 0, "qY": 1, "mZ": 5}
CASES: tuple[str, ...] = (*GRAVITY_CASES, *LINE_CASES)
#: The component of the section's motion each case is judged by.
RESPONSE: dict[str, int] = {"gX": 0, "gY": 1, "qX": 0, "qY": 1, "mZ": 5}


def windio_file(blade: str | Path) -> tuple[str, Path]:
    """``(name, path)`` of ``blade``: a windIO file, or a catalogue key.

    A key takes the first windIO file its catalogue entry lists; pass the path for another.
    """
    path = Path(blade).expanduser()
    if path.is_file():
        return path.stem, path.resolve()
    import yaml

    from tidalshell.io.private_data import private_data_root

    root = private_data_root()
    if root is None:
        raise FileNotFoundError(
            f"{blade} is not a file, and PRIVATE_DATA_DIR names no blade catalogue")
    data = yaml.safe_load((root / "catalogue.yaml").read_text(encoding="utf-8")) or {}
    entry = (data.get("blades") or data).get(str(blade))
    if entry is None:
        raise KeyError(f"{blade} is neither a windIO file nor a key of the blade catalogue")
    for item in entry.get("inputs") or ():
        if item.get("format") == "windio":
            return str(blade), (root / str(entry["folder"]) / str(item["file"])).resolve()
    raise ValueError(f"the catalogue lists no windIO file for {blade}")


@dataclass(frozen=True)
class Blade:
    """One windIO blade: the kernel's geometry with the file's layers, and their ply book."""

    name: str
    path: Path

    @classmethod
    def find(cls, blade: str | Path) -> Blade:
        return cls(*windio_file(blade))

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    @cached_property
    def geometry(self) -> Any:
        from tidalshell.geometry.blade import kernel_blade_from_windio

        return kernel_blade_from_windio(self.path)

    @property
    def layers(self) -> Any:
        return self.geometry.blade_layers

    @property
    def length(self) -> float:
        return float(self.geometry.stations[-1].z)

    @cached_property
    def book(self) -> Any:
        return self.layers.book()

    def axis(self, z: Any) -> np.ndarray:
        """The reference (pitch) axis at ``z``, ``(n, 2)`` in the kernel's ``(x, y)``."""
        return np.array([self.geometry.interpolate(float(v))[3][:2] for v in np.atleast_1d(z)],
                        dtype=float)

    def layers_for(self) -> Callable[[Any], Any]:
        """``layers_for(cut)`` of ``blade_beam_job``: the layers on each segment of a cut."""
        return self.layers.segment_layers(self.geometry)


def line_load(case: str, z: Any, length: float) -> np.ndarray:
    """Load per length of ``case`` at ``z``: ``(n, 6)`` forces and moments in B."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    q = np.zeros((z.size, 6))
    q[:, LINE_CASES[case]] = LINE_LOAD * z / length
    return q
