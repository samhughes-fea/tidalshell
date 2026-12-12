"""A blade segment between two section-record stations, as one IGK loft.

The tip station's idealisation (``station_record.py``) is lofted from the root station's
chord and twist to the tip station's, over the radial distance between them, with the tip
station's profile all along. ``prismatic=True`` keeps the tip section all along, untwisted.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..station_record import SectionRecord, StationModel


@dataclass
class Segment:
    record: SectionRecord
    root: int
    tip: int

    def __post_init__(self):
        self.model: StationModel = self.record.station_model(self.tip)
        self.root_model: StationModel = self.record.station_model(self.root)
        if self.length <= 0.0:
            raise ValueError(f"station {self.tip} is not outboard of station {self.root}")

    @property
    def length(self) -> float:
        return self.model.r - self.root_model.r

    @property
    def tip_chord(self) -> float:
        return self.model.chord

    def laminates(self, materials=None) -> dict:
        return self.record.laminates(self.model, materials)

    def geometry(self, prismatic: bool = False):
        """The segment as an IGK ``BladeGeometry``, z from 0 (root) to :attr:`length`."""
        from implicit_geometry_kernel import Station

        m, r = self.model, self.root_model
        af = self.record.airfoil(self.tip)
        if prismatic:
            sts = [Station(z, m.chord, af, pitch_axis=m.pitch_axis) for z in (0.0, self.length)]
        else:
            sts = [
                Station(0.0, r.chord, af, twist=r.twist_deg, pitch_axis=m.pitch_axis),
                Station(self.length, m.chord, af, twist=m.twist_deg, pitch_axis=m.pitch_axis),
            ]
        return self.record.blade_geometry(m, sts)


def add_segment_arguments(parser) -> None:
    parser.add_argument("--root", type=int, required=True, help="record index of the root")
    parser.add_argument("--tip", type=int, required=True, help="record index of the tip")
