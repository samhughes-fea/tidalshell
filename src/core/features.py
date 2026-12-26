"""Feature table: which structural member, and which laminate, a mesh element belongs to.

``ShellMesh.feature`` holds one id per element; the id is an index into this table.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from .errors import ParameterError
from .types import FeatureClass, FeatureSpec, JunctionPolicy

PRIORITY = {
    FeatureClass.CORE: 5,
    FeatureClass.SKIN: 10,
    FeatureClass.SPAR_CAP: 20,
    FeatureClass.WEB: 30,
    FeatureClass.STRINGER: 30,
    FeatureClass.RIB: 40,
    FeatureClass.BONDLINE: 50,
}


@dataclass
class FeatureTable:
    """Feature specs in id order, with unique names."""

    specs: list[FeatureSpec] = field(default_factory=list)

    def add(self, name: str, feature_class: FeatureClass, layup: str,
            junction: JunctionPolicy = JunctionPolicy.SHARED) -> FeatureSpec:
        if any(s.name == name for s in self.specs):
            raise ParameterError(f"duplicate feature name {name!r}")
        spec = FeatureSpec(len(self.specs), name, feature_class, layup,
                           PRIORITY[feature_class], junction)
        self.specs.append(spec)
        return spec

    def __getitem__(self, fid: int) -> FeatureSpec:
        return self.specs[fid]

    def by_name(self, name: str) -> FeatureSpec:
        for s in self.specs:
            if s.name == name:
                return s
        raise KeyError(name)

    def __iter__(self) -> Iterator[FeatureSpec]:
        return iter(self.specs)

    def __len__(self) -> int:
        return len(self.specs)
