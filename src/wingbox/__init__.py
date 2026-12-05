"""Wing-box domain adapter: a second structure family on the domain-free model.

A tapered, swept, multi-cell box beam (rounded-rectangle section, skin, top and bottom spar
caps, spar webs that may start or end part-way, ribs). It uses only the generic structure,
extraction and meshing layers, which is the test that those layers are not blade-shaped.
"""

from .model import (
    WingBoxDomain,
    WingBoxGeometry,
    WingBoxParams,
    WingBoxWeb,
)

__all__ = ["WingBoxDomain", "WingBoxGeometry", "WingBoxParams", "WingBoxWeb"]
