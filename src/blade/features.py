"""The feature table of a parametric blade."""

from __future__ import annotations

from ..core.errors import ParameterError
from ..core.features import FeatureTable
from ..core.types import FeatureClass, JunctionPolicy
from ..params import StructureParams


def blade_features(structure: StructureParams, span: float) -> FeatureTable:
    """One entry per member: skin, caps, webs, stringers, ribs, bonds, core.

    The kernel places the members; this only names them, gives each its laminate, and
    refuses parameters that place a member outside the blade.
    """
    table = FeatureTable()
    table.add("skin", FeatureClass.SKIN, structure.skin_layup)
    for cap in structure.caps:
        if cap.side not in ("suction", "pressure"):
            raise ParameterError(f"cap {cap.name}: side must be suction|pressure")
        table.add(cap.name, FeatureClass.SPAR_CAP, cap.layup)
    for web in structure.webs:
        if not 0.0 <= web.z_start < (span if web.z_end is None else web.z_end) <= span:
            raise ParameterError(f"web {web.name}: need 0 <= z_start < z_end <= span")
        table.add(web.name, FeatureClass.WEB, web.layup, JunctionPolicy(web.junction))
    for stringer in structure.stringers:
        table.add(stringer.name, FeatureClass.STRINGER, stringer.layup)
    for rib in structure.ribs:
        if not 0.0 <= rib.z <= span:
            raise ParameterError(f"rib {rib.name} at z={rib.z} is outside the span")
        table.add(rib.name, FeatureClass.RIB, rib.layup)
    if structure.bond.enabled:
        table.add("te_bond", FeatureClass.BONDLINE, structure.bond.layup)
        for web in structure.webs:
            table.add(f"{web.name}_bond", FeatureClass.BONDLINE, structure.bond.layup)
    if structure.core.enabled:
        table.add("core", FeatureClass.CORE, structure.core.material)
    return table
