"""Sidecar JSON: everything downstream tools need to select loads, BCs and results."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..composite.properties import ElementProperties
from ..core.types import AnyArray
from ..mesh.shell import ShellMesh
from ..structure import FeatureTable


def _ids(idx: AnyArray) -> list[int]:
    return [int(i) + 1 for i in idx]


class SidecarWriter:
    """Writes ``model.json`` next to the deck."""

    def write(self, path: str | Path, mesh: ShellMesh, props: ElementProperties,
              table: FeatureTable, topology: Any,
              networks: Sequence[Any], node_mass: AnyArray,
              extra: Mapping[str, Any] | None = None) -> Path:
        areas = mesh.areas()
        normals = mesh.normals()
        stations = []
        zones: list[dict[str, Any]] = []
        if topology is not None:
            for k, nw in enumerate(networks):
                stations.append({
                    "index": k, "z": float(nw.z), "perimeter": nw.perimeter,
                    "zone": topology.zone_index(k),
                    "key_points": [{"kind": kp.kind, "s": kp.s,
                                    "xy": [float(kp.xy[0]), float(kp.xy[1])]}
                                   for kp in nw.keys],
                })
            zones = [{"first_station": zn.first, "last_station": zn.last,
                      "z": [float(networks[zn.first].z), float(networks[zn.last].z)],
                      "branch_counts": {b.name: b.n for b in zn.template.branches}}
                     for zn in topology.zones]
        features = {}
        for spec in table:
            sel = np.nonzero(mesh.feature == spec.id)[0]
            features[spec.name] = {"class": spec.feature_class.value, "layup": spec.layup,
                                   "priority": spec.priority, "element_ids": _ids(sel)}
        doc = {
            "format": "tidalshell-sidecar/1",
            "version": __version__,
            "counts": {"nodes": mesh.n_nodes, "elements": mesh.n_elements,
                       "triangles": int(mesh.is_tri.sum()), "stations": len(networks),
                       "zones": zones},
            "root_node_ids": _ids(mesh.root_nodes),
            "skin_element_ids": _ids(mesh.tags.get("skin_elements", np.zeros(0, int))),
            "stations": stations,
            "features": features,
            "tags": {k: _ids(v) for k, v in mesh.tags.items()},
            "ties": [{"dependent": t.dependent + 1, "independent": _ids(np.asarray(t.independent))}
                     for t in mesh.ties],
            "elements": {
                "area": areas.round(9).tolist(),
                "normal": normals.round(6).tolist(),
                "pid": props.element_pid.tolist(),
                "theta_deg": props.element_theta.round(4).tolist(),
                "thickness": props.element_thickness.round(6).tolist(),
                "station": mesh.station.tolist(),
                "upper": mesh.upper.tolist(),
            },
            "node_mass": node_mass.round(9).tolist(),
            "total_mass": float(node_mass.sum()),
        }
        if extra:
            doc.update(extra)
        p = Path(path)
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p
