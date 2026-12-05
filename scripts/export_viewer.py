"""Export the shell model and its MYSTRAN results for the interactive 3D viewer.

Writes ``<out>/model.json``: nodes, elements and per-element / per-node fields as
base64-encoded little-endian arrays, plus the tables the viewer shows on hover (features,
property ply stacks, zones, mode frequencies). Results come from ``scripts/convergence.py``
(the mesh is rebuilt bit-identically, so node numbers match)::

    python scripts/export_viewer.py --case x1 --out runs/viewer
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from convergence import case_params
from visualize import SERIES, element_kind, feature_colors
from visualize_results import load_results, node_field, spanwise_strain

from tidalshell.app import BladeModel, create_builder
from tidalshell.export.ccx import merge_layers

N_MODES = 6


def b64(a: np.ndarray, dtype: str) -> dict[str, Any]:
    arr = np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "shape": list(arr.shape),
            "data": base64.b64encode(arr.tobytes()).decode("ascii")}


def stack_text(plies: Any) -> str:
    return " / ".join(f"{p.material} {p.thickness * 1e3:.1f} mm @ {p.angle:+.0f}°"
                      for p in merge_layers(plies))


def export(model: BladeModel, st: Any, md: Any) -> dict[str, Any]:
    m = model.mesh
    props = model.properties
    names = {sp.id: sp.name for sp in model.dag.table}
    colors = feature_colors(model)
    meshed = sorted({int(f) for f in np.unique(m.feature)})
    q = model.quality
    quad = ~m.is_tri
    nq = np.zeros(m.n_elements)

    def per_element(v: np.ndarray) -> np.ndarray:
        out = nq.copy()
        out[quad] = v
        return out

    kind = element_kind(model)
    kind_code = {"strip": 0, "transition": 1, "rib": 2}
    # mode shapes: unit max |u| per mode; where the peak sits says global vs local
    ev = md.eigenvectors[1]
    freqs = np.sqrt(np.abs(np.asarray(ev.eigns, dtype=float))) / (2 * np.pi)
    shapes, mode_info = [], []
    tip = np.isclose(m.xyz[:, 2], model.geometry.span)
    for k in range(N_MODES):
        u = node_field(model, ev, k)
        mag = np.linalg.norm(u, axis=1)
        u /= mag.max()
        shapes.append(u)
        i = int(np.argmax(mag))
        ratio = float(mag[tip].mean() / mag[i])
        mode_info.append({"f": float(freqs[k]), "peak_z": float(m.xyz[i, 2]),
                          "tip_over_peak": ratio,
                          "label": "global" if ratio > 0.8 else
                          ("mixed" if ratio > 0.3 else "local panel")})
    strain = {key: spanwise_strain(model, node_field(model, st.displacements[sc]))
              for sc, key in ((1, "Mx"), (2, "My"))}
    topo = model.topology
    stations = m.stations
    return {
        "name": model.params.name,
        "n_nodes": m.n_nodes, "n_elements": m.n_elements,
        "span": model.geometry.span,
        "xyz": b64(m.xyz, "float32"),
        "quads": b64(np.where(m.quads < 0, -1, m.quads), "int32"),
        "feature": b64(m.feature, "uint8"),
        "upper": b64(m.upper, "int8"),
        "kind": b64(np.array([kind_code[str(k)] for k in kind]), "uint8"),
        "station": b64(m.station, "int16"),
        "pid": b64(props.element_pid, "uint16"),
        "thickness_mm": b64(props.element_thickness * 1e3, "float32"),
        "aspect": b64(per_element(q.aspect_ratio), "float32"),
        "warp_deg": b64(per_element(q.warping_deg), "float32"),
        "jacobian": b64(per_element(q.scaled_jacobian), "float32"),
        "strain_Mx": b64(strain["Mx"], "float32"),
        "strain_My": b64(strain["My"], "float32"),
        "modes": b64(np.stack(shapes), "float32"),
        "mode_info": mode_info,
        "features": [{"id": f, "name": names[f], "color": colors[f]} for f in meshed],
        "properties": {str(p.pid): {"feature": p.feature, "plies": len(p.plies),
                                    "thickness_mm": p.thickness * 1e3,
                                    "stack": stack_text(p.plies)}
                       for p in props.properties},
        "zones": [{"start": float(stations[zn.first]), "end": float(stations[zn.last])}
                  for zn in topo.zones],
        "stations": stations.tolist(),
        "moment_Nm": 1.0e4,
        "series": SERIES,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="x1")
    ap.add_argument("--conv", default="runs/convergence")
    ap.add_argument("--out", default="runs/viewer")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = create_builder(workers=4).build(case_params(args.case))
    st, md = load_results(Path(args.conv), args.case)
    data = export(model, st, md)
    path = out / "model.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, {data['n_elements']} elements, "
          f"modes {[round(i['f'], 2) for i in data['mode_info']]} "
          f"{[i['label'] for i in data['mode_info']]}")


if __name__ == "__main__":
    main()
