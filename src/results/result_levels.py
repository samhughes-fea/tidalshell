"""Sidecar archive of Gauss, ply, element, nodal and total result levels.

Schema ``tidalshell/result-levels@1`` is one compressed ``.npz`` plus a small
JSON index. The index carries units, frame, solver, mesh id, and the suite
commits from the matrix-run header. Every array row has a locator: span
station, region (cap, skin, web, rib or tip_closure, from the kernel mesh),
element id, Gauss index, ply index and through-thickness position.

This archive is the data behind the limit-state reports. The report writer
still reads dump tracks. The Solve quality and detail section cites this
file and the locator each table was drawn from. A beam sidecar maps 1d-fem
secondary and tertiary containers into the same five groups. The consistency
ladder on that sidecar is a reported block, not a gate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "tidalshell/result-levels@1"
GROUPS = ("gauss", "ply", "element", "nodal", "total")
LOCATOR_FIELDS = (
    "station_m",
    "region",
    "element_id",
    "gauss_index",
    "ply_index",
    "through_thickness_m",
)
UNITS = {
    "length": "m",
    "force": "N",
    "moment": "N.m",
    "stress": "Pa",
    "energy": "J",
    "angle": "rad",
    "strain": "1",
}
FRAME = {
    "strains_resultants": "element local shell axes",
    "displacements_reactions": "global",
    "ply_stress_global": "global",
    "ply_stress_material": "material",
    "totals": "global about the origin",
}
_REGION_CAP = "cap"
_REGION_SKIN = "skin"
_REGION_WEB = "web"
_REGION_BEAM = "beam"
_MISSING_INT = np.int64(-1)
_TEXT = "U64"
BEAM_SOLVER = "1d-fem"
BEAM_FRAME = {
    "strains_resultants": "beam local generalised strain and section resultants",
    "displacements_reactions": "global",
    "totals": "global about the origin",
}


@dataclass(frozen=True)
class Locator:
    """Where one stored value sits on the blade.

    Inapplicable indexes are ``-1``. An inapplicable through-thickness
    position is NaN.
    """

    station_m: float
    region: str
    element_id: int
    gauss_index: int = -1
    ply_index: int = -1
    through_thickness_m: float = float("nan")

    def __post_init__(self) -> None:
        if not isinstance(self.region, str):
            raise ValueError("region must be a string")
        if not isinstance(self.element_id, int) or isinstance(self.element_id, bool):
            raise ValueError("element id must be an int")
        if not isinstance(self.gauss_index, int) or isinstance(self.gauss_index, bool):
            raise ValueError("Gauss index must be an int")
        if not isinstance(self.ply_index, int) or isinstance(self.ply_index, bool):
            raise ValueError("ply index must be an int")


@dataclass
class ResultLevelsArchive:
    """One solved case at the five result levels."""

    index: dict[str, Any]
    arrays: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        if self.index.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}")
        groups = tuple(self.index.get("groups") or ())
        if groups != GROUPS:
            raise ValueError("an archive needs the five result-level groups")

    def dump(self, path: str | Path) -> Path:
        """Write the JSON index and a sibling compressed ``.npz``."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        npz = dest.with_suffix(".npz")
        np.savez_compressed(npz, **self.arrays)
        index = dict(self.index)
        index["schema"] = SCHEMA
        index["npz"] = npz.name
        dest.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        self.index = index
        return dest

    def size_bytes(self, path: str | Path) -> int:
        """JSON index plus compressed ``.npz``, in bytes."""
        dest = Path(path)
        npz = dest.parent / str(self.index.get("npz", dest.with_suffix(".npz").name))
        return dest.stat().st_size + npz.stat().st_size

    @staticmethod
    def load(path: str | Path) -> ResultLevelsArchive:
        dest = Path(path)
        raw = json.loads(dest.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("a result-levels index is a JSON object")
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}")
        npz_name = raw.get("npz", dest.with_suffix(".npz").name)
        if not isinstance(npz_name, str) or not npz_name:
            raise ValueError("the index must name the npz file")
        npz = dest.parent / npz_name
        with np.load(npz, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        _validate(raw, arrays)
        return ResultLevelsArchive(raw, arrays)


def region_of(*, partition: str, layers: Sequence[str] = (), surface: str = "") -> str:
    """Cap, skin or web from the kernel partition and layers.

    Ribs and the tip closure keep those names. They are not a wall region, and
    the surface says which they are: the kernel gives the tip closure the
    partition name of the skin.
    """
    part = partition.lower()
    surf = surface.lower()
    stacked = " ".join(layers).lower()
    if surf == "rib" or part.startswith("rib"):
        return "rib"
    if surf == "tip_closure" or "tip_closure" in part:
        return "tip_closure"
    if surf == "web" or "web" in part:
        return _REGION_WEB
    if "spar_cap" in part or part.startswith("cap") or "spar_cap" in stacked:
        return _REGION_CAP
    if surf == "skin" or part.startswith("skin"):
        return _REGION_SKIN
    return surf or partition or _REGION_SKIN


def locators_from_kernel(
        part: Any, source_elements: Sequence[Sequence[int]] | None = None,
) -> dict[int, tuple[float, str]]:
    """Shell-fem element id to (station, region) from a kernel partitioned mesh."""
    nodes = np.asarray(part.nodes, dtype=float)
    stations = np.asarray(getattr(part, "stations", ()), dtype=float)
    owner = tuple(getattr(part, "owner", ()))
    elements = tuple(part.elements)
    partitions = tuple(part.partition)
    layers = tuple(part.layers)
    surfaces = tuple(part.surface)
    mapping: dict[int, tuple[float, str]] = {}
    for index, connectivity in enumerate(elements):
        centroid = float(np.mean(nodes[list(connectivity), 2]))
        if owner:
            station = float(owner[index])
        elif stations.size:
            station = float(stations[int(np.argmin(np.abs(stations - centroid)))])
        else:
            station = centroid
        region = region_of(
            partition=str(partitions[index]), layers=tuple(str(x) for x in layers[index]),
            surface=str(surfaces[index]))
        ids = source_elements[index] if source_elements is not None else (index + 1,)
        for eid in ids:
            mapping[int(eid)] = (station, region)
    return mapping


def from_extractor(
        extractor: Any, *,
        locators: Mapping[int, tuple[float, str]] | None = None,
        span_axis: int = 2,
        solver: str = "shell-fem",
        mesh_id: str = "",
        suite_commits: Mapping[str, str] | None = None,
        include_plies: bool = True,
) -> ResultLevelsArchive:
    """Build an archive from a shell-fem ``ResultsExtractor``.

    All five groups are present. ``include_plies`` False leaves the ply group
    empty: on a full-blade mesh the ply level is the large one.
    """
    gauss = extractor.gauss_points()
    elements = extractor.elements()
    nodes = extractor.nodes()
    totals = extractor.totals()
    plies = extractor.ply_points() if include_plies else None
    found = dict(locators) if locators else {}
    _fill_from_gauss(found, gauss, span_axis)
    arrays: dict[str, np.ndarray] = {}
    arrays.update(_gauss_arrays(gauss, found, span_axis))
    arrays.update(_ply_arrays(plies, found, span_axis))
    arrays.update(_element_arrays(elements, found, span_axis))
    arrays.update(_nodal_arrays(nodes, span_axis))
    arrays.update(_total_arrays(totals))
    mesh = getattr(extractor, "mesh", None)
    identity = mesh_id or _mesh_id(mesh)
    commits = {str(name): str(sha) for name, sha in (suite_commits or {}).items()}
    index: dict[str, Any] = {
        "schema": SCHEMA,
        "units": dict(UNITS),
        "frame": dict(FRAME),
        "solver": solver,
        "mesh_id": identity,
        "suite_commits": commits,
        "groups": list(GROUPS),
        "locator": list(LOCATOR_FIELDS),
        "counts": {name: _count(arrays, name) for name in GROUPS},
        "totals": _totals_meta(totals),
    }
    return ResultLevelsArchive(index, arrays)


def from_beam(
        runner: Any, *,
        coordinates: np.ndarray,
        element_dictionary: Mapping[str, Any],
        returned: Any = None,
        span_axis: int = 0,
        mesh_id: str = "",
        suite_commits: Mapping[str, str] | None = None,
) -> ResultLevelsArchive:
    """Map 1d-fem secondary and tertiary containers into the five groups.

    Prefers a ``StaticResult`` from 1d-fem #71 when ``returned`` is one.
    Otherwise reads the containers the origin/main runner already holds
    after ``run()``. Gauss xyz is reconstructed from xi when the pin has
    not filled ``gauss_coords``. Ply stays empty.
    """
    from .consistency import evaluate_ladder

    secondary, tertiary, primary, displacements, totals, pin71 = _beam_containers(
        runner, returned)
    gauss = getattr(secondary, "gaussian_results", None)
    nodal = getattr(secondary, "nodal_results", None)
    coords = np.asarray(coordinates, dtype=float)
    connectivity = np.asarray(element_dictionary["connectivity"], dtype=int)
    formulation = getattr(runner, "formulation_cache", None)
    objects = list(getattr(formulation, "element_objects", ()) or ())
    arrays: dict[str, np.ndarray] = {}
    arrays.update(_beam_gauss_arrays(
        gauss, objects, coords, connectivity, span_axis))
    arrays.update(_ply_arrays(None, {}, span_axis))
    arrays.update(_beam_element_arrays(tertiary, objects, coords, connectivity, span_axis))
    arrays.update(_beam_nodal_arrays(
        nodal, tertiary, coords, displacements, span_axis, runner=runner, primary=primary))
    force = _beam_vector(runner, primary, "F_global")
    reaction = _beam_vector(runner, primary, "R_global")
    energy = _element_energy(tertiary)
    integrated, recovered = _beam_quadrature(objects, gauss, nodal, connectivity)
    work = _half_work(displacements, force, totals)
    residual = _equilibrium_residual(runner, primary, totals)
    arrays.update(_beam_total_arrays(energy, work, residual, force, reaction, coords))
    applied_res, reaction_res = _beam_resultants(force, reaction, coords)
    ladder = evaluate_ladder(
        gauss_integrated=integrated, element_energy=energy,
        strain_energy=float(np.sum(energy)) if energy.size else None,
        half_work=work, applied=applied_res, reaction=reaction_res,
        gauss_field=arrays.get("gauss_energy_density"),
        recovered_gauss=recovered, pin_includes_pr71=pin71)
    commits = {str(name): str(sha) for name, sha in (suite_commits or {}).items()}
    identity = mesh_id or _mesh_id(_BeamMesh(coords, int(connectivity.shape[0])))
    index: dict[str, Any] = {
        "schema": SCHEMA,
        "units": dict(UNITS),
        "frame": dict(BEAM_FRAME),
        "solver": BEAM_SOLVER,
        "mesh_id": identity,
        "suite_commits": commits,
        "groups": list(GROUPS),
        "locator": list(LOCATOR_FIELDS),
        "counts": {name: _count(arrays, name) for name in GROUPS},
        "consistency": ladder,
        "pin_gap": None if pin71 else {
            "onedfem": "origin/main does not include 1d-fem #71",
            "used": "runner secondary and tertiary containers after run()",
        },
    }
    return ResultLevelsArchive(index, arrays)


def estimate_archive_bytes(
        sample: ResultLevelsArchive, *,
        n_gauss: int, n_ply: int, n_element: int, n_nodal: int,
        on_disk: int | None = None,
) -> dict[str, int]:
    """Scale a measured tiny archive to another mesh size.

    Totals stay one record. Values are bytes. ``all`` applies the sample's
    on-disk compression ratio when ``on_disk`` is given.
    """
    sample_counts = sample.index.get("counts", {})
    if not isinstance(sample_counts, dict):
        raise ValueError("the sample archive has no counts")
    payload = sum(int(np.asarray(values).nbytes) for values in sample.arrays.values())
    json_allowance = 2048
    ratio = (on_disk / max(payload, 1)) if on_disk else 1.0
    scaled = 0
    out: dict[str, int] = {}
    for name, target in (
            ("gauss", n_gauss), ("ply", n_ply), ("element", n_element),
            ("nodal", n_nodal), ("total", 1),
    ):
        have = int(sample_counts.get(name, 0) or 0)
        group_bytes = _group_nbytes(sample.arrays, name)
        if have <= 0:
            out[name] = 0
            continue
        out[name] = round(group_bytes * (target / have))
        scaled += out[name]
    out["all_uncompressed"] = scaled
    out["all"] = round(scaled * ratio) + json_allowance
    return out


def _validate(index: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    groups = index.get("groups")
    if tuple(groups or ()) != GROUPS:
        raise ValueError("an archive needs the five result-level groups")
    for group in GROUPS:
        for field in LOCATOR_FIELDS:
            key = f"{group}_{field}"
            if key not in arrays:
                raise ValueError(f"missing locator array {key}")


def _count(arrays: Mapping[str, np.ndarray], group: str) -> int:
    values = arrays.get(f"{group}_element_id")
    if values is None:
        return 0
    return int(np.asarray(values).shape[0])


def _group_nbytes(arrays: Mapping[str, np.ndarray], group: str) -> int:
    prefix = f"{group}_"
    return sum(int(np.asarray(values).nbytes)
               for name, values in arrays.items() if name.startswith(prefix))


def _fill_from_gauss(
        locators: dict[int, tuple[float, str]], gauss: Any, span_axis: int,
) -> None:
    xyz = np.asarray(gauss.xyz, dtype=float)
    eids = np.asarray(gauss.element_ids, dtype=np.int64)
    buckets: dict[int, list[np.ndarray]] = {}
    for eid, point in zip(eids, xyz, strict=True):
        key = int(eid)
        if key in locators:
            continue
        buckets.setdefault(key, []).append(point)
    for eid, points in buckets.items():
        mean = np.mean(np.stack(points), axis=0)
        locators[eid] = (float(mean[int(span_axis)]), _REGION_SKIN)


def _lookup(
        eid: int, xyz: np.ndarray, locators: Mapping[int, tuple[float, str]],
        span_axis: int, default_region: str,
) -> tuple[float, str]:
    found = locators.get(int(eid))
    if found is not None:
        return found
    if xyz.size > int(span_axis):
        return float(xyz[int(span_axis)]), default_region
    return float("nan"), default_region


def _locator_columns(
        group: str, n: int, *,
        station: np.ndarray, region: np.ndarray, element_id: np.ndarray,
        gauss_index: np.ndarray, ply_index: np.ndarray, through: np.ndarray,
) -> dict[str, np.ndarray]:
    if n == 0:
        station = np.zeros(0, dtype=float)
        region = np.zeros(0, dtype=_TEXT)
        element_id = np.zeros(0, dtype=np.int64)
        gauss_index = np.zeros(0, dtype=np.int64)
        ply_index = np.zeros(0, dtype=np.int64)
        through = np.zeros(0, dtype=float)
    return {
        f"{group}_station_m": np.asarray(station, dtype=float),
        f"{group}_region": np.asarray(region, dtype=_TEXT),
        f"{group}_element_id": np.asarray(element_id, dtype=np.int64),
        f"{group}_gauss_index": np.asarray(gauss_index, dtype=np.int64),
        f"{group}_ply_index": np.asarray(ply_index, dtype=np.int64),
        f"{group}_through_thickness_m": np.asarray(through, dtype=float),
    }


def _rows_from_ids(
        eids: np.ndarray, xyz: np.ndarray, locators: Mapping[int, tuple[float, str]],
        span_axis: int, default_region: str,
) -> tuple[np.ndarray, np.ndarray]:
    stations = np.empty(len(eids), dtype=float)
    regions = np.empty(len(eids), dtype=_TEXT)
    for i, (eid, point) in enumerate(zip(eids, xyz, strict=True)):
        station, region = _lookup(int(eid), np.asarray(point, dtype=float), locators,
                                  span_axis, default_region)
        stations[i] = station
        regions[i] = region
    return stations, regions


def _gauss_arrays(
        gauss: Any, locators: Mapping[int, tuple[float, str]], span_axis: int,
) -> dict[str, np.ndarray]:
    eids = np.asarray(gauss.element_ids, dtype=np.int64)
    xyz = np.asarray(gauss.xyz, dtype=float)
    n = int(eids.shape[0])
    stations, regions = _rows_from_ids(eids, xyz, locators, span_axis, _REGION_SKIN)
    arrays = _locator_columns(
        "gauss", n, station=stations, region=regions, element_id=eids,
        gauss_index=np.asarray(gauss.point_index, dtype=np.int64),
        ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    arrays.update({
        "gauss_xyz": xyz,
        "gauss_natural": np.asarray(gauss.natural, dtype=float),
        "gauss_weight": np.asarray(gauss.weight, dtype=float),
        "gauss_eps0": np.asarray(gauss.eps0, dtype=float),
        "gauss_kappa": np.asarray(gauss.kappa, dtype=float),
        "gauss_gamma0": np.asarray(gauss.gamma0, dtype=float),
        "gauss_N": np.asarray(gauss.N, dtype=float),
        "gauss_M": np.asarray(gauss.M, dtype=float),
        "gauss_Q": np.asarray(gauss.Q, dtype=float),
    })
    return arrays


def _ply_arrays(
        plies: Any | None, locators: Mapping[int, tuple[float, str]], span_axis: int,
) -> dict[str, np.ndarray]:
    if plies is None:
        n = 0
        eids = np.zeros(0, dtype=np.int64)
        xyz = np.zeros((0, 3), dtype=float)
        z = np.zeros(0, dtype=float)
        empty2 = np.zeros((0, 2), dtype=float)
        empty3 = np.zeros((0, 3), dtype=float)
        gauss_index = np.zeros(0, dtype=np.int64)
        ply_index = np.zeros(0, dtype=np.int64)
        stress_g = empty3
        stress_m = empty3
        shear_g = empty2
        shear_m = empty2
        failure = np.zeros(0, dtype=float)
        mode = np.zeros(0, dtype=_TEXT)
    else:
        eids = np.asarray(plies.element_ids, dtype=np.int64)
        xyz = np.asarray(plies.xyz, dtype=float)
        z = np.asarray(plies.z, dtype=float)
        gauss_index = np.asarray(plies.point_index, dtype=np.int64)
        ply_index = np.asarray(plies.ply_index, dtype=np.int64)
        stress_g = np.asarray(plies.stress_global, dtype=float)
        stress_m = np.asarray(plies.stress_material, dtype=float)
        shear_g = np.asarray(plies.shear_global, dtype=float)
        shear_m = np.asarray(plies.shear_material, dtype=float)
        failure = np.asarray(plies.failure_index, dtype=float)
        mode = np.asarray(plies.failure_mode, dtype=_TEXT)
        n = int(eids.shape[0])
    stations, regions = _rows_from_ids(eids, xyz, locators, span_axis, _REGION_SKIN) if n else (
        np.zeros(0, dtype=float), np.zeros(0, dtype=_TEXT))
    arrays = _locator_columns(
        "ply", n, station=stations, region=regions, element_id=eids,
        gauss_index=gauss_index, ply_index=ply_index, through=z,
    )
    arrays.update({
        "ply_xyz": xyz,
        "ply_stress_global": stress_g,
        "ply_stress_material": stress_m,
        "ply_shear_global": shear_g,
        "ply_shear_material": shear_m,
        "ply_failure_index": failure,
        "ply_failure_mode": mode,
    })
    return arrays


def _element_arrays(
        elements: Any, locators: Mapping[int, tuple[float, str]], span_axis: int,
) -> dict[str, np.ndarray]:
    eids = np.asarray(elements.element_ids, dtype=np.int64)
    centroid = np.asarray(elements.centroid, dtype=float)
    n = int(eids.shape[0])
    stations, regions = _rows_from_ids(eids, centroid, locators, span_axis, _REGION_SKIN)
    arrays = _locator_columns(
        "element", n, station=stations, region=regions, element_id=eids,
        gauss_index=np.full(n, _MISSING_INT, dtype=np.int64),
        ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    arrays.update({
        "element_centroid": centroid,
        "element_area": np.asarray(elements.area, dtype=float),
        "element_N": np.asarray(elements.N, dtype=float),
        "element_M": np.asarray(elements.M, dtype=float),
        "element_Q": np.asarray(elements.Q, dtype=float),
        "element_energy_membrane": np.asarray(elements.energy_membrane, dtype=float),
        "element_energy_bending": np.asarray(elements.energy_bending, dtype=float),
        "element_energy_coupling": np.asarray(elements.energy_coupling, dtype=float),
        "element_energy_enrichment": np.asarray(
            elements.energy_enrichment, dtype=float),
        "element_energy_shear": np.asarray(elements.energy_shear, dtype=float),
        "element_energy_drilling": np.asarray(elements.energy_drilling, dtype=float),
        "element_energy_total": np.asarray(elements.energy_total, dtype=float),
        "element_max_failure_index": np.asarray(
            elements.max_failure_index, dtype=float),
        "element_critical_ply": np.asarray(elements.critical_ply, dtype=np.int64),
    })
    return arrays


def _nodal_arrays(nodes: Any, span_axis: int) -> dict[str, np.ndarray]:
    xyz = np.asarray(nodes.xyz, dtype=float)
    n = int(xyz.shape[0])
    stations = np.array([float(point[int(span_axis)]) for point in xyz], dtype=float)
    regions = np.empty(n, dtype=_TEXT)
    # A node can sit on more than one region. The locator still names a station.
    regions[:] = ""
    arrays = _locator_columns(
        "nodal", n, station=stations, region=regions,
        element_id=np.full(n, _MISSING_INT, dtype=np.int64),
        gauss_index=np.full(n, _MISSING_INT, dtype=np.int64),
        ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    arrays.update({
        "nodal_node_id": np.asarray(nodes.node_ids, dtype=np.int64),
        "nodal_xyz": xyz,
        "nodal_displacement": np.asarray(nodes.displacement, dtype=float),
        "nodal_reaction": np.asarray(nodes.reaction, dtype=float),
        "nodal_N": np.asarray(nodes.N, dtype=float),
        "nodal_M": np.asarray(nodes.M, dtype=float),
        "nodal_Q": np.asarray(nodes.Q, dtype=float),
        "nodal_element_count": np.asarray(nodes.element_count, dtype=np.int64),
    })
    return arrays


def _total_arrays(totals: Any) -> dict[str, np.ndarray]:
    split = getattr(totals, "energy_split", {}) or {}
    arrays = _locator_columns(
        "total", 1,
        station=np.array([np.nan]),
        region=np.array([""], dtype=_TEXT),
        element_id=np.array([_MISSING_INT], dtype=np.int64),
        gauss_index=np.array([_MISSING_INT], dtype=np.int64),
        ply_index=np.array([_MISSING_INT], dtype=np.int64),
        through=np.array([np.nan]),
    )
    arrays.update({
        "total_strain_energy": np.array([float(totals.strain_energy)]),
        "total_external_work": np.array([float(totals.external_work)]),
        "total_equilibrium_residual": np.array(
            [float(totals.equilibrium_residual)]),
        "total_applied_resultant": np.asarray(
            totals.applied_resultant, dtype=float),
        "total_reaction_resultant": np.asarray(
            totals.reaction_resultant, dtype=float),
    })
    for name, value in split.items():
        arrays[f"total_energy_{name}"] = np.array([float(value)])
    return arrays


def _totals_meta(totals: Any) -> dict[str, Any]:
    peaks = getattr(totals, "max_displacement", {}) or {}
    displacement = {
        str(name): {"value": float(pair[0]), "node": int(pair[1])}
        for name, pair in peaks.items()
    }
    failure = getattr(totals, "max_failure", None)
    max_failure: dict[str, Any] | None
    if failure is None:
        max_failure = None
    else:
        max_failure = {
            "index": float(failure[0]),
            "element": int(failure[1]),
            "ply": int(failure[2]),
            "mode": str(failure[3]),
        }
    return {"max_displacement": displacement, "max_failure": max_failure}


class _BeamMesh:
    """Just enough for :func:`_mesh_id` from beam coordinates."""

    def __init__(self, nodes: np.ndarray, n_elements: int) -> None:
        self.nodes = nodes
        self.n_elements = n_elements


def _beam_containers(runner: Any, returned: Any) -> tuple[Any, Any, Any, np.ndarray, Any, bool]:
    pin71 = returned is not None and type(returned).__name__ == "StaticResult"
    secondary = getattr(returned, "secondary", None) or getattr(
        runner, "secondary_results_set", None)
    tertiary = getattr(returned, "tertiary", None) or getattr(runner, "tertiary_results", None)
    primary = getattr(returned, "primary", None) or getattr(runner, "primary_results", None)
    if primary is None:
        primary = getattr(runner, "primary_results_set", None)
    displacements = getattr(returned, "displacements", None)
    if displacements is None:
        displacements = getattr(runner, "U_global", None)
    totals = getattr(returned, "totals", None)
    return (
        secondary, tertiary, primary, np.asarray(displacements, dtype=float),
        totals, pin71,
    )


def _beam_vector(runner: Any, primary: Any, name: str) -> np.ndarray | None:
    value = getattr(runner, name, None)
    if value is None and primary is not None:
        value = getattr(getattr(primary, "global_results", None), name, None)
    if value is None:
        return None
    return np.asarray(value, dtype=float).reshape(-1)


def _element_energy(tertiary: Any) -> np.ndarray:
    values = getattr(tertiary, "total_strain_energy", None)
    if values is None:
        return np.zeros(0, dtype=float)
    return np.asarray(values, dtype=float).reshape(-1)


def _half_work(displacements: np.ndarray, force: np.ndarray | None, totals: Any) -> float | None:
    work = getattr(totals, "external_work", None)
    if work is not None:
        return float(work)
    if force is None or displacements.size == 0 or force.size != displacements.size:
        return None
    return float(0.5 * np.dot(displacements.reshape(-1), force.reshape(-1)))


def _equilibrium_residual(runner: Any, primary: Any, totals: Any) -> float | None:
    residual = getattr(totals, "equilibrium_residual", None)
    if residual is not None:
        return float(residual)
    vector = _beam_vector(runner, primary, "R_residual")
    if vector is None:
        return None
    return float(np.linalg.norm(vector))


def _beam_resultants(
        force: np.ndarray | None, reaction: np.ndarray | None, coords: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    n_nodes = int(coords.shape[0])
    return _resultant6(force, n_nodes), _resultant6(reaction, n_nodes)


def _resultant6(vector: np.ndarray | None, n_nodes: int) -> np.ndarray | None:
    if vector is None or n_nodes <= 0 or vector.size < n_nodes * 6:
        if vector is None:
            return None
        if vector.size >= 3:
            return np.array([float(vector[0]), float(vector[1]), float(vector[2])])
        return None
    stacked = vector[: n_nodes * 6].reshape(n_nodes, 6)
    return np.concatenate([stacked[:, :3].sum(axis=0), stacked[:, 3:].sum(axis=0)])


def _beam_station(xyz: np.ndarray, span_axis: int) -> float:
    if xyz.size <= int(span_axis):
        return float("nan")
    return float(xyz[int(span_axis)])


def _beam_xyz(
        eid: int, xi: float, coords: np.ndarray, connectivity: np.ndarray,
        stored: np.ndarray | None,
) -> np.ndarray:
    if stored is not None and stored.size == 3:
        return np.asarray(stored, dtype=float).reshape(3)
    nodes = connectivity[int(eid)]
    left = np.asarray(coords[int(nodes[0])], dtype=float)
    right = np.asarray(coords[int(nodes[1])], dtype=float)
    return 0.5 * ((1.0 - float(xi)) * left + (1.0 + float(xi)) * right)


def _beam_gauss_arrays(
        gauss: Any, objects: Sequence[Any], coords: np.ndarray,
        connectivity: np.ndarray, span_axis: int,
) -> dict[str, np.ndarray]:
    points = list(getattr(gauss, "gauss_points", None) or [])
    strains = list(getattr(gauss, "strain", None) or [])
    stresses = list(getattr(gauss, "stress", None) or [])
    densities = list(getattr(gauss, "internal_energy_density", None) or [])
    stored_xyz = getattr(gauss, "gauss_coords", None)
    n = len(points)
    eids = np.zeros(n, dtype=np.int64)
    gidx = np.zeros(n, dtype=np.int64)
    xi = np.zeros(n, dtype=float)
    weight = np.zeros(n, dtype=float)
    jacobian = np.full(n, np.nan)
    xyz = np.zeros((n, 3), dtype=float)
    stations = np.zeros(n, dtype=float)
    regions = np.empty(n, dtype=_TEXT)
    regions[:] = _REGION_BEAM
    energy = np.zeros(n, dtype=float)
    strain = np.zeros((n, 6), dtype=float)
    stress = np.zeros((n, 6), dtype=float)
    by_id = {int(getattr(obj, "element_id", i)): obj for i, obj in enumerate(objects)}
    for i, point in enumerate(points):
        eid, gp, natural, wgt = int(point[0]), int(point[1]), float(point[2]), float(point[3])
        eids[i] = eid
        gidx[i] = gp
        xi[i] = natural
        weight[i] = wgt
        obj = by_id.get(eid)
        gps = list(getattr(obj, "gauss_data", ()) or ())
        if 0 <= gp < len(gps):
            jacobian[i] = float(getattr(gps[gp], "jacobian", np.nan))
        packed = None
        if stored_xyz is not None and eid < len(stored_xyz):
            block = np.asarray(stored_xyz[eid], dtype=float)
            if block.ndim == 2 and gp < block.shape[0]:
                packed = block[gp]
        xyz[i] = _beam_xyz(eid, natural, coords, connectivity, packed)
        stations[i] = _beam_station(xyz[i], span_axis)
        if eid < len(strains) and gp < len(strains[eid]):
            row = np.asarray(strains[eid][gp], dtype=float).reshape(-1)
            strain[i, : min(6, row.size)] = row[:6]
        if eid < len(stresses) and gp < len(stresses[eid]):
            row = np.asarray(stresses[eid][gp], dtype=float).reshape(-1)
            stress[i, : min(6, row.size)] = row[:6]
        if eid < len(densities) and gp < len(densities[eid]):
            energy[i] = float(np.asarray(densities[eid][gp]).reshape(-1)[0])
    arrays = _locator_columns(
        "gauss", n, station=stations, region=regions, element_id=eids,
        gauss_index=gidx, ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    arrays.update({
        "gauss_xyz": xyz,
        "gauss_xi": xi,
        "gauss_weight": weight,
        "gauss_jacobian": jacobian,
        "gauss_energy_density": energy,
        "gauss_strain": strain,
        "gauss_stress": stress,
    })
    return arrays


def _beam_element_arrays(
        tertiary: Any, objects: Sequence[Any], coords: np.ndarray,
        connectivity: np.ndarray, span_axis: int,
) -> dict[str, np.ndarray]:
    energy = _element_energy(tertiary)
    n = int(energy.shape[0]) if energy.size else int(connectivity.shape[0])
    eids = np.arange(n, dtype=np.int64)
    if objects:
        eids = np.array([int(getattr(obj, "element_id", i)) for i, obj in enumerate(objects[:n])],
                        dtype=np.int64)
    centroid = np.zeros((n, 3), dtype=float)
    stations = np.zeros(n, dtype=float)
    regions = np.empty(n, dtype=_TEXT)
    regions[:] = _REGION_BEAM
    for i, eid in enumerate(eids):
        nodes = connectivity[int(eid)]
        centroid[i] = 0.5 * (coords[int(nodes[0])] + coords[int(nodes[1])])
        stations[i] = _beam_station(centroid[i], span_axis)
    arrays = _locator_columns(
        "element", n, station=stations, region=regions, element_id=eids,
        gauss_index=np.full(n, _MISSING_INT, dtype=np.int64),
        ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    forces = getattr(tertiary, "integrated_section_forces", None)
    section = (np.asarray(forces, dtype=float) if forces is not None
               else np.zeros((n, 6), dtype=float))
    arrays.update({
        "element_centroid": centroid,
        "element_energy_total": energy if energy.size == n else np.zeros(n, dtype=float),
        "element_section_forces": section,
    })
    return arrays


def _beam_nodal_arrays(
        nodal: Any, tertiary: Any, coords: np.ndarray, displacements: np.ndarray,
        span_axis: int, *, runner: Any, primary: Any,
) -> dict[str, np.ndarray]:
    n = int(coords.shape[0])
    stations = np.array([_beam_station(point, span_axis) for point in coords], dtype=float)
    regions = np.empty(n, dtype=_TEXT)
    regions[:] = _REGION_BEAM
    arrays = _locator_columns(
        "nodal", n, station=stations, region=regions,
        element_id=np.full(n, _MISSING_INT, dtype=np.int64),
        gauss_index=np.full(n, _MISSING_INT, dtype=np.int64),
        ply_index=np.full(n, _MISSING_INT, dtype=np.int64),
        through=np.full(n, np.nan),
    )
    strain = getattr(nodal, "strain", None)
    stress = getattr(nodal, "stress", None)
    density = getattr(nodal, "strain_energy_density", None)
    section = getattr(tertiary, "nodal_section_forces", None)
    motion = np.zeros((n, 6), dtype=float)
    if displacements.size >= n * 6:
        motion = displacements.reshape(-1)[: n * 6].reshape(n, 6)
    reaction = _beam_vector(runner, primary, "R_global")
    react = np.zeros((n, 6), dtype=float)
    if reaction is not None and reaction.size >= n * 6:
        react = reaction[: n * 6].reshape(n, 6)
    arrays.update({
        "nodal_node_id": np.arange(n, dtype=np.int64),
        "nodal_xyz": coords,
        "nodal_displacement": motion,
        "nodal_reaction": react,
        "nodal_strain": np.asarray(strain, dtype=float) if strain is not None
        else np.zeros((n, 6), dtype=float),
        "nodal_stress": np.asarray(stress, dtype=float) if stress is not None
        else np.zeros((n, 6), dtype=float),
        "nodal_energy_density": np.asarray(density, dtype=float).reshape(-1) if density is not None
        else np.zeros(n, dtype=float),
        "nodal_section_forces": np.asarray(section, dtype=float) if section is not None
        else np.zeros((n, 6), dtype=float),
    })
    return arrays


def _beam_total_arrays(
        energy: np.ndarray, work: float | None, residual: float | None,
        force: np.ndarray | None, reaction: np.ndarray | None, coords: np.ndarray,
) -> dict[str, np.ndarray]:
    arrays = _locator_columns(
        "total", 1,
        station=np.array([np.nan]),
        region=np.array([""], dtype=_TEXT),
        element_id=np.array([_MISSING_INT], dtype=np.int64),
        gauss_index=np.array([_MISSING_INT], dtype=np.int64),
        ply_index=np.array([_MISSING_INT], dtype=np.int64),
        through=np.array([np.nan]),
    )
    applied, react = _beam_resultants(force, reaction, coords)
    arrays.update({
        "total_strain_energy": np.array([float(np.sum(energy)) if energy.size else 0.0]),
        "total_external_work": np.array([np.nan if work is None else float(work)]),
        "total_equilibrium_residual": np.array(
            [np.nan if residual is None else float(residual)]),
        "total_applied_resultant": (
            np.asarray(applied, dtype=float) if applied is not None
            else np.zeros(6, dtype=float)),
        "total_reaction_resultant": (
            np.asarray(react, dtype=float) if react is not None
            else np.zeros(6, dtype=float)),
    })
    return arrays


def _beam_quadrature(
        objects: Sequence[Any], gauss: Any, nodal: Any, connectivity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    densities = list(getattr(gauss, "internal_energy_density", None) or [])
    integrated = np.zeros(len(objects), dtype=float)
    recovered_rows: list[np.ndarray] = []
    nodal_energy = getattr(nodal, "strain_energy_density", None)
    nodal_arr = None if nodal_energy is None else np.asarray(nodal_energy, dtype=float).reshape(-1)
    for i, obj in enumerate(objects):
        gps = list(getattr(obj, "gauss_data", ()) or ())
        dens = densities[i] if i < len(densities) else []
        acc = 0.0
        for gp, value in zip(gps, dens, strict=False):
            acc += float(gp.weight) * float(np.asarray(value).reshape(-1)[0]) * float(gp.jacobian)
        integrated[i] = acc
        if nodal_arr is None or i >= connectivity.shape[0]:
            continue
        nodes = [int(v) for v in connectivity[i]]
        if any(node >= nodal_arr.size for node in nodes):
            continue
        matrix = _shape_matrix(obj, len(nodes))
        if matrix is None:
            continue
        recovered_rows.append(matrix @ nodal_arr[nodes])
    recovered = None
    if recovered_rows:
        recovered = np.concatenate(recovered_rows)
    return integrated, recovered


def _shape_matrix(elem_obj: Any, n_nodes: int) -> np.ndarray | None:
    gps = list(getattr(elem_obj, "gauss_data", ()) or ())
    if not gps:
        return None
    rows: list[np.ndarray] = []
    use_cache = all(getattr(gp, "shape_functions", None) is not None for gp in gps)
    for gp in gps:
        if use_cache:
            sf = np.asarray(gp.shape_functions).squeeze()
            if sf.ndim == 1 and sf.size == n_nodes:
                rows.append(sf.astype(float))
                continue
            if sf.ndim >= 2 and sf.shape[0] >= n_nodes:
                step = sf.shape[0] // n_nodes
                rows.append(np.array([sf[i * step, 0] for i in range(n_nodes)], dtype=float))
                continue
        xi = float(getattr(gp, "xi", 0.0))
        if n_nodes == 2:
            rows.append(np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)], dtype=float))
        else:
            return None
    return np.vstack(rows)


def _mesh_id(mesh: Any | None) -> str:
    if mesh is None:
        return ""
    from .record import mesh_identity
    try:
        return mesh_identity(mesh)
    except (TypeError, AttributeError, ValueError):
        pass
    coords = None
    if hasattr(mesh, "coordinates_array"):
        coords = np.asarray(mesh.coordinates_array(), dtype=float)  # type: ignore[no-untyped-call]
    elif hasattr(mesh, "nodes"):
        coords = np.asarray(mesh.nodes, dtype=float)
    if coords is None or coords.size == 0:
        return ""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.round(coords, 9)).tobytes())
    n_elements = getattr(mesh, "n_elements", None)
    if isinstance(n_elements, int) and not isinstance(n_elements, bool):
        digest.update(str(n_elements).encode())
    return digest.hexdigest()[:16]
