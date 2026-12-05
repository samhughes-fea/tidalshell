"""The DLC matrix run later analysis tracks read.

One :class:`MatrixRun` is one rotor and every case expanded from its
DLC template. The load run fills ``load`` for each case it could
solve. The track slots stay null until a later track writes them.
``fatigue`` is the stress history of every solved case, not one slot per case.
``misses`` records a frequency or compliance comparison past the existing 2%
gate. The mesh is not retuned from either list. ``timings`` stays null until
:func:`~tidalshell.results.limit_states.record_tracks` writes the folded
wall-clock seconds for the stages that ran. ``stage_reports`` is the
collector's tree for those same stages. A dump from before that tree was kept
leaves it null.

* ``shell_deflection`` and ``beam_deflection``
* ``outer_ply_clpt_stress`` and ``outer_ply_clpt_strain``
* ``extreme_fibre_beam_stress`` and ``extreme_fibre_beam_strain``
* ``buckling``, ``blade_vibration`` and ``rotor_vibration``

A later track loads the file, skips cases whose ``status`` is not ``run``,
and writes one slot:

.. code-block:: python

    run = MatrixRun.load(path)
    for case in run.run_cases:
        run.write_track(case.id, "shell_deflection", profile)
    run.dump(path)

``partial_safety_factors`` stays null. The load run does not invent them.
``result_levels`` is an optional map of case id to a ``tidalshell/result-levels@1``
sidecar. Dumps that omit it still load. The sidecar is the data behind the
limit-state reports; existing dump readers ignore the key.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "tidalshell/dlc-matrix-run@1"

STATUS_RUN = "run"
STATUS_AWAITING_SITE = "awaiting_site"
STATUS_UNRESOLVED = "unresolved"
_STATUSES = frozenset({STATUS_RUN, STATUS_AWAITING_SITE, STATUS_UNRESOLVED})

#: Slots a later track fills. The load run leaves every one null.
TRACKS = (
    "shell_deflection",
    "beam_deflection",
    "outer_ply_clpt_stress",
    "outer_ply_clpt_strain",
    "extreme_fibre_beam_stress",
    "extreme_fibre_beam_strain",
    "buckling",
    "blade_vibration",
    "rotor_vibration",
)


def _tracks() -> dict[str, Any]:
    return {name: None for name in TRACKS}


@dataclass
class CaseRecord:
    """One inflow of one template row, and the slots later tracks fill."""

    id: str
    dlc_id: str
    situation: str
    clause: str
    inflow_m_s: float | None
    inflow_expr: str
    rotor_speed_rad_s: float | None
    rotor_speed_source: str
    pitch_deg: float
    azimuth_deg: float
    status: str
    reason: str
    load: dict[str, Any] | None
    tracks: dict[str, Any] = field(default_factory=_tracks)

    def __post_init__(self) -> None:
        if not self.id or not self.dlc_id:
            raise ValueError("a case needs an id and a DLC id")
        if self.status not in _STATUSES:
            raise ValueError(f"unknown case status {self.status!r}")
        if set(self.tracks) != set(TRACKS):
            raise ValueError("a case record needs every track slot")
        if self.status == STATUS_RUN and self.load is None:
            raise ValueError(f"{self.id} ran and has no aerodynamic load")
        if self.status != STATUS_RUN and self.load is not None:
            raise ValueError(f"{self.id} did not run and must not carry a load")
        self.tracks = {name: self.tracks[name] for name in TRACKS}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dlc_id": self.dlc_id,
            "situation": self.situation,
            "clause": self.clause,
            "inflow_m_s": self.inflow_m_s,
            "inflow_expr": self.inflow_expr,
            "rotor_speed_rad_s": self.rotor_speed_rad_s,
            "rotor_speed_source": self.rotor_speed_source,
            "pitch_deg": self.pitch_deg,
            "azimuth_deg": self.azimuth_deg,
            "status": self.status,
            "reason": self.reason,
            "load": self.load,
            "tracks": {name: self.tracks[name] for name in TRACKS},
        }

    @staticmethod
    def from_dict(doc: Mapping[str, Any]) -> CaseRecord:
        tracks = doc.get("tracks")
        if not isinstance(tracks, dict):
            raise ValueError("tracks must be an object")
        load = doc.get("load")
        if load is not None and not isinstance(load, dict):
            raise ValueError("load must be an object or null")
        inflow = doc.get("inflow_m_s")
        omega = doc.get("rotor_speed_rad_s")
        return CaseRecord(
            str(doc["id"]), str(doc["dlc_id"]), str(doc.get("situation", "")),
            str(doc.get("clause", "")),
            None if inflow is None else float(inflow), str(doc.get("inflow_expr", "")),
            None if omega is None else float(omega), str(doc.get("rotor_speed_source", "")),
            float(doc["pitch_deg"]), float(doc["azimuth_deg"]), str(doc["status"]),
            str(doc.get("reason", "")), load,
            {str(key): value for key, value in tracks.items()})


@dataclass
class MatrixRun:
    """Every case of one rotor's matrix, after the aerodynamic load run."""

    blade: str
    category: str
    template: str
    template_file: str
    rotor_file: str
    pitch_deg: float
    azimuth_deg: float
    density_kg_m3: float
    n_blades: int
    hub_radius_m: float
    outer_shape: dict[str, Any]
    placeholders: dict[str, Any]
    supplements_not_applied: tuple[str, ...]
    dropped: tuple[str, ...]
    cases: tuple[CaseRecord, ...]
    pitch_source: str = "rotor under analysis"
    azimuth_source: str = "rotor under analysis"
    density_source: str = "rotor under analysis"
    partial_safety_factors: None = None
    fatigue: dict[str, Any] | None = None
    misses: tuple[dict[str, Any], ...] = ()
    #: Folded wall-clock seconds written by :func:`record_tracks`. Null until then.
    timings: dict[str, Any] | None = None
    #: Collector tree. Not the folded totals in ``timings``. Null until recorded.
    stage_reports: tuple[dict[str, Any], ...] | None = None
    #: Published blade geometry and ply book. Not a load and not a limit-state result.
    blade_definition: dict[str, Any] | None = None
    #: Python, CPU count, and package git SHAs. Not a timed stage and not a result.
    run_header: dict[str, Any] | None = None
    #: Seconds for ``aerodynamic_load_case``, keyed by case id. Not a result slot.
    bem_times: dict[str, Any] = field(default_factory=dict, repr=False)
    #: Optional relative paths to ``tidalshell/result-levels@1`` indexes, keyed by case id.
    result_levels: dict[str, str] | None = None
    #: In-memory archives written beside :meth:`dump`. Not a dump field.
    _result_level_archives: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.partial_safety_factors is not None:
            raise ValueError("partial safety factors stay absent")
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case ids must be unique")
        columns = ("z_m", "chord_m", "twist_deg", "aerofoil")
        if any(key not in self.outer_shape for key in columns):
            raise ValueError("outer_shape needs z, chord, twist and aerofoil")
        length = len(self.outer_shape["z_m"])
        if length < 1 or any(len(self.outer_shape[key]) != length for key in columns):
            raise ValueError("outer shape columns must be the same non-empty length")

    @property
    def run_cases(self) -> tuple[CaseRecord, ...]:
        """Cases the load run solved. Later tracks iterate these."""
        return tuple(case for case in self.cases if case.status == STATUS_RUN)

    def case(self, case_id: str) -> CaseRecord:
        for item in self.cases:
            if item.id == case_id:
                return item
        raise KeyError(case_id)

    def attach_result_levels(self, case_id: str, archive: object, *, solver: str = "") -> None:
        """Keep one sidecar for a solved case. Written beside :meth:`dump`.

        ``solver`` distinguishes a beam archive from the shell archive of the
        same case. The dump key is ``case_id`` or ``case_id#solver``.
        """
        if self.case(case_id).status != STATUS_RUN:
            raise ValueError(f"{case_id} was not run")
        if archive is None:
            raise ValueError("a result-levels archive needs a value")
        key = case_id if not solver else f"{case_id}#{solver}"
        self._result_level_archives[key] = archive

    def write_track(self, case_id: str, track: str, value: object) -> None:
        """Record one later-track result. A second write of the same slot is refused."""
        if track not in TRACKS:
            raise ValueError(f"unknown track {track!r}")
        item = self.case(case_id)
        if item.status != STATUS_RUN:
            raise ValueError(f"{case_id} was not run")
        if item.tracks[track] is not None:
            raise ValueError(f"{track} is already recorded for {case_id}")
        if value is None:
            raise ValueError("a track record needs a value")
        try:
            json.dumps(value)
        except TypeError as exc:
            raise ValueError("a track record must be JSON") from exc
        item.tracks[track] = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "blade": self.blade,
            "category": self.category,
            "template": self.template,
            "template_file": self.template_file,
            "rotor_file": self.rotor_file,
            "pitch_deg": self.pitch_deg,
            "pitch_source": self.pitch_source,
            "azimuth_deg": self.azimuth_deg,
            "azimuth_source": self.azimuth_source,
            "density_kg_m3": self.density_kg_m3,
            "density_source": self.density_source,
            "n_blades": self.n_blades,
            "hub_radius_m": self.hub_radius_m,
            "outer_shape": self.outer_shape,
            "partial_safety_factors": None,
            "placeholders": self.placeholders,
            "supplements_not_applied": list(self.supplements_not_applied),
            "dropped": list(self.dropped),
            "cases": [case.to_dict() for case in self.cases],
            "fatigue": self.fatigue,
            "misses": [dict(item) for item in self.misses],
            "timings": self.timings,
            "stage_reports": None if self.stage_reports is None else [
                dict(item) for item in self.stage_reports],
            "blade_definition": self.blade_definition,
            "run_header": self.run_header,
            "result_levels": None if self.result_levels is None else dict(self.result_levels),
        }

    def dump(self, path: str | Path) -> Path:
        """Write the run as JSON.

        Lists are kept in full. ``stations_m``, translation, rotation, twist,
        comparison envelopes, mode vectors and the per-case fatigue peaks are
        not cut at 64.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self._result_level_archives:
            self.result_levels = _write_result_levels(
                dest, self._result_level_archives, self.run_header)
        with dest.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")
        return dest

    @staticmethod
    def load(path: str | Path) -> MatrixRun:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("a matrix run is a JSON object")
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}")
        if doc.get("partial_safety_factors") is not None:
            raise ValueError("partial safety factors stay absent")
        raw_cases = doc.get("cases")
        if not isinstance(raw_cases, list):
            raise ValueError("cases must be a list")
        shape = doc.get("outer_shape")
        placeholders = doc.get("placeholders")
        if not isinstance(shape, dict) or not isinstance(placeholders, dict):
            raise ValueError("outer_shape and placeholders must be objects")
        skipped = doc.get("supplements_not_applied", [])
        dropped = doc.get("dropped", [])
        if not isinstance(skipped, list) or not isinstance(dropped, list):
            raise ValueError("supplements_not_applied and dropped must be lists")
        fatigue = doc.get("fatigue")
        if fatigue is not None and not isinstance(fatigue, dict):
            raise ValueError("fatigue must be an object or null")
        misses = doc.get("misses", [])
        if not isinstance(misses, list) or any(not isinstance(item, dict) for item in misses):
            raise ValueError("misses must be a list of objects")
        timings = doc.get("timings")
        if timings is not None and not isinstance(timings, dict):
            raise ValueError("timings must be an object or null")
        stage_reports = _stage_reports(doc.get("stage_reports"))
        definition = doc.get("blade_definition")
        if definition is not None and not isinstance(definition, dict):
            raise ValueError("blade_definition must be an object or null")
        header = doc.get("run_header")
        if header is not None and not isinstance(header, dict):
            raise ValueError("run_header must be an object or null")
        if isinstance(header, dict):
            revisions = header.get("revisions", {})
            if not isinstance(revisions, dict):
                raise ValueError("run_header revisions must be an object")
            if any(not isinstance(name, str) or not isinstance(sha, str)
                   for name, sha in revisions.items()):
                raise ValueError("run_header revisions must be strings")
            mismatch = header.get("suite_mismatch")
            if mismatch is not None:
                if not isinstance(mismatch, dict):
                    raise ValueError("run_header suite_mismatch must be an object")
                for name, entry in mismatch.items():
                    if not isinstance(name, str) or not isinstance(entry, dict):
                        raise ValueError("suite_mismatch entries must be objects")
                    expected = entry.get("expected")
                    found = entry.get("found")
                    if not isinstance(expected, str):
                        raise ValueError("suite_mismatch expected must be a string")
                    if found is not None and not isinstance(found, str):
                        raise ValueError("suite_mismatch found must be a string or null")
        result_levels = _result_levels(doc.get("result_levels"))
        return MatrixRun(
            str(doc["blade"]), str(doc["category"]), str(doc["template"]),
            str(doc["template_file"]), str(doc["rotor_file"]),
            float(doc["pitch_deg"]), float(doc["azimuth_deg"]),
            float(doc["density_kg_m3"]), int(doc["n_blades"]),
            float(doc["hub_radius_m"]), shape, placeholders,
            tuple(str(item) for item in skipped), tuple(str(item) for item in dropped),
            tuple(CaseRecord.from_dict(item) for item in raw_cases),
            str(doc.get("pitch_source", "rotor under analysis")),
            str(doc.get("azimuth_source", "rotor under analysis")),
            str(doc.get("density_source", "rotor under analysis")),
            fatigue=fatigue,
            misses=tuple(dict(item) for item in misses),
            timings=None if timings is None else dict(timings),
            stage_reports=stage_reports,
            blade_definition=None if definition is None else dict(definition),
            run_header=None if header is None else dict(header),
            result_levels=result_levels)


def _result_levels(raw: object) -> dict[str, str] | None:
    """Optional map of case id to a sidecar index path. Absent on older dumps."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("result_levels must be an object or null")
    paths: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or not isinstance(value, str) or not value:
            raise ValueError("result_levels maps a case id to a path")
        paths[key] = value
    return paths


def _write_result_levels(
        dump: Path, archives: Mapping[str, Any], header: dict[str, Any] | None,
) -> dict[str, str]:
    """Write sidecars beside ``dump`` and return relative JSON paths."""
    folder = dump.parent / f"{dump.stem}-result-levels"
    folder.mkdir(parents=True, exist_ok=True)
    commits = _header_commits(header)
    pointers: dict[str, str] = {}
    for case_id, archive in archives.items():
        index = getattr(archive, "index", None)
        if isinstance(index, dict) and commits and not index.get("suite_commits"):
            index["suite_commits"] = dict(commits)
        dest = folder / f"{_sidecar_stem(case_id)}.json"
        written = archive.dump(dest)
        pointers[case_id] = written.relative_to(dump.parent).as_posix()
    return pointers


def _header_commits(header: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(header, dict):
        return {}
    revisions = header.get("revisions")
    if not isinstance(revisions, dict):
        return {}
    return {str(name): str(sha) for name, sha in revisions.items()
            if isinstance(name, str) and isinstance(sha, str)}


def _sidecar_stem(case_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-+@" else "-" for ch in case_id)
    return cleaned or "case"


def _stage_reports(raw: object) -> tuple[dict[str, Any], ...] | None:
    """The collector tree. Absent on a dump that predates it."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("stage_reports must be a list or null")
    return tuple(_stage_report(item) for item in raw)


def _stage_report(item: object) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("a stage report must be an object")
    package = item.get("package")
    stage = item.get("stage")
    if not isinstance(package, str) or not package:
        raise ValueError("a stage report needs a package")
    if not isinstance(stage, str) or not stage:
        raise ValueError("a stage report needs a stage")
    error = item.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError("a stage report error must be a string or null")
    for name in ("depth", "seconds", "cpu_seconds", "started"):
        if name not in item:
            raise ValueError(f"a stage report needs {name}")
    measures = item.get("measures", {})
    if not isinstance(measures, dict):
        raise ValueError("a stage report measures must be an object")
    kept: dict[str, Any] = {}
    for key, value in measures.items():
        if not isinstance(key, str) or not key:
            raise ValueError("a measure name must be a string")
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError("a measure is a number, or a solver name")
        if isinstance(value, str) and key != "solver":
            raise ValueError("only the solver measure is text")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("a measure must be finite")
        kept[key] = value
    return {
        "package": package,
        "stage": stage,
        "depth": _depth(item["depth"]),
        "seconds": _duration(item["seconds"], "seconds"),
        "cpu_seconds": _duration(item["cpu_seconds"], "cpu_seconds"),
        "measures": kept,
        "error": error,
        "started": _timestamp(item["started"]),
    }


def _duration(value: object, name: str) -> float:
    number = _timestamp(value)
    if number < 0.0:
        raise ValueError(f"stage report {name} must be non-negative")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("a stage report time must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("a stage report time must be finite")
    return number


def _depth(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("stage report depth must be a non-negative integer")
    return value
