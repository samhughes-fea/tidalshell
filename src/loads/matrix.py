"""Run a catalogue rotor's design-load-case matrix once.

The private blade catalogue names each blade's template and rotor file; the
template is read from the design-standard tables (``PRIVATE_STANDARDS_DIR``, see
:mod:`tidalshell.io.private_data`). This module reads
those files and does not write a second matrix. A template row becomes one
case per inflow the row already writes:

* a list is those entries, and no others;
* a closed range whose bounds are numbers is its endpoints plus that rotor's
  cut-in, rated and cut-out speeds inside the interval;
* a site symbol, a return-period wind, or a null rotor parameter is kept on
  the case and is not given a guessed number.

No speed bin, yaw set, azimuth sweep, partial safety factor or Clause 6 wind
model is added. Pitch, azimuth and density are the rotor under analysis, and
one run uses the same three for every case, because the matrix does not give
them per row. Gravity, hydrostatic pressure and centrifugal load stay on the
placeholder site in :mod:`tidalshell.loads.tidal`.

Chord, twist and aerofoil come from the kernel blade.
:func:`bem.aerodynamic_load_case` is called once for each case those files
fully specify. The mesh is not retuned and no laminate is sized. Later tracks
read the :class:`~tidalshell.results.matrix_run.MatrixRun` this returns.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from bem import (
    AerodynamicLoadCase,
    Inflow,
    OperatingPoint,
    OuterShape,
)
from bem import (
    aerodynamic_load_case as aerodynamic_load_case,  # re-exported: results/ must not import bem
)

from ..io.private_data import private_standards_root
from ..model_options import ModelOptions
from ..results.matrix_run import (
    STATUS_AWAITING_SITE,
    STATUS_RUN,
    STATUS_UNRESOLVED,
    CaseRecord,
    MatrixRun,
)
from ..stage_log import StageReport, collecting, echoing, fold_reports, stage
from .tidal import PLACEHOLDER, PLACEHOLDER_SITE, read_site_file

_ENVELOPE = {
    "wind": ("V_in", "V_r", "V_out"),
    "tidal": ("U_in", "U_r", "U_out"),
}
_BETWEEN = re.compile(
    r"^(?P<lo>.+?)\s*(?P<op1><=|<)\s*(?P<mid>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?P<op2><=|<)\s*(?P<hi>.+)$")
_BOUND = re.compile(r"^(?P<bound>.+?)\s*(?P<op><=|<)\s*(?P<value>.+)$")
_EQUAL = re.compile(
    r"^(?P<left>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<right>.+)$")
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(
    r"\s*([A-Za-z_][A-Za-z0-9_]*|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+\-*/()])")
_SHAPE = ("z_m", "chord_m", "twist_deg", "aerofoil")

Polar = Callable[[str, float], tuple[float, float, float]]


class _UnresolvedError(Exception):
    """A speed expression the rotor file and the template do not determine."""

    def __init__(self, status: str, reason: str) -> None:
        self.status = status
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class _Point:
    expr: str
    inflow: float | None
    status: str
    reason: str


def kernel_outer_shape(blade: object, hub_radius: float) -> OuterShape:
    """Chord, twist and aerofoil of a kernel blade, at radius from the rotor axis.

    ``blade`` has ``stations`` (``z`` from the root, ``chord``, ``twist`` in
    degrees, ``airfoil.name``) and ``twist_sense``. ``nose_down`` passes the
    station twist through: that sense points the nose at the axial inflow, which
    is the twist bem subtracts. ``nose_up`` is negated. The kernel's own default
    sense is ``nose_up``.
    """
    rows = _kernel_rows(blade, hub_radius)
    return _outer_shape(rows, hub_radius)


def run_dlc_matrix(blade: str, kernel_blade: object, polar: Polar, *,
                   reference_root: str | Path, hub_radius: float, n_blades: int,
                   pitch_deg: float, azimuth_deg: float, density_kg_m3: float,
                   options: ModelOptions | None = None,
                   standards_root: str | Path | None = None,
                   ) -> MatrixRun:
    """Solve every fully specified case of ``blade`` once.

    ``reference_root`` is the private blade catalogue. Its ``catalogue.yaml``
    selects the template and the rotor file. The template is read under
    ``standards_root`` (default: ``PRIVATE_STANDARDS_DIR``, else
    ``reference_root`` itself when it holds ``design_load_cases/``). Cases
    that still need a site value or a rotor parameter the file leaves null
    are kept, with that reason, and are not solved. ``options`` defaults to
    today's production rungs. A labelled Prandtl / Buhl loss model can run; it is not the default.
    """
    if not callable(polar):
        raise TypeError("polar must be callable")
    chosen = options if options is not None else ModelOptions()
    chosen.require_stage("loss_model")
    _finite("pitch", pitch_deg)
    _finite("azimuth", azimuth_deg)
    density = _finite("density", density_kg_m3)
    if density <= 0.0:
        raise ValueError("density must be positive")
    root = Path(reference_root)
    entry, template, rotor, paths = _sources(root, blade, _standards(root, standards_root))
    category = str(entry["category"])
    parameters = _parameters(rotor)
    blades = _blade_count(parameters, n_blades)
    site_names = _names(template.get("site_parameters"))
    shape_rows = _kernel_rows(kernel_blade, hub_radius)
    shape = _outer_shape(shape_rows, hub_radius, chosen.loss_model)
    features = _names(rotor.get("features"))
    rows, skipped, dropped = _select_rows(template, rotor, features)
    cases: list[CaseRecord] = []
    bem_times: dict[str, Any] = {}
    for row in rows:
        situation = str(row.get("situation") or "")
        clause = str(row.get("clause") or "")
        dlc_id = str(row["id"])
        omega, source = _rotor_speed(situation, parameters)
        for case_id, point in _identify(dlc_id, _inflows(row, parameters, site_names, category)):
            status, reason = _status(point, omega, source)
            load: dict[str, Any] | None = None
            if status == STATUS_RUN:
                load, failed, bem_times[case_id] = _solve(
                    shape, polar, point, omega, pitch_deg, blades, density,
                    chosen.loss_model)
                if failed is not None:
                    status = STATUS_UNRESOLVED
                    reason = failed
                    load = None
            cases.append(CaseRecord(
                case_id, dlc_id, situation, clause, point.inflow, point.expr,
                omega, source, float(pitch_deg), float(azimuth_deg), status, reason,
                load))
    run = MatrixRun(
        blade, category, str(entry["template"]), paths[0], paths[1],
        float(pitch_deg), float(azimuth_deg), density, blades, float(hub_radius),
        {key: [row[i] for row in shape_rows] for i, key in enumerate(_SHAPE)},
        _placeholders(), tuple(skipped), tuple(dropped), tuple(cases))
    run.bem_times = bem_times
    return run


def read_template(root: str | Path, category: str, name: str,
                  ) -> tuple[dict[str, Any], Path]:
    """One DLC template of the design standards checkout ``root``, and its path.

    For a run whose rotor has no catalogue DLC entry: the caller names the
    standard's template and supplies the rotor values itself.
    """
    top = Path(root)
    path = top / "design_load_cases" / category / f"{name}.yaml"
    template = _document(_under(top, path), "template")
    if not _schema(template).startswith("dlc-template"):
        raise ValueError("the template schema is not a DLC template")
    if template.get("category") != category:
        raise ValueError(f"{name} is not a {category} template")
    return template, _under(top, path)


def template_rows(template: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The template's DLC rows, as written (supplements are not added)."""
    return _row_list(template.get("dlcs"), "dlcs")


def inflow_points(row: Mapping[str, Any], parameters: Mapping[str, Any],
                  site_parameters: Sequence[str], category: str,
                  ) -> list[tuple[str, float | None, str]]:
    """The inflows a template row writes, as ``(expression, speed, reason)``.

    Expanded exactly as :func:`run_dlc_matrix` expands them. ``speed`` is None,
    with the reason, when a site value or a missing rotor value is needed.
    """
    if category not in _ENVELOPE:
        raise ValueError(f"unknown DLC category {category!r}")
    points = _inflows(row, parameters, {str(s) for s in site_parameters}, category)
    return [(p.expr, p.inflow, p.reason) for p in points]


def _kernel_rows(blade: object, hub_radius: float,
                 ) -> tuple[tuple[float, float, float, str], ...]:
    if not math.isfinite(hub_radius) or hub_radius < 0.0:
        raise ValueError("hub radius must be finite and >= 0")
    stations = getattr(blade, "stations", None)
    if isinstance(stations, (str, bytes)) or not isinstance(stations, Sequence) or not stations:
        raise ValueError("the kernel blade needs stations")
    sense = getattr(blade, "twist_sense", "nose_up")
    if sense not in ("nose_up", "nose_down"):
        raise ValueError("twist_sense must be 'nose_up' or 'nose_down'")
    sign = 1.0 if sense == "nose_down" else -1.0
    rows: list[tuple[float, float, float, str]] = []
    for station in stations:
        radius = float(hub_radius) + float(station.z)
        if radius <= 0.0:
            raise ValueError(
                "bem radius is the hub radius plus the station z, and it must be positive")
        foil = station.airfoil
        name = foil if isinstance(foil, str) else str(getattr(foil, "name", ""))
        name = name.strip()
        if not name:
            raise ValueError("each kernel station needs an aerofoil name")
        rows.append((radius, float(station.chord), sign * float(station.twist), name))
    return tuple(rows)


def _standards(root: Path, explicit: str | Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    if (root / "design_load_cases").is_dir():
        return root
    found = private_standards_root()
    if found is None:
        raise ValueError("no design-standard tables: set PRIVATE_STANDARDS_DIR")
    return found


def _sources(root: Path, blade: str, standards: Path,
             ) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any],
                        tuple[str, str]]:
    catalogue = _document(_under(root, root / "catalogue.yaml"), "catalogue")
    blades = catalogue.get("blades")
    if not isinstance(blades, dict) or blade not in blades:
        raise ValueError(f"{blade!r} is not a blade in the catalogue")
    entry = blades[blade]
    if not isinstance(entry, dict) or not isinstance(entry.get("dlc"), dict):
        raise ValueError(f"{blade!r} has no DLC matrix in the catalogue")
    dlc = entry["dlc"]
    for key in ("category", "template", "rotor"):
        if not isinstance(dlc.get(key), str) or not dlc[key]:
            raise ValueError(f"{blade!r} dlc.{key} is missing")
    folder = root / str(entry.get("folder", ""))
    template_path = (standards / "design_load_cases" / dlc["category"]
                     / f"{dlc['template']}.yaml")
    rotor_path = folder / str(dlc["rotor"])
    template = _document(_under(standards, template_path), "template")
    rotor = _document(_under(root, rotor_path), "rotor file")
    _same(blade, dlc, template, rotor)
    relative = (str(template_path.relative_to(standards)), str(rotor_path.relative_to(root)))
    return dlc, template, rotor, relative


def _same(blade: str, dlc: Mapping[str, Any], template: Mapping[str, Any],
          rotor: Mapping[str, Any]) -> None:
    if not _schema(template).startswith("dlc-template"):
        raise ValueError("the template schema is not a DLC template")
    if not _schema(rotor).startswith("dlc-rotor"):
        raise ValueError("the rotor file schema is not a DLC rotor file")
    category = dlc["category"]
    if template.get("category") != category or rotor.get("category") != category:
        raise ValueError("the catalogue, template and rotor file name different categories")
    if category not in _ENVELOPE:
        raise ValueError(f"unknown DLC category {category!r}")
    if rotor.get("template") != dlc["template"]:
        raise ValueError("the rotor file names a different template")
    if str(rotor.get("blade")) != blade:
        raise ValueError("the rotor file names a different blade")


def _schema(document: Mapping[str, Any]) -> str:
    """The schema name after any ``<namespace>/`` prefix, e.g. ``dlc-template@1``."""
    return str(document.get("schema", "")).rsplit("/", 1)[-1]


def _parameters(rotor: Mapping[str, Any]) -> Mapping[str, Any]:
    parameters = rotor.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("the rotor file needs a parameters mapping")
    return parameters


def _blade_count(parameters: Mapping[str, Any], n_blades: int) -> int:
    if isinstance(n_blades, bool) or not isinstance(n_blades, int) or n_blades < 1:
        raise ValueError("n_blades must be an int >= 1")
    written = parameters.get("number_of_blades")
    if written is None:
        return n_blades
    if isinstance(written, bool) or not isinstance(written, int) or written < 1:
        raise ValueError("number_of_blades in the rotor file must be an int >= 1")
    if written != n_blades:
        raise ValueError(
            f"the rotor file says number_of_blades is {written}, not {n_blades}")
    return written


def _select_rows(template: Mapping[str, Any], rotor: Mapping[str, Any],
                 features: set[str]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    rows = _row_list(template.get("dlcs"), "dlcs")
    known = {str(row["id"]) for row in rows}
    dropped = _dropped(rotor.get("drop_rows"), known)
    kept = [row for row in rows if str(row["id"]) not in dropped]
    skipped: list[str] = []
    supplements = template.get("supplements") or {}
    if not isinstance(supplements, dict):
        raise ValueError("supplements must be a mapping")
    for name, block in supplements.items():
        if not isinstance(block, dict):
            raise ValueError(f"supplement {name} must be a mapping")
        feature = _feature(block.get("when"))
        if feature is None or feature not in features:
            skipped.append(str(name))
            continue
        extra = block.get("dlcs")
        if extra is not None:
            kept.extend(_row_list(extra, f"supplements.{name}.dlcs"))
    return kept, skipped, dropped


def _dropped(raw: object, known: set[str]) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("drop_rows must be a list")
    names = [str(item) for item in raw]
    if any(not name for name in names):
        raise ValueError("drop_rows has an empty id")
    missing = [name for name in names if name not in known]
    if missing:
        raise ValueError(f"drop_rows names {missing} which are not in the template")
    return names


def _feature(when: object) -> str | None:
    if not isinstance(when, str):
        return None
    marker = "rotor feature "
    if marker not in when:
        return None
    return when.split(marker, 1)[1].strip().split()[0]


def _row_list(raw: object, label: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list")
    rows: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or item.get("id") is None:
            raise ValueError(f"a {label} row needs an id")
        rows.append(item)
    return rows


def _inflows(row: Mapping[str, Any], rotor: Mapping[str, Any], site: set[str],
             category: str) -> list[_Point]:
    if row.get("speeds") is not None:
        return _parse_cell(row["speeds"], rotor, site, category)
    if row.get("current") is not None:
        return _parse_cell(row["current"], rotor, site, category)
    if row.get("return_period_y") is not None:
        years = row["return_period_y"]
        label = (f"return_period_y={years:g}" if isinstance(years, (int, float))
                 and not isinstance(years, bool) else "return_period_y")
        return [_Point(label, None, STATUS_AWAITING_SITE,
                       "the return-period wind speed is a site value")]
    return [_Point("no-inflow", None, STATUS_UNRESOLVED, "the row does not give an inflow")]


def _parse_cell(cell: object, rotor: Mapping[str, Any], site: set[str],
                category: str) -> list[_Point]:
    if isinstance(cell, bool) or not isinstance(cell, (str, int, float, list)):
        return [_Point("speeds", None, STATUS_UNRESOLVED,
                       "the speed cell is not a number or an expression")]
    if isinstance(cell, list):
        points: list[_Point] = []
        for item in cell:
            points.extend(_one_entry(item, rotor, site, category))
        return _dedup(points)
    if isinstance(cell, str):
        return _dedup(_parse_text(cell, rotor, site, category, allow_range=True))
    return [_Point(_num_text(cell), float(cell), STATUS_RUN, "")]


def _one_entry(item: object, rotor: Mapping[str, Any], site: set[str],
               category: str) -> list[_Point]:
    if isinstance(item, str):
        return _parse_text(item, rotor, site, category, allow_range=False)
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        return [_Point("speeds", None, STATUS_UNRESOLVED,
                       "a speed entry is not a number or an expression")]
    return [_Point(_num_text(item), float(item), STATUS_RUN, "")]


def _parse_text(text: str, rotor: Mapping[str, Any], site: set[str], category: str, *,
                allow_range: bool) -> list[_Point]:
    raw = " ".join(text.split())
    if not raw:
        return [_Point("speeds", None, STATUS_UNRESOLVED, "the speed expression is empty")]
    if allow_range and "," in raw:
        points: list[_Point] = []
        for part in raw.split(","):
            points.extend(_parse_text(part, rotor, site, category, allow_range=False))
        return points
    if allow_range and ".." in raw:
        left, right = raw.split("..", 1)
        return _interval(left.strip(), right.strip(), raw, rotor, site, category)
    between = _BETWEEN.match(raw) if allow_range else None
    if between is not None:
        return _between(between, raw, rotor, site, category)
    if raw.startswith("<"):
        return [_as_point(raw[1:].strip(), raw, rotor, site)]
    bound = _BOUND.match(raw)
    if bound is not None:
        return [_constrained(bound.group("bound"), bound.group("op"), bound.group("value"),
                            rotor, site)]
    equal = _EQUAL.match(raw)
    if equal is not None:
        return [_as_point(equal.group("right").strip(), raw, rotor, site)]
    return [_as_point(raw, raw, rotor, site)]


def _between(match: re.Match[str], raw: str, rotor: Mapping[str, Any], site: set[str],
             category: str) -> list[_Point]:
    mid = match.group("mid")
    lo, hi = match.group("lo").strip(), match.group("hi").strip()
    if mid in site or mid not in rotor or rotor.get(mid) is None:
        if mid not in site and mid in rotor and rotor.get(mid) is None:
            return [_Point(raw, None, STATUS_UNRESOLVED, f"{mid} is not in the rotor file")]
        return _interval(lo, hi, raw, rotor, site, category)
    value = rotor[mid]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return [_Point(raw, None, STATUS_UNRESOLVED, f"{mid} is not a number")]
    number = float(value)
    low = _try(lo, rotor, site)
    high = _try(hi, rotor, site)
    if isinstance(low, _UnresolvedError) or isinstance(high, _UnresolvedError):
        return [_Point(raw, None, *_miss(low, high))]
    if not _inside(number, match.group("op1"), float(low), match.group("op2"), float(high)):
        return [_Point(mid, None, STATUS_UNRESOLVED, f"{mid} is outside the written bounds")]
    return [_Point(mid, number, STATUS_RUN, "")]


def _interval(lo_expr: str, hi_expr: str, label: str, rotor: Mapping[str, Any],
              site: set[str], category: str) -> list[_Point]:
    low = _try(lo_expr, rotor, site)
    high = _try(hi_expr, rotor, site)
    if isinstance(low, _UnresolvedError) or isinstance(high, _UnresolvedError):
        return [_Point(label, None, *_miss(low, high))]
    if low > high:
        return [_Point(label, None, STATUS_UNRESOLVED, "the range bounds are reversed")]
    found: list[tuple[str, float]] = []
    for name in _ENVELOPE[category]:
        raw = rotor.get(name)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if low - 1e-9 <= value <= high + 1e-9 and not _have(found, value):
            found.append((name, value))
    for expr, value in ((lo_expr, low), (hi_expr, high)):
        if not _have(found, value):
            found.append((expr, float(value)))
    found.sort(key=lambda item: (item[1], item[0]))
    return [_Point(expr, value, STATUS_RUN, "") for expr, value in found]


def _constrained(bound_expr: str, op: str, value_expr: str, rotor: Mapping[str, Any],
                 site: set[str]) -> _Point:
    label = " ".join(value_expr.split())
    value = _try(label, rotor, site)
    if isinstance(value, _UnresolvedError):
        return _Point(label, None, value.status, value.reason)
    bound = _try(bound_expr.strip(), rotor, site)
    if isinstance(bound, _UnresolvedError):
        return _Point(label, None, bound.status, bound.reason)
    outside = value <= bound + 1e-12 if op == "<" else value < bound - 1e-9
    if outside:
        return _Point(label, None, STATUS_UNRESOLVED, f"{label} is outside the written bound")
    return _Point(label, value, STATUS_RUN, "")


def _as_point(expr: str, label: str, rotor: Mapping[str, Any], site: set[str]) -> _Point:
    value = _try(expr, rotor, site)
    if isinstance(value, _UnresolvedError):
        return _Point(label, None, value.status, value.reason)
    return _Point(label, value, STATUS_RUN, "")


def _have(found: Sequence[tuple[str, float]], value: float) -> bool:
    return any(abs(value - have) <= 1e-9 for _, have in found)


def _inside(value: float, op1: str, low: float, op2: str, high: float) -> bool:
    low_ok = value > low + 1e-12 if op1 == "<" else value >= low - 1e-9
    high_ok = value < high - 1e-12 if op2 == "<" else value <= high + 1e-9
    return low_ok and high_ok


def _dedup(points: list[_Point]) -> list[_Point]:
    kept: list[_Point] = []
    seen: set[float] = set()
    exprs: set[str] = set()
    for point in points:
        if point.inflow is not None and point.status == STATUS_RUN:
            if any(abs(point.inflow - have) <= 1e-9 for have in seen):
                continue
            seen.add(point.inflow)
        elif point.expr in exprs:
            continue
        exprs.add(point.expr)
        kept.append(point)
    return kept


def _identify(dlc_id: str, points: list[_Point]) -> list[tuple[str, _Point]]:
    seen: dict[str, int] = {}
    identified: list[tuple[str, _Point]] = []
    for point in points:
        base = f"{dlc_id}@{_SPACE.sub('', point.expr)}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        identified.append((base if count == 1 else f"{base}~{count}", point))
    return identified


def _status(point: _Point, omega: float | None, source: str) -> tuple[str, str]:
    reasons: list[str] = []
    status = STATUS_RUN if point.status == STATUS_RUN else point.status
    if point.status != STATUS_RUN:
        reasons.append(point.reason)
    if omega is None:
        if status == STATUS_RUN:
            status = STATUS_UNRESOLVED
        reasons.append(source)
    elif (status == STATUS_RUN and point.inflow is not None and point.inflow == 0.0
          and omega == 0.0):
        status = STATUS_UNRESOLVED
        reasons.append("inflow speed and rotor speed cannot both be zero")
    return status, "; ".join(reasons)


def _rotor_speed(situation: str, parameters: Mapping[str, Any]) -> tuple[float | None, str]:
    text = situation.lower()
    if "parked" in text:
        return 0.0, "parked"
    if "start-up" in text or "start up" in text:
        return _rpm(parameters, "rotor_speed_min")
    if "transport" in text or "maintenance" in text or "assembly" in text:
        return None, "the rotor file does not give a rotor speed for transport"
    if any(word in text for word in ("emergency", "shutdown", "shut-down", "power production")):
        return _rpm(parameters, "rotor_speed_rated")
    return None, "the row does not name a rotor speed"


def _rpm(parameters: Mapping[str, Any], key: str) -> tuple[float | None, str]:
    raw = parameters.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"{key} is not in the rotor file"
    if raw < 0.0:
        return None, f"{key} is negative"
    return float(raw) * math.pi / 30.0, key


def _outer_shape(rows: Sequence[tuple[float, float, float, str]],
                 hub_radius: float, loss_model: str = "none") -> OuterShape:
    z = tuple(row[0] for row in rows)
    hub = float(hub_radius) if hub_radius > 0.0 else None
    use_extents = loss_model in ("prandtl", "prandtl_buhl") and hub is not None
    return OuterShape(
        z_m=z,
        chord_m=tuple(row[1] for row in rows),
        twist_deg=tuple(row[2] for row in rows),
        aerofoil=tuple(row[3] for row in rows),
        hub_radius_m=hub if use_extents else None,
        tip_radius_m=None if not use_extents else float(z[-1]))


def _solve(shape: OuterShape, polar: Polar, point: _Point, omega: float | None,
           pitch_deg: float, n_blades: int, density: float,
           loss_model: str,
           ) -> tuple[dict[str, Any] | None, str | None, object]:
    """Solve one case. The third item is the ``bem`` stage report."""
    if point.inflow is None or omega is None:
        raise RuntimeError("a run case is missing its operating point")
    operating = OperatingPoint(
        Inflow(speed_m_s=point.inflow, density_kg_m3=density),
        rotor_speed_rad_s=omega, pitch_deg=pitch_deg, n_blades=n_blades)
    with echoing(), collecting() as sink:
        try:
            with stage("bem", "bem"):
                solved = aerodynamic_load_case(
                    shape, operating, polar, loss_model=loss_model)
        except (RuntimeError, ValueError) as exc:
            return None, str(exc), _bem_report(sink.take())
        return _payload(solved), None, _bem_report(sink.take())


def _bem_report(reports: list[StageReport]) -> object:
    folded = fold_reports(reports)
    if "bem" not in folded:
        return 0.0
    return folded["bem"]


def _payload(load: AerodynamicLoadCase) -> dict[str, Any]:
    from ..results.loss_fidelity import summarise_load

    point = load.operating_point
    factor = load.loss_factor
    out: dict[str, Any] = {
        "inflow_m_s": point.inflow.speed_m_s,
        "density_kg_m3": point.inflow.density_kg_m3,
        "rotor_speed_rad_s": point.rotor_speed_rad_s,
        "pitch_deg": point.pitch_deg,
        "n_blades": point.n_blades,
        "z_m": [float(value) for value in load.z_m],
        "lift_n_per_m": [float(value) for value in load.lift_n_per_m],
        "drag_n_per_m": [float(value) for value in load.drag_n_per_m],
        "pitch_moment_nm_per_m": [float(value) for value in load.pitch_moment_nm_per_m],
        "force_x_n_per_m": [float(value) for value in load.force_x_n_per_m],
        "force_y_n_per_m": [float(value) for value in load.force_y_n_per_m],
        "inflow_angle_rad": [float(value) for value in load.inflow_angle_rad],
        "angle_of_attack_rad": [float(value) for value in load.angle_of_attack_rad],
        "axial_induction": [float(value) for value in load.axial_induction],
        "tangential_induction": [float(value) for value in load.tangential_induction],
        "loss_model": load.loss_model,
        "loss_factor": None if factor is None else [float(value) for value in factor],
    }
    if len(load.z_m) >= 2:
        summary = summarise_load(load)
        out["thrust_n"] = summary["thrust_n"]
        out["power_w"] = summary["power_w"]
        out["rotor_thrust_n"] = summary["thrust_n"]
        out["rotor_power_w"] = summary["power_w"]
        out["root_flap_nm"] = summary["root_flap_nm"]
        out["root_edge_nm"] = summary["root_edge_nm"]
    return out


def _placeholders() -> dict[str, Any]:
    site = read_site_file().site
    return {
        "label": PLACEHOLDER,
        "gravity": "existing placeholder site",
        "hydrostatic_pressure": "existing placeholder site",
        "centrifugal": "existing placeholder site",
        "site": {"depth": site.depth, "hub_depth": site.hub_depth, "rho": site.rho,
                 "gravity": site.gravity},
        "site_file": PLACEHOLDER_SITE.name,
    }


def _try(expr: str, rotor: Mapping[str, Any], site: set[str]) -> float | _UnresolvedError:
    try:
        return _eval(expr, rotor, site)
    except _UnresolvedError as exc:
        return exc


def _miss(low: float | _UnresolvedError, high: float | _UnresolvedError) -> tuple[str, str]:
    misses = [item for item in (low, high) if isinstance(item, _UnresolvedError)]
    if len(misses) == 1:
        return misses[0].status, misses[0].reason
    if any(item.status == STATUS_AWAITING_SITE for item in misses):
        status = STATUS_AWAITING_SITE
    else:
        status = STATUS_UNRESOLVED
    reason = misses[0].reason if misses[0].reason == misses[1].reason else (
        f"{misses[0].reason}; {misses[1].reason}")
    return status, reason


def _eval(expr: str, rotor: Mapping[str, Any], site: set[str]) -> float:
    tokens = _tokenize(expr)
    value, pos = _parse_sum(tokens, 0, rotor, site)
    if pos != len(tokens):
        raise _UnresolvedError(STATUS_UNRESOLVED, f"cannot read {expr!r}")
    if not math.isfinite(value):
        raise _UnresolvedError(STATUS_UNRESOLVED, f"{expr} is not finite")
    return value


def _tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    text = expr.strip()
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            raise _UnresolvedError(STATUS_UNRESOLVED, f"cannot read {expr!r}")
        tokens.append(match.group(1))
        pos = match.end()
    if not tokens:
        raise _UnresolvedError(STATUS_UNRESOLVED, "the speed expression is empty")
    return tokens


def _parse_sum(tokens: list[str], pos: int, rotor: Mapping[str, Any], site: set[str],
               ) -> tuple[float, int]:
    value, pos = _parse_product(tokens, pos, rotor, site)
    while pos < len(tokens) and tokens[pos] in "+-":
        op = tokens[pos]
        rhs, pos = _parse_product(tokens, pos + 1, rotor, site)
        value = value + rhs if op == "+" else value - rhs
    return value, pos


def _parse_product(tokens: list[str], pos: int, rotor: Mapping[str, Any], site: set[str],
                   ) -> tuple[float, int]:
    value, pos = _parse_unary(tokens, pos, rotor, site)
    while pos < len(tokens) and (tokens[pos] in "*/" or _implicit(tokens, pos)):
        if tokens[pos] in "*/":
            op = tokens[pos]
            rhs, pos = _parse_unary(tokens, pos + 1, rotor, site)
            if op == "/" and rhs == 0.0:
                raise _UnresolvedError(STATUS_UNRESOLVED, "division by zero")
            value = value * rhs if op == "*" else value / rhs
        else:
            rhs, pos = _parse_unary(tokens, pos, rotor, site)
            value *= rhs
    return value, pos


def _parse_unary(tokens: list[str], pos: int, rotor: Mapping[str, Any], site: set[str],
                 ) -> tuple[float, int]:
    if pos >= len(tokens):
        raise _UnresolvedError(STATUS_UNRESOLVED, "the speed expression is empty")
    if tokens[pos] == "-":
        value, pos = _parse_unary(tokens, pos + 1, rotor, site)
        return -value, pos
    if tokens[pos] == "(":
        value, pos = _parse_sum(tokens, pos + 1, rotor, site)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise _UnresolvedError(STATUS_UNRESOLVED, "a parenthesis is not closed")
        return value, pos + 1
    token = tokens[pos]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
        return _lookup(token, rotor, site), pos + 1
    try:
        return float(token), pos + 1
    except ValueError as exc:
        raise _UnresolvedError(STATUS_UNRESOLVED, f"cannot read {token!r}") from exc


def _implicit(tokens: list[str], pos: int) -> bool:
    token = tokens[pos]
    return token == "(" or token[:1].isdigit() or token[:1].isalpha() or token[:1] == "_"


def _lookup(name: str, rotor: Mapping[str, Any], site: set[str]) -> float:
    if name in site:
        raise _UnresolvedError(STATUS_AWAITING_SITE, f"{name} is a site parameter")
    if name not in rotor or rotor[name] is None:
        raise _UnresolvedError(STATUS_UNRESOLVED, f"{name} is not in the rotor file")
    raw = rotor[name]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _UnresolvedError(STATUS_UNRESOLVED, f"{name} is not a number")
    return float(raw)


def _names(raw: object) -> set[str]:
    if raw is None:
        return set()
    if not isinstance(raw, list):
        raise ValueError("a name list must be a list")
    return {str(item) for item in raw}


def _document(path: Path, label: str) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"the {label} must be a mapping")
    return loaded


def _under(root: Path, path: Path) -> Path:
    root_r = root.resolve()
    resolved = path.resolve()
    if resolved != root_r and root_r not in resolved.parents:
        raise ValueError(f"{path} is outside {root}")
    if not resolved.is_file():
        raise ValueError(f"missing {resolved}")
    return resolved


def _finite(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _num_text(value: float) -> str:
    return format(float(value), ".12g")
