"""Design load case templates: reading a template and expanding a row's inflows.

A template is one standard's DLC table from the design-standard tables
(``PRIVATE_STANDARDS_DIR``). :func:`read_template` reads one, :func:`template_rows`
lists its rows, and :func:`inflow_points` expands the inflows a row writes, exactly
as :func:`tidalshell.loads.matrix.run_dlc_matrix` does. This module imports nothing
from the rest of :mod:`tidalshell.loads`, so the matrix and the wind and tidal case
builders can all use it without an import cycle.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..results.matrix_run import STATUS_AWAITING_SITE, STATUS_RUN, STATUS_UNRESOLVED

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


_TOKEN = re.compile(
    r"\s*([A-Za-z_][A-Za-z0-9_]*|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+\-*/()])")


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


def _schema(document: Mapping[str, Any]) -> str:
    """The schema name after any ``<namespace>/`` prefix, e.g. ``dlc-template@1``."""
    return str(document.get("schema", "")).rsplit("/", 1)[-1]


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


def _num_text(value: float) -> str:
    return format(float(value), ".12g")
