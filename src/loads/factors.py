"""Partial safety factors read from the design standards database's factor tables.

A DLC template names its standard's table with a top-level ``factors:`` key
(``design_load_cases/factors/<standard>.yaml``, format ``psf-table@1`` after any
``<namespace>/`` prefix).
This module reads that table and picks the load factor a template row needs. It holds
no factor of any standard: every number comes from the table.

A row is chosen as the table's README says. The query names the limit state, the
safety class and the load (``unfavourable`` unless told otherwise), and, where the
standard has them, the load category and the load factor set. A table row matches when
each key it carries agrees with the query (a list matches any of its entries); a key the
query leaves open matches every value. A row
limited to one component (``applies_to``) or one named situation, an optional formula,
and a row without a plain ``value`` are not picked unless the template row names it with
``gamma_f: <id>``. A row with ``dlcs`` wins for those DLCs; it never applies to others.
When no single row is left, the reason is returned and no factor is guessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

#: the table format this reader understands
SCHEMA = "psf-table@1"
#: keys a query may set, in the order a reason lists them
_QUERY_KEYS = ("limit_state", "safety_class", "load", "load_category", "set")


@dataclass(frozen=True)
class LoadFactor:
    """One load factor row of a table: its ``id``, ``value`` and ``clause``."""

    id: str
    value: float
    clause: str
    note: str = ""


@dataclass(frozen=True)
class FactorTable:
    """A standard's partial safety factor table, as read."""

    path: Path
    standard: str
    load_factors: tuple[Mapping[str, Any], ...]

    def by_id(self, factor_id: str) -> LoadFactor:
        for row in self.load_factors:
            if str(row.get("id")) == factor_id:
                return _factor(row)
        raise ValueError(f"{self.path.name} has no load factor {factor_id!r}")


def read_factor_table(template: Mapping[str, Any], template_path: str | Path,
                      root: str | Path | None = None) -> FactorTable:
    """The table a template names under ``factors:``, relative to the template file.

    ``root`` is the design standards checkout; when given, the table must lie in it.
    """
    pointer = template.get("factors")
    if not isinstance(pointer, str) or not pointer:
        raise ValueError("the template names no partial safety factor table")
    path = (Path(template_path).parent / pointer).resolve()
    if root is not None:
        top = Path(root).resolve()
        if top not in path.parents:
            raise ValueError(f"{pointer} is outside {root}")
    if not path.is_file():
        raise ValueError(f"missing factor table {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} must be a mapping")
    if str(loaded.get("schema", "")).rsplit("/", 1)[-1] != SCHEMA:
        raise ValueError(f"{path.name} is not a {SCHEMA} table")
    rows = loaded.get("load_factors")
    if not isinstance(rows, list) or not all(isinstance(r, dict) and r.get("id")
                                             for r in rows):
        raise ValueError(f"{path.name} needs a load_factors list of rows with ids")
    standard = loaded.get("standard") or {}
    name = str(standard.get("id", "")) if isinstance(standard, dict) else str(standard)
    return FactorTable(path, name, tuple(rows))


def ultimate_limit_state(row: Mapping[str, Any]) -> str | None:
    """The ultimate limit state a template row is checked in, or None for fatigue only.

    IEC-style rows give ``analysis`` (``U`` ultimate, ``F`` fatigue); DNV-style rows give
    ``limit_state`` (one or a list, e.g. ``[ULS, FLS]``).
    """
    states = row.get("limit_state")
    if states is not None:
        names = [str(s) for s in (states if isinstance(states, list) else [states])]
        ultimate = [s for s in names if s != "FLS"]
        return ultimate[0] if ultimate else None
    analysis = row.get("analysis")
    if analysis == "U":
        return "ULS"
    return None


def load_factor(table: FactorTable, row: Mapping[str, Any], *,
                safety_class: str | None = None, load: str = "unfavourable",
                load_category: str | None = None, factor_set: str | None = None,
                ) -> LoadFactor | str:
    """The load factor of template ``row``, or the reason there is none.

    ``safety_class`` defaults to the row's ``class`` (or ``safety``); a ``*`` there
    means any class. A ``gamma_f`` id on the row names the factor directly.
    """
    named = row.get("gamma_f")
    if isinstance(named, str) and named:
        return table.by_id(named)
    limit = ultimate_limit_state(row)
    if limit is None:
        return "fatigue only: no ultimate load factor"
    klass = safety_class
    if klass is None:
        raw = row.get("class", row.get("safety"))
        klass = None if raw in (None, "*") else str(raw)
    query = {"limit_state": limit, "safety_class": klass, "load": load,
             "load_category": load_category, "set": factor_set}
    dlc = str(row.get("id", ""))
    general: list[Mapping[str, Any]] = []
    specific: list[Mapping[str, Any]] = []
    for candidate in table.load_factors:
        if not _eligible(candidate) or not _matches(candidate, query):
            continue
        dlcs = candidate.get("dlcs")
        if dlcs is None:
            general.append(candidate)
        elif dlc in [str(d) for d in dlcs]:
            specific.append(candidate)
    found = specific or general
    if len(found) == 1:
        return _factor(found[0])
    asked = ", ".join(f"{k} {v}" for k, v in query.items() if v is not None)
    if not found:
        return f"{table.path.name} has no load factor for DLC {dlc} ({asked})"
    ids = ", ".join(str(c["id"]) for c in found)
    return (f"{table.path.name} gives {len(found)} load factors for DLC {dlc} ({asked}): "
            f"{ids}; name the safety class, load category or set")


def _eligible(row: Mapping[str, Any]) -> bool:
    if row.get("optional") or "value" not in row:
        return False
    return "applies_to" not in row and "situation" not in row


def _matches(row: Mapping[str, Any], query: Mapping[str, str | None]) -> bool:
    for key in _QUERY_KEYS:
        if key not in row:
            continue
        wanted = query.get(key)
        have = row[key]
        values = [str(v) for v in have] if isinstance(have, list) else [str(have)]
        if wanted is None:
            continue  # several rows left then: the reason names them
        if wanted not in values:
            return False
    return True


def _factor(row: Mapping[str, Any]) -> LoadFactor:
    value = row.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"load factor {row.get('id')!r} has no plain value")
    return LoadFactor(str(row["id"]), float(value), str(row.get("clause", "")),
                      str(row.get("note", "")))


def describe(factors: Sequence[LoadFactor]) -> list[dict[str, Any]]:
    """Plain rows for a report."""
    return [{"id": f.id, "value": f.value, "clause": f.clause} for f in factors]
