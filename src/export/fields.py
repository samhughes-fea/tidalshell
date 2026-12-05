"""Nastran fixed-format field formatting (small 8-char and large 16-char fields)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

Field = int | float | str | None


def format_float(value: float, width: int = 8) -> str:
    """Most precise representation of ``value`` that fits ``width`` characters.

    Uses plain decimals or the Nastran exponent form without ``E`` (``1.234-5``).
    """
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"cannot write non-finite value {value!r}")
    if v == 0.0:
        return "0."
    candidates: list[str] = []
    # fixed notation
    int_digits = max(1, math.floor(math.log10(abs(v))) + 1) if abs(v) >= 1 else 0
    sign = 1 if v < 0 else 0
    decimals = width - sign - int_digits - 1
    if decimals >= 0:
        s = f"{v:.{decimals}f}"
        if "." not in s:
            s += "."
        s = s.rstrip("0")
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
        if len(s) <= width and s not in (".", "-.") and float(s) != 0.0:
            candidates.append(s)
    # exponent notation
    for prec in range(width, -1, -1):
        mant, exp = f"{v:.{prec}e}".split("e")
        e = int(exp)
        if "." in mant:
            mant = mant.rstrip("0")
        else:
            mant += "."
        s = f"{mant}{'+' if e >= 0 else '-'}{abs(e)}"
        if len(s) <= width:
            candidates.append(s)
            break
    if not candidates:
        raise ValueError(f"cannot fit {v!r} into {width} characters")
    return min(candidates, key=lambda c: (abs(_parse(c) - v), len(c)))


def _parse(s: str) -> float:
    body = s.lstrip("+-")
    for i, ch in enumerate(body):
        if i > 0 and ch in "+-" and body[i - 1] != "e":
            sign = -1.0 if s.startswith("-") else 1.0
            return sign * float(body[:i]) * 10.0 ** int(body[i:])
    return float(s)


def format_field(value: Field, width: int = 8) -> str:
    if value is None:
        return " " * width
    if isinstance(value, bool):
        raise TypeError("booleans are not Nastran fields")
    if isinstance(value, int):
        s = str(value)
    elif isinstance(value, float):
        s = format_float(value, width)
    else:
        s = str(value)
    if len(s) > width:
        raise ValueError(f"field {s!r} exceeds {width} characters")
    return s.ljust(width) if not isinstance(value, int | float) else s.rjust(width)


def small_card(fields: Sequence[Field]) -> list[str]:
    """Render a card in small-field format with blank-field continuations."""
    name, data = str(fields[0]), list(fields[1:])
    lines = []
    first = name.ljust(8) + "".join(format_field(v) for v in data[:8])
    lines.append(first.rstrip())
    rest = data[8:]
    while rest:
        chunk, rest = rest[:8], rest[8:]
        lines.append((" " * 8 + "".join(format_field(v) for v in chunk)).rstrip())
    return lines


def large_card(fields: Sequence[Field]) -> list[str]:
    """Render a card in large-field format (``NAME*``, 4 fields of 16 per line)."""
    name, data = str(fields[0]), list(fields[1:])
    lines = [(f"{name}*".ljust(8) + "".join(format_field(v, 16) for v in data[:4])).rstrip()]
    rest = data[4:]
    while rest:
        chunk, rest = rest[:4], rest[4:]
        lines.append(("*".ljust(8) + "".join(format_field(v, 16) for v in chunk)).rstrip())
    return lines


def write_lines(handle: object, lines: Iterable[str]) -> None:
    write = handle.write  # type: ignore[attr-defined]
    for line in lines:
        write(line)
        write("\n")
