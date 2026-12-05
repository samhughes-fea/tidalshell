"""OpenFAST input files: ``value  Key  - description`` lines, edited by key.

A case changes a few inputs of a base deck. :class:`InputFile` edits one file;
:meth:`InputFile.write` saves it elsewhere with every quoted path that names an existing file
or directory relative to the original made absolute, so the copy keeps referencing the
unchanged inputs of the base deck.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

_QUOTED = re.compile(r'"([^"]*)"')


def _format(value: object) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value if value.startswith('"') or value.lower() == "default" else f'"{value}"'
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


class InputFile:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.lines = self.path.read_text(encoding="latin-1").splitlines()

    def _find(self, key: str) -> int:
        for i, ln in enumerate(self.lines):
            tok = ln.split()
            if len(tok) >= 2 and tok[0] != "!" and self._key_of(ln) == key:
                return i
        raise KeyError(f"{self.path.name}: no input {key!r}")

    @staticmethod
    def _key_of(line: str) -> str | None:
        s = line.strip()
        if s.startswith('"'):  # quoted value: key follows the closing quote
            end = s.find('"', 1)
            rest = s[end + 1:].split() if end > 0 else []
        else:
            rest = s.split()[1:]
        return rest[0] if rest else None

    def get(self, key: str) -> str:
        s = self.lines[self._find(key)].strip()
        return s[: s.find('"', 1) + 1] if s.startswith('"') else s.split()[0]

    def set(self, key: str, value: object) -> InputFile:
        i = self._find(key)
        line = self.lines[i]
        rest = line[line.find(key):]
        self.lines[i] = f"{_format(value):>14s}   {rest}"
        return self

    def add_outputs(self, names: Iterable[str], section: str = "OutList") -> InputFile:
        """Append channel names to an output list (before its closing ``END``)."""
        start = next(i for i, ln in enumerate(self.lines) if section in ln.split())
        end = next(i for i in range(start + 1, len(self.lines))
                   if self.lines[i].strip().upper().startswith("END"))
        have = {_QUOTED.findall(ln)[0] for ln in self.lines[start + 1:end]
                if _QUOTED.findall(ln)}
        new = [f'"{n}"' for n in names if n not in have]
        self.lines[end:end] = new
        return self

    def write(self, target: str | Path) -> Path:
        target = Path(target).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        base = self.path.parent

        def absolute(m: re.Match[str]) -> str:
            ref = m.group(1)
            if not ref or Path(ref).is_absolute():
                return m.group(0)
            cand = (base / ref).resolve()
            return f'"{cand}"' if cand.exists() else m.group(0)

        target.write_text("\n".join(_QUOTED.sub(absolute, ln) for ln in self.lines) + "\n",
                          encoding="latin-1")
        return target
