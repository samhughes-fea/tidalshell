"""The package folder src/ is installed as ``tidalshell``; every subpackage must be listed."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_subpackage_is_listed() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    listed = set(cfg["tool"]["setuptools"]["packages"])
    src = ROOT / "src"
    found = {".".join(("tidalshell", *p.parent.relative_to(src).parts))
             for p in src.rglob("__init__.py") if "__pycache__" not in p.parts}
    assert listed == found
