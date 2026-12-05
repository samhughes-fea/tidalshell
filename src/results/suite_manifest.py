"""The locked suite a reference-rotor run is expected to import.

``suite_manifest.toml`` names every package (and any locked data checkout) and its commit.
The run header records whatever was actually imported; a mismatch is stored on
the header and does not stop the run.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_MANIFEST = Path(__file__).resolve().parents[2] / "suite_manifest.toml"


def manifest_path() -> Path:
    """Path of the locked suite file at the repository root."""
    return _MANIFEST


def load_suite_manifest(path: str | Path | None = None) -> dict[str, str]:
    """Package and data names mapped to their locked commit SHAs."""
    source = Path(path) if path is not None else _MANIFEST
    doc = tomllib.loads(source.read_text(encoding="utf-8"))
    locked: dict[str, str] = {}
    for section in ("packages", "data"):
        block = doc.get(section, {})
        if not isinstance(block, dict):
            raise ValueError(f"suite manifest {section} must be a table")
        for name, sha in block.items():
            if not isinstance(name, str) or not isinstance(sha, str):
                raise ValueError(f"suite manifest {section} entries must be strings")
            if not name or not sha:
                raise ValueError(f"suite manifest {section} has an empty entry")
            locked[name] = sha
    if not locked:
        raise ValueError("suite manifest is empty")
    return locked


def suite_mismatch(
    revisions: Mapping[str, str],
    expected: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str | None]]:
    """Names whose found revision differs from the lock, or that are missing.

    A package that is not installed contributes ``found: null``. An installed
    package that is not in the lock is ignored: the lock is the expected set,
    not a census of every import.
    """
    locked = dict(expected) if expected is not None else load_suite_manifest()
    found = {name: sha for name, sha in revisions.items() if isinstance(sha, str)}
    mismatched: dict[str, dict[str, str | None]] = {}
    for name, sha in locked.items():
        actual = found.get(name)
        if actual != sha:
            mismatched[name] = {"expected": sha, "found": actual}
    return mismatched


def attach_suite_mismatch(header: dict[str, Any],
                          expected: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a copy of ``header`` with ``suite_mismatch`` filled from the lock.

    An empty mismatch is stored as an empty object so a dump always shows the
    comparison was made.
    """
    revisions = header.get("revisions", {})
    if not isinstance(revisions, dict):
        raise ValueError("run header revisions must be an object")
    out = dict(header)
    out["suite_mismatch"] = suite_mismatch(revisions, expected)
    return out
