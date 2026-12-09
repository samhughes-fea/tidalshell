"""Find reference blade files in a reference-blades checkout.

The lookup is the one reference-blades' ``RULES.md`` defines for its consumers:
``REFERENCE_BLADES_DIR`` first, then a git-ignored ``reference_blades/`` at the root of
this repository. Without a checkout the studies here stop with
:class:`ReferenceBladesUnavailableError`, and their tests skip.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class ReferenceBladesUnavailableError(FileNotFoundError):
    """No reference-blades checkout on this machine."""


def reference_blades_file(relpath: str, repo_root: Path = REPO_ROOT) -> Path:
    """``relpath`` (e.g. ``wind/iea15/derived/sections/precomp/precomp_sections.json``) in
    the checkout."""
    env = os.environ.get("REFERENCE_BLADES_DIR")
    root = Path(env) if env else repo_root / "reference_blades"
    path = root / relpath
    if not path.is_file():
        raise ReferenceBladesUnavailableError(
            f"{relpath} needs reference-blades: clone it to {repo_root / 'reference_blades'} "
            "or set REFERENCE_BLADES_DIR"
        )
    return path
