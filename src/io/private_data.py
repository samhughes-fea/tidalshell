"""Where private input data is found: two settings, no repository names.

tidalshell is public; the blade definitions, published results and design-standard
tables it runs on are private and live outside it. A run points at them with:

* ``PRIVATE_DATA_DIR``: the blade catalogue (a folder with ``catalogue.yaml``;
  each blade has a ``folder`` relative to it).
* ``PRIVATE_STANDARDS_DIR``: the design-standard tables (DLC templates under
  ``design_load_cases/<category>/<template>.yaml`` and factor tables).

Without a setting, a gitignored ``private_data/`` (or ``private_standards/``)
folder in this checkout is used when it exists. Nothing is ever downloaded.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]


def _root(env: str, local: str) -> Path | None:
    value = os.environ.get(env)
    if value:
        path = Path(value).expanduser()
        return path if path.is_dir() else None
    path = _REPO / local
    return path if path.is_dir() else None


def private_data_root() -> Path | None:
    """The blade catalogue folder (``PRIVATE_DATA_DIR``), or ``None``."""
    return _root("PRIVATE_DATA_DIR", "private_data")


def private_standards_root() -> Path | None:
    """The design-standard tables folder (``PRIVATE_STANDARDS_DIR``), or ``None``."""
    return _root("PRIVATE_STANDARDS_DIR", "private_standards")


def blade_folder(root: Path, blade: str) -> Path | None:
    """A blade's folder from ``catalogue.yaml`` under ``root``, or ``None``."""
    catalogue = root / "catalogue.yaml"
    if not catalogue.is_file():
        return None
    data = yaml.safe_load(catalogue.read_text(encoding="utf-8")) or {}
    entry = (data.get("blades") or data).get(blade) if isinstance(data, dict) else None
    if not isinstance(entry, dict) or "folder" not in entry:
        return None
    return root / str(entry["folder"])
