"""Checkout facts stored on a matrix run.

This is the run header: Python, the CPU count, a git SHA for each package
the run imported, and the recorded model block (beam theory, section source,
shell kinematics, loss model, rotation terms). A package with no checkout and
no recorded install commit is omitted. The header is compared to
:mod:`tidalshell.results.suite_manifest`; a mismatch is recorded and does not
stop the run. It is not a timed stage and not a limit-state result.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..model_options import ModelOptions
from .suite_manifest import attach_suite_mismatch


def collect_run_header(packages: Mapping[str, str | Path],
                       options: ModelOptions | None = None) -> dict[str, Any]:
    """Build the header from package paths, the suite lock, and selected model rungs.

    ``packages`` maps a package name to a file or directory inside that
    package. A path that is not a git checkout and not an installed VCS
    record contributes nothing. ``suite_mismatch`` lists every locked name
    whose found revision differs or is absent. ``options`` defaults to today's
    production rungs. The recorded ``model`` block names the selected rung, its
    role (default or labelled variant), and the rungs the suite holds.
    """
    revisions: dict[str, str] = {}
    for name, path in packages.items():
        if not isinstance(name, str) or not name:
            continue
        sha = revision_of(path)
        if sha:
            revisions[name] = sha
    count = os.cpu_count()
    chosen = options if options is not None else ModelOptions()
    return attach_suite_mismatch({
        "python": sys.version.split()[0],
        "cpu_count": None if count is None else int(count),
        "revisions": revisions,
        "model": chosen.record(),
    })


def package_paths(reference_root: str | Path) -> dict[str, Path]:
    """Paths of the packages a reference-rotor run imports, plus data checkouts."""
    import importlib

    found: dict[str, Path] = {
        "tidalshell": Path(__file__).resolve(),
        "private-data": Path(reference_root),
    }
    materials = _materials_root()
    if materials is not None:
        found["private-materials"] = materials
    modules = (
        ("shell-fem", "shell_fem"),
        ("1d-fem", "onedfem"),
        ("laminate-constitutive-model", "laminate_constitutive_model"),
        ("implicit-geometry-kernel", "implicit_geometry_kernel"),
        ("anisotropic-section-model", "anisotropic_section_model"),
        ("bem", "bem"),
        ("rotor-dynamics", "rotor_dynamics"),
        ("plybook", "plybook"),
    )
    for name, module in modules:
        try:
            imported = importlib.import_module(module)
        except ImportError:
            continue
        file = getattr(imported, "__file__", None)
        if isinstance(file, str):
            found[name] = Path(file)
    return found


def _materials_root() -> Path | None:
    env = os.environ.get("PRIVATE_MATERIALS_DIR")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[2] / "private_materials")
    for path in candidates:
        if (path / "README.md").is_file() or (path / "material_library").is_dir():
            return path
    return None


def revision_of(path: str | Path) -> str | None:
    """The git SHA at ``path``, or the install record's commit when that is all there is.

    A wheel under ``site-packages`` uses the install record first: walking up from
    a venv inside another checkout must not pick that outer repository's HEAD.
    """
    start = Path(path)
    if _under_site_packages(start):
        installed = _installed_sha(start)
        if installed:
            return installed
    sha = _git_sha(start)
    if sha:
        return sha
    return _installed_sha(start)


def _under_site_packages(start: Path) -> bool:
    path = start.resolve()
    return any(part == "site-packages" for part in path.parts)


def _git_sha(start: Path) -> str | None:
    path = start.resolve()
    if path.is_file():
        path = path.parent
    for directory in (path, *path.parents):
        if directory.name == "site-packages":
            return None
        marker = directory / ".git"
        if marker.exists():
            return _read_head(marker, directory)
    return None


def _read_head(marker: Path, worktree: Path) -> str | None:
    git = marker if marker.is_dir() else _git_dir(marker, worktree)
    if git is None:
        return None
    head = git / "HEAD"
    if not head.is_file():
        return None
    value = head.read_text(encoding="utf-8", errors="replace").strip()
    found = _sha(value)
    if found:
        return found
    if not value.startswith("ref:"):
        return None
    ref = value.split(":", 1)[1].strip()
    loose = git / ref
    if loose.is_file():
        return _sha(loose.read_text(encoding="utf-8", errors="replace"))
    packed = git / "packed-refs"
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#") or line.startswith("^"):
            continue
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref:
            return _sha(parts[0])
    return None


def _git_dir(marker: Path, worktree: Path) -> Path | None:
    if not marker.is_file():
        return None
    text = marker.read_text(encoding="utf-8", errors="replace").strip()
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (worktree / gitdir).resolve()
    return gitdir if gitdir.is_dir() else None


def _installed_sha(start: Path) -> str | None:
    path = start.resolve()
    if path.is_file():
        path = path.parent
    for directory in (path, *path.parents):
        if directory.name != "site-packages":
            continue
        package = path.relative_to(directory).parts[0]
        names = {package, package.replace("_", "-")}
        for info in directory.glob("*.dist-info"):
            stem = info.name.split("-", 1)[0]
            if stem not in names:
                continue
            url = info / "direct_url.json"
            if not url.is_file():
                continue
            try:
                doc = json.loads(url.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            vcs = doc.get("vcs_info") if isinstance(doc, dict) else None
            commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
            if isinstance(commit, str):
                return _sha(commit)
        return None
    return None


def _sha(text: str) -> str | None:
    value = text.strip()
    lowered = value.lower()
    if 4 <= len(lowered) <= 64 and all(character in "0123456789abcdef" for character in lowered):
        return value
    return None
