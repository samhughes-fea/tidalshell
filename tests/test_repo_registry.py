"""repos.toml: every repository has a valid role and imports point one way only."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = {"guideline", "orchestrator", "tool", "database"}


def _repos() -> dict[str, dict]:
    return tomllib.loads((ROOT / "repos.toml").read_text(encoding="utf-8"))["repos"]


def test_every_repo_has_a_known_role_and_boundaries() -> None:
    for name, entry in _repos().items():
        assert entry["role"] in ROLES, name
        assert entry["summary"], name
        assert entry["owns"], name
        assert entry["never"], name


def test_one_orchestrator() -> None:
    assert [n for n, e in _repos().items() if e["role"] == "orchestrator"] == ["tidalshell"]


def test_only_code_repos_import_and_only_tools() -> None:
    repos = _repos()
    for name, entry in repos.items():
        imports = entry.get("imports", [])
        if entry["role"] in {"guideline", "database"}:
            assert "imports" not in entry, name
        for target in imports:
            assert target in repos, (name, target)
            assert repos[target]["role"] == "tool", (name, target)


def test_imports_point_one_way() -> None:
    repos = _repos()
    graph = {name: set(entry.get("imports", [])) for name, entry in repos.items()}

    def reaches(start: str, goal: str, seen: set[str]) -> bool:
        for nxt in graph[start]:
            if nxt == goal or (nxt not in seen and reaches(nxt, goal, seen | {nxt})):
                return True
        return False

    for name in graph:
        assert not reaches(name, name, {name}), f"import cycle through {name}"


def test_suite_manifest_entries_are_registered() -> None:
    manifest = tomllib.loads((ROOT / "suite_manifest.toml").read_text(encoding="utf-8"))
    repos = _repos()
    known = set(repos) | {a for e in repos.values() for a in e.get("aliases", [])}
    for section in ("packages", "data"):
        for name in manifest.get(section, {}):
            assert name in known, f"{name} in suite_manifest.toml is not in repos.toml"


def test_manifest_sections_match_roles() -> None:
    manifest = tomllib.loads((ROOT / "suite_manifest.toml").read_text(encoding="utf-8"))
    repos = _repos()
    by_alias = {a: n for n, e in repos.items() for a in [n, *e.get("aliases", [])]}
    for name in manifest["packages"]:
        assert repos[by_alias[name]]["role"] == "tool", name
    for name in manifest.get("data", {}):
        assert repos[by_alias[name]]["role"] == "database", name


def test_no_private_repository_is_registered() -> None:
    for name, entry in _repos().items():
        if name != "tidalshell":
            assert entry["private"] is False, name


def test_frames_are_defined_by_tools() -> None:
    data = tomllib.loads((ROOT / "repos.toml").read_text(encoding="utf-8"))
    repos = data["repos"]
    frames = data["frames"]
    assert set(frames) == {"R", "B", "S", "S'", "C", "E", "M", "beam-axis"}
    for frame, owner in frames.items():
        assert owner in repos, (frame, owner)
        assert repos[owner]["role"] == "tool", (frame, owner)
