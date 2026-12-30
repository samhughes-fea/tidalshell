"""Suite lock contracts: entry points, vendored stage_log, run header vs manifest."""

from __future__ import annotations

import ast
import importlib
import tomllib
from pathlib import Path

import pytest

from tidalshell.results.run_header import collect_run_header, package_paths, revision_of
from tidalshell.results.suite_manifest import load_suite_manifest, manifest_path

ROOT = Path(__file__).resolve().parents[1]
_SOURCE_FILES = (
    ROOT / "src" / "results" / "limit_states.py",
    ROOT / "src" / "solvers" / "shellfem.py",
    ROOT / "src" / "loads" / "matrix.py",
    ROOT / "src" / "design_loop.py",
)
_SIBLING_ROOTS = frozenset({
    "shell_fem",
    "onedfem",
    "laminate_constitutive_model",
    "anisotropic_section_model",
    "implicit_geometry_kernel",
    "plybook",
    "bem",
    "rotor_dynamics",
})
_STAGE_LOG_CANDIDATES = (
    ("shell-fem", "shell_fem", ("processing", "stage_log.py")),
    ("1d-fem", "onedfem", ("stage_log.py",)),
    ("laminate-constitutive-model", "laminate_constitutive_model", ("stage_log.py",)),
    ("anisotropic-section-model", "anisotropic_section_model", ("stage_log.py",)),
)
_INSTALLABLE = (
    "shell-fem",
    "1d-fem",
    "laminate-constitutive-model",
    "anisotropic-section-model",
    "implicit-geometry-kernel",
    "bem",
    "rotor-dynamics",
    "plybook",
)


def _sibling_entry_points() -> list[tuple[str, str]]:
    """``(module, attribute)`` pairs imported from sibling packages in the suite sources."""
    found: set[tuple[str, str]] = set()
    for path in _SOURCE_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top not in _SIBLING_ROOTS:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    found.add((node.module, alias.name))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _SIBLING_ROOTS:
                        found.add((alias.name, ""))
        # Dynamic import in limit_states._elements
        if path.name == "limit_states.py":
            found.add((
                "onedfem.pre_processing.element_library.linear.beam.zosdt"
                ".euler_bernoulli.linear_euler_bernoulli_3D",
                "LinearEulerBernoulliBeamElement3D",
            ))
    return sorted(found)


def _suite_installed() -> bool:
    try:
        importlib.import_module("shell_fem")
        importlib.import_module("onedfem")
        importlib.import_module("laminate_constitutive_model")
        importlib.import_module("anisotropic_section_model")
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _suite_installed(), reason="suite extra is not installed")
def test_sibling_entry_points_exist_at_locked_commits() -> None:
    locked = load_suite_manifest()
    paths = package_paths(ROOT / "private_data")
    for name in _INSTALLABLE:
        assert name in paths, f"{name} is not importable"
        sha = revision_of(paths[name])
        assert sha == locked[name], f"{name}: found {sha}, locked {locked[name]}"
    for module_name, attr in _sibling_entry_points():
        module = importlib.import_module(module_name)
        if attr:
            assert hasattr(module, attr), f"{module_name}.{attr} is missing"


@pytest.mark.skipif(not _suite_installed(), reason="suite extra is not installed")
def _code_without_docstrings(source: str) -> str:
    """The module's code, docstrings removed: each tool's docstring audit may reword them."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def test_vendored_stage_log_matches_tidalshell() -> None:
    source = ROOT / "src" / "core" / "stage_log.py"
    expected = _code_without_docstrings(source.read_text(encoding="utf-8"))
    for name, module_name, parts in _STAGE_LOG_CANDIDATES:
        module = importlib.import_module(module_name)
        file = getattr(module, "__file__", None)
        assert isinstance(file, str), name
        path = Path(file).resolve().parent.joinpath(*parts)
        assert path.is_file(), f"{name} has no stage_log at {path}"
        actual = _code_without_docstrings(path.read_text(encoding="utf-8"))
        assert actual == expected, f"{name} stage_log code differs from tidalshell"


@pytest.mark.skipif(not _suite_installed(), reason="suite extra is not installed")
def test_run_header_matches_manifest_on_clean_install(tmp_path: Path) -> None:
    locked = load_suite_manifest()
    catalogue = tmp_path / "private_data"
    catalogue.mkdir()
    (catalogue / "catalogue.yaml").write_text("blades: []\n", encoding="utf-8")
    header = collect_run_header(package_paths(catalogue))
    revisions = header["revisions"]
    for name in _INSTALLABLE:
        assert revisions.get(name) == locked[name], (
            f"{name}: header {revisions.get(name)}, locked {locked[name]}")
    for name in _INSTALLABLE:
        assert name not in header["suite_mismatch"]


def test_suite_manifest_lists_every_locked_name() -> None:
    locked = load_suite_manifest()
    doc = tomllib.loads(manifest_path().read_text(encoding="utf-8"))
    packages = set(doc["packages"])
    assert "data" not in doc
    assert packages == {
        "shell-fem", "1d-fem", "laminate-constitutive-model",
        "anisotropic-section-model", "implicit-geometry-kernel", "bem", "rotor-dynamics", "plybook",
    }
    assert set(locked) == packages


def test_pyproject_suite_extra_matches_manifest() -> None:
    locked = load_suite_manifest()
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f"bem.git@{locked['bem']}" in text
    assert f"rotor-dynamics.git@{locked['rotor-dynamics']}" in text
    assert f"shell-fem.git@{locked['shell-fem']}" in text
    assert f"1d-fem.git@{locked['1d-fem']}" in text
    # Other tools declare these by version range and none is on PyPI, so this package names
    # their commits, each once: pip refuses two different URLs for one package.
    project = tomllib.loads(text)["project"]
    deps = [*project["dependencies"], *project["optional-dependencies"]["suite"]]
    for name in ("laminate-constitutive-model", "anisotropic-section-model", "plybook"):
        urls = [dep for dep in deps if dep.startswith(f"{name} ")]
        assert len(urls) == 1 and urls[0].endswith(f"{name}.git@{locked[name]}"), urls
