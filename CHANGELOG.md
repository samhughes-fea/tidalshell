# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Work before this file started is
summarised in [docs/status.md](docs/status.md).

## [Unreleased]

### Added

- Rotary added inertia and buoyancy on the in-water rung (`rotation_terms='added_mass'`):
  the strip-heave plates turn on 1d-fem's `rotary_inertia`, and `Buoyancy`,
  `buoyancy_from_kernel` and `gravity_in_b` (`results.added_mass`) hand 1d-fem's
  `hydrostatic` prestress the section weight and the buoyancy at the centroid of the
  kernel's outer-mould-line area (`geometry.blade.oml_areas_b`). The 1d-fem pin moves to
  the merge of 1d-fem #141.

- The shared development standard: tidalshell is the suite's orchestrator. Its
  values are in `.github/standard.yml`, and from them the synced workflows (PR title
  and authorship, labels, the shared tests, release), issue forms, Dependabot,
  community files and the shared `AGENTS.md` and `SECURITY.md` blocks are rendered;
  `SCOPE.md`, `CONTRIBUTING.md`, `RELEASING.md`, `docs/typing.md` and
  `requirements/lint.txt` (#62).

### Changed

- The package version has one home, `__version__` in `src/__init__.py`; `pyproject.toml`
  reads it, and declares the README as the long description (#62).
- `main` is the only working branch; `wind` was merged into it (#60).
- The repository's rules move from `CLAUDE.md` to `AGENTS.md`; commits name the owner
  only, with no co-author trailer (#62).
- `ruff check .` and `mypy` run in CI and are clean: the lint findings are fixed and
  the typing levels are stated, with six modules in a typing backlog (#62).

### Removed

- Blade, material and standards data, the jobs that run named blades, their results
  and the report made from them. The engine now reads private data only from the
  folders that `PRIVATE_DATA_DIR`, `PRIVATE_STANDARDS_DIR` and `PRIVATE_MATERIALS_DIR`
  name, and callers pass blade-specific values (rotor specs, published series, suite
  solver rows) in (docs/setup.md#private-data).
- `pytest.yml`, replaced by the shared `tests.yml` (#62).
