# Contributing

The rules are in [AGENTS.md](AGENTS.md) and the shared standard in the
[development guidelines](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards):
branch from `main`, work through a pull request with a Conventional Commit title
(the scopes are in [.github/standard.yml](.github/standard.yml)), one concern per
pull request, and a `CHANGELOG.md` line under `## [Unreleased]` ending with the PR
number. Label it with one type and its areas.

## Checks

CI runs the same checks (`tests.yml`, the shared test workflow):

```bash
sudo apt-get install libgeos-dev libglu1-mesa      # or the platform's equivalents
git submodule update --init external/implicit-geometry-kernel
pip install -e external/implicit-geometry-kernel "shapely==2.2.0"
pip install -e ".[dev,suite,windio]"
pip install -r requirements/lint.txt
ruff check .                    # lint (pinned ruff)
mypy                            # typecheck (pinned mypy; levels in docs/typing.md)
pytest -q                       # the suite, not marked slow; pytest -m slow for the rest
python -m build                 # sdist and wheel
python -m twine check --strict dist/*
```

A pull request runs the fast lane (tests not marked slow, Python 3.11);
label it `full-ci` for every test on 3.11 and 3.12, as a kernel pin should be. The slow
tests are in `tests/slow_tests.txt` and marked in the files. To run the suite in parallel as
CI does, set `OPENBLAS_NUM_THREADS=1` and use `pytest -n auto --dist loadgroup`, which keeps
the tests that share a blade mesh on one worker.

## The shared files

`.github/workflows/`, the issue forms, the pull request template,
`.github/dependabot.yml`, `CODE_OF_CONDUCT.md` and the marked blocks of `AGENTS.md`
and `SECURITY.md` come from the standard. This repository is not in the standard's repos.yml, so the
standard's sync does not reach it: re-render them from
[.github/standard.yml](.github/standard.yml) when the standard releases a version
([repo-profile](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/repo-profile.md#a-repository-not-in-reposyml)).
