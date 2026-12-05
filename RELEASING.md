# Releasing

Releases follow the shared
[releasing standard](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/releasing.md):

1. Release the tools first. tidalshell pins each tool by release tag, so a tool
   change it needs is released in the tool, and the pin here moves in a pull
   request of its own (`pyproject.toml`, `suite_manifest.toml` and
   `docs/setup.md` together).
2. Open a pull request titled `chore(release): prepare X.Y.Z` that dates the
   `## [Unreleased]` heading of [CHANGELOG.md](CHANGELOG.md) and sets
   `__version__` in `src/__init__.py`.
3. Merge it. `release.yml` tags `vX.Y.Z` on that commit and makes the GitHub
   release with the sdist and wheel. Nobody pushes a tag by hand.

The package is not published to PyPI.
