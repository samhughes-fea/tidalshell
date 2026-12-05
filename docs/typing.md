# Typing

mypy checks `src/` in CI (`mypy`, settings in `pyproject.toml`), at the levels of the
shared [typing standard](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/typing.md).

| Modules | Level | Settings |
|---|---|---|
| everything not listed below | 3, strict | `strict = true`, less `disallow_any_generics` (bare `np.ndarray` and `dict` allowed), `warn_return_any` and `warn_unused_ignores` |
| `geometry.blade`, `results.commercial_rows`, `results.limit_state_reports`, `results.limit_states`, `results.reference_rotors`, `results.section_recovery` | backlog | `ignore_errors`: they fail even level 1 (about 140 errors, mostly `None` not narrowed before `.get` or arithmetic) |

## Next steps

1. Empty the backlog, one module per pull request: narrow the optional values and
   annotate, then delete the module from the backlog override. The list never grows;
   a new module is written at level 3.
2. Then turn `disallow_any_generics` back on, subpackage by subpackage (about 140
   bare generics, in `results/` and `solvers/`).

The lint job installs only [requirements/lint.txt](../requirements/lint.txt), so the
suite's own packages (not on PyPI) are seen as `Any` there; a full install
(`CONTRIBUTING.md`) checks against their real types, and both must pass.
