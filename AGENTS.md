# tidalshell: rules for agents and contributors

<!-- guidelines:start (shared development standard 0.2.1; edit it there, not here) -->
## Shared rules

These rules hold in every tool repository. The full standard, with the reason
for each rule, is in the [development guidelines](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards). The rules under
"Hard rules" below this block are this repository's own.

1. **Read before changing.** `AGENTS.md`, `SCOPE.md`, then the plan doc, if the
   repository has one (its `AGENTS.md` names it).
2. **Work through pull requests.** `main` is protected. One concern per pull
   request; the title is a Conventional Commit ([commits](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/commits.md)) and
   becomes the squash commit.
3. **Keep the plan doc current.** Update its status in the same pull request as
   the work, so anyone can resume from the repository alone.
4. **No private data.** Never commit confidential inputs; never name a private
   project ([data-and-security](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/data-and-security.md)).
5. **Generic source.** `src/` and `tests/` never name or special-case a downstream
   project.
6. **Deprecate before removing** ([api-stability](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/api-stability.md)).
7. **Golden numbers move only on purpose**, with the `golden-change` label and the
   reason in the changelog ([testing](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/testing.md#golden-numbers)).
8. **Never remove `needs-decision`.** Only the maintainer settles a decision.
   Record a lasting one in `docs/decisions/`.
9. **Releases follow the workflow.** Agents prepare release pull requests; merging
   one is the release ([releasing](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/releasing.md)). Never push or move a tag.
10. **Label everything**: one type, its areas, any flag, using only labels
    that exist; never create one ([labels](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/labels.md)).
11. **Example figures are committed** and embedded in the example README; commit a
    regenerated PNG only when the example's subject changed
    ([documentation](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/documentation.md#figures)).
12. **Re-run only what failed.** After a failing check, re-run that check while
    fixing it; run everything again before asking for review.
13. **Commit as the owner.** Set git's author to the repository owner and add no
    co-author trailer, session link or generated-by line
    ([commits](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/commits.md#authorship)).

This repository's plan doc is `docs/status.md`.
<!-- guidelines:end -->

Read this before changing the repository. It applies to people and to coding
agents alike. [SCOPE.md](SCOPE.md) says what belongs here;
[CONTRIBUTING.md](CONTRIBUTING.md) lists the checks. New machine: start with
[docs/setup.md](docs/setup.md) and `python scripts/check_tools.py`.

## Hard rules

These are this repository's own rules, numbered on from the shared ones above.

14. **Root-cause fixes only.** Never mask a failure (loosened tolerances, clamps,
    epsilon nudges, swallowed errors) unless the "nudge" is the principled rule and
    is explained. Diagnose which elements or cases fail and why before changing
    code; say what the cause was.
15. **BECAS is licensed (signed DTU agreement).** Never commit, push, upload or
    publish BECAS source, docs, examples or its input/output files, and never copy
    its code into tidalshell. It stays in `tools/` (git-ignored; `.gitignore` also
    blocks `**/BECAS*/`, `**/becas/`, `**/becas_*/`, `*.becas`). Our own BECAS
    writer/reader lives in anisotropic-section-model (G-0024) and tidalshell imports
    it; run BECAS locally via MATLAB. Check
    `git ls-files | grep -i becas` before committing section-analysis work. Results
    computed with BECAS cite Blasques & Stolpe (2012).
16. **Work in isolation from private sibling packages:** do not import or copy
    them, and do not name them here.
17. **The kernel's shell and solid meshes are the production meshes** (kernel
    decision 0049). Gmsh is the comparison remesher of that same geometry (`kernel_mesh=False`). The station-network blade geometry is
    gone. Solvers and XFOIL are external tools. SOLID OOP with ABCs and dependency
    injection through the composition root `src/app.py`. Keep the kernel general:
    blade vocabulary belongs in domain adapters.
18. **No private data, and no results from it.** This repository is public. Blade
    definitions, their primary sources and published results, material data and
    design-standard tables live in private databases, read at run time from the
    checkouts that `PRIVATE_DATA_DIR`, `PRIVATE_STANDARDS_DIR` and
    `PRIVATE_MATERIALS_DIR` name (`src/io/private_data.py`). Never commit a checkout,
    a submodule, copies of their files, or numbers computed from them (results,
    golden values, report tables): studies on private data and their results live
    in a private project. Never name the private repositories or blades in code,
    tests, docs, commits or pull requests; tests use synthetic inputs, or skip
    without the private data. Never BECAS documents, and nothing whose terms forbid
    redistribution (those stay in `tools/`). Never invent or estimate published
    values: if a number is not available, say so.
19. **Suite boundaries.** tidalshell is the orchestrator. Before adding code here,
    check [docs/boundaries.md](docs/boundaries.md): geometry, laminates, ply books,
    sections, beams, shells, BEM and rotor assembly belong in their tool
    repositories, and blade or material data in the databases. A gap in a tool is
    filed and fixed in that tool, not copied here.
    [repos.toml](repos.toml) is the registry of roles and boundaries; change it and
    the doc together.
20. **Tools are pinned by release tag.** A tool moves its pin here only after it is
    released; until a needed change is released, the pin is a commit on the tool's
    `main` with a comment naming the change. Bump a pin in `pyproject.toml`,
    [suite_manifest.toml](suite_manifest.toml) and [docs/setup.md](docs/setup.md)
    together.
21. **Keep `docs/status.md` current.** It is the engine's plan doc: done, in
    progress, to do (in order), the owner's decisions and decisions waiting on the
    owner. Update it in every pull request that finishes or starts a piece of work.
    It records the engine only; the status of studies on private data is kept with
    those studies.

## Standing basis

* Buckling: Abaqus (owner's decision; MYSTRAN v19 has no composite buckling,
  CalculiX's SPOOLES fails on the whole blade); CalculiX with PARDISO later as the
  open cross-check.
* Reference files: before a file's beam properties are used as a reference, check
  them against its own layup, and record problems with the study that found them.
* **Wall shells: skin and spar/box on one mid-surface** (owner 2026-11-05). Standing
  standard: the skin is the base laminate; spar caps / box layers are partitions or
  overlapping arc layers on that same wall; one loft, one combined CLT stack. Do not
  model skin and cap as separate shells tied at the interface (study-only).
  Justification: co-cured wall kinematics; matches windIO / NuMAD / PreComp / Bir;
  far easier for every reference adapter; a 2D study found the split and combined
  models within 1 % (median) on EI_flap and GJ. Web junctions may still use shared
  nodes or RBE3; those are not a bonded skin–cap interface.

## Practicalities

* `main` is the only long-lived branch; branch from it and open pull requests
  against it.
* Run large FE solves one at a time (several GB each). SuperLU `INFO` > matrix size
  = out of memory. Solver timeouts kill the process tree
  (`tidalshell.solvers.runner`).
* Layout: the package folder is `src/`, installed and imported as `tidalshell`
  (`package-dir` in `pyproject.toml`). Imports inside `src/` are relative; tests and
  scripts import `tidalshell.…`. A new subpackage goes in pyproject's `packages`
  list (`tests/test_packaging.py` checks it).
* `ruff check .` and `mypy` must stay clean (the `tests` workflow runs both); the
  typing levels and backlog are in [docs/typing.md](docs/typing.md). Windows:
  scripts that spawn workers must guard `if __name__ == "__main__"`.
* Write multi-line edit scripts to files rather than shell heredocs containing
  apostrophes.
