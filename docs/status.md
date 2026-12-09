# Status and roadmap

The engine's plan doc (AGENTS.md rule 21): what is done, what is in progress, what is
next, and the decisions behind it. It records the engine only. Studies that run the
engine on private blade data keep their own status with those studies.

Last updated: 2026-12-05.

## Goal

A composite shell finite-element model of rotor blades (tidal and wind), built from a
parametric geometry kernel, that every solver of the suite and the external codes take
from the same geometry and laminates, so their results can be compared one to one.

## Done

* Geometry from the implicit geometry kernel (submodule), conformal shell meshes, ply
  footprints and one combined wall stack per element.
* Solver decks and runners for Nastran, MYSTRAN, CalculiX and Abaqus, and the
  production path through shell-fem; ply stress recovery and failure criteria.
* Tidal and wind loads: BEM/XFOIL pressures, design load case matrices from templates
  (read from `PRIVATE_STANDARDS_DIR`), load envelopes, OpenFAST drivers.
* windIO (v1 and v2) readers and arc-layered wall models.
* Benchmark matrix, result records, limit-state reports and run headers.
* The shared development standard (synced workflows, AGENTS.md, SCOPE.md).
* The public engine split (2026-12-05): blade, material and standards data, and the
  jobs and results that use them, moved out of this repository; the engine reads
  private data only through `PRIVATE_DATA_DIR`, `PRIVATE_STANDARDS_DIR` and
  `PRIVATE_MATERIALS_DIR` ([setup](setup.md#private-data)).

## In progress

* **Beam against shell studies moved here (2026-12-09, G-0024/G-0026).** The cross-tool
  comparisons of 1d-fem against shell-fem are in `benchmarks/beam_vs_shell/`: `sections/`
  (IEA 15 MW root, max chord, 70 % span; the shell matches the thin-walled section within
  0.02 % in EA and bending, 0.63 % in GJ, 0.29 % of the chord in the centres, as 1d-fem
  reported) and `blade/` (the outboard-segment beam against shell-fem and CalculiX shells;
  `pytest -m slow tests/test_beam_vs_shell_blade.py`). Ported from archive PRs #73 and #74;
  1d-fem #150 and #151 remove them there. 1d-fem's PreComp and CalculiX prism checks and
  shell-fem example 25 stay in the tools.

* Move the tool pins to release tags as each tool releases (rule 20).

## To do (in order)

1. Clear the `ignore_errors` mypy backlog ([typing](typing.md)).
2. Move generic models that other tools could use down into those tools.

## Decisions

* Skin and spar caps share one wall mid-surface and one combined stack (owner,
  2026-11-05).
* `main` is the only working branch (owner, 2026-12-05).
* The engine names no private repository and holds no data from one (owner,
  2026-12-05).

## Waiting on the owner

* None.
