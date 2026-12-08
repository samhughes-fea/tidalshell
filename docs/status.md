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

* Added mass in water on the beam (2026-12-08): the `added_mass` rung hands 1d-fem the
  strip-heave plates with their rotary added inertia (`rho pi (c/2)^4 / 8` about the
  mid-chord) and, through `results.added_mass.Buoyancy`, the section weight and the
  buoyancy `rho g A` at the centroid of the kernel's `oml_area`, in the parked blade's
  gravity field (`gravity_in_b`, the run's azimuth and pitch). 1d-fem solves the modes
  about that static state (1d-fem #141).

## In progress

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
