# Solver adapters

tidalshell is the orchestrator and the adapter for end-to-end benchmark studies against
reference blades (owner, 2026-12-04). One model of a blade goes to every solver that can
take it, the suite's own tools and the external codes alike, and every result comes back
in one record so that the codes can be compared. This page is the design of that adapter
layer and the plan for moving the adapters that still live in the tools into it.

The rule, from [boundaries.md](boundaries.md#orchestrator-tidalshell): a tool owns its
own physics and nothing else. Writing another code's input, running it and reading its
output is tidalshell's. That holds for every family:

| Family | Suite tool | External codes (adapters in tidalshell) |
|---|---|---|
| Shell FE | shell-fem | Nastran, MYSTRAN, CalculiX, Abaqus |
| Cross-section | anisotropic-section-model | BECAS, SONATA, ANBA4, PreComp, VABS |
| Beam and aeroelastic | 1d-fem, bem, rotor-dynamics | OpenFAST (ElastoDyn, BeamDyn, AeroDyn) |

## Principles

1. **One input per family, built once.** The geometry is the kernel's (its shell mesh,
   its section cuts, its reference axis and frames); the laminates are plybook's, as
   laminate-constitutive-model laminates. tidalshell builds one family model from them
   and hands that same object to every solver of the family. An adapter translates; it
   never rebuilds geometry, re-derives a frame or recomputes a stiffness (a gap is a tool
   to-do, [kernel decision 0009](https://github.com/samhughes-fea/implicit-geometry-kernel/blob/main/docs/decisions/0009-consumer-gaps-are-kernel-work.md)).
2. **The suite tool is one adapter among several.** shell-fem, anisotropic-section-model
   and 1d-fem are called in process behind the same interface as the external codes, so
   that swapping a solver is a registry name, not a code path.
3. **External codes split into writer, runner and reader.** A deck writer (pure: model
   in, files out, tested without the code installed), a process runner (finds the
   executable, runs it with a timeout that kills the process tree, returns the files),
   and a result reader (files in, family result out). A code that is not installed gives
   `SKIPPED` with the deck written, so a benchmark completes on any machine.
4. **One result type per family, in the kernel's frames.** Displacements, rotations and
   section matrices come back in B, (X, Y, Z) order ([frames](boundaries.md#coordinate-frames));
   a reader converts from the code's own convention in one named function.
5. **Licensed codes stay local.** BECAS, Abaqus and MSC/Simcenter Nastran are run from
   a local installation (`tools/`, environment variables). Only our own writers, readers
   and drivers are committed; never the code, its documents, its example inputs or its
   output files (AGENTS.md rule 15). Numbers computed with BECAS cite Blasques and Stolpe (2012).
6. **Composition in `src/app.py`.** The registries of each family are built there, with
   dependency injection of the process runner, so tests substitute a fake runner.

## The contract

`tidalshell.solvers.contract` holds what every family shares:

* `SolverStatus` (`SUCCESS`, `SKIPPED`, `FAILED`);
* `Solver[ModelT, ResultT]`, an abstract base with `name`, `family`, `available()` and
  `solve(model) -> ResultT`; `solve` times the run and turns an exception into a
  `FAILED` result carrying the message (template method);
* `ProcessRunner`, the subprocess seam (with an added environment);
* `SolverRegistry`, name to factory, so a new code plugs in without touching callers.

Each family adds its model and result types and its adapters:

| Family | Package | Model | Result |
|---|---|---|---|
| Shell FE | `tidalshell.solvers.shell` | `ShellCase`: mesh, laminates, supports, one load case, monitored elements, buckling modes | `ShellResult`: displacements, through-thickness stress profiles, buckling factors and shapes |
| Cross-section | `tidalshell.solvers.section` (to do) | `SectionCase`: one kernel cut with its laminates | 6 x 6 stiffness and mass, shear, tension and mass centres, in B |
| Beam and aeroelastic | `tidalshell.solvers.beam` (to do) | the blade's beam model and a load case | frequencies, mode shapes, tip and station responses, root loads |

The blade-level comparison record stays `tidalshell.results.record.ResultRecord`: one
blade and one load case, one entry per solver that ran.

## Where each adapter comes from

| Adapter | Was | Moves to | Step |
|---|---|---|---|
| Nastran writer, F06 reader, runner (generic shell mesh) | shell-fem `simulation_runner/backends/nastran.py` | `tidalshell.solvers.shell.nastran` | 1 |
| CalculiX writer, DAT reader, runner (generic shell mesh) | shell-fem `simulation_runner/backends/calculix.py` | `tidalshell.solvers.shell.calculix` | 1 |
| Deck helpers (catalogue, equivalent loads and expansion) | shell-fem `backends/decks.py` | `tidalshell.solvers.shell.decks` | 1 |
| shell-fem in-process adapter | shell-fem `backends/native.py` | `tidalshell.solvers.shell.shellfem` | 1 |
| Solver benchmark CLI (plate, three codes) | shell-fem `verification/solver_benchmarks.py` | `scripts/shell_solver_benchmark.py` | 1 |
| Blade decks (BDF with includes, CCX/Abaqus, MYSTRAN) and runners | tidalshell `src/export/`, `src/solvers/runner.py` | stay; merged onto `ShellCase` | 3 |
| shell-fem CalculiX cross-check examples 07, 25, 32 (V7) | shell-fem `examples/` | `benchmarks/shell_fem_calculix/` | 2 |
| 1d-fem shell reference (CalculiX modal and NLGEOM) | 1d-fem `examples/blade_beam/make_shell_reference.py` | `benchmarks/beam_vs_shell/` | 2 |
| BECAS writer, reader and MATLAB/Octave driver | anisotropic-section-model `benchmarks/becas_same_mesh/` | `tidalshell.solvers.section.becas` | 4 |
| PreComp (through WISDEM) | 1d-fem `validation/iea15mw_sections/make_precomp_reference.py` | `tidalshell.solvers.section.precomp` | 4 |
| SONATA, ANBA4 | not written yet | `tidalshell.solvers.section` | 5 |
| OpenFAST decks, runner, output reader | tidalshell `src/openfast/`, `src/io/openfast.py` | stay; wrapped as `tidalshell.solvers.beam.openfast` with a result reader comparable with 1d-fem and bem | 5 |

What stays in the tools: anything a tool computes itself, and comparisons of a tool with
**published** numbers from the literature (for example anisotropic-section-model's
`benchmarks/vabs_becas`, which compares with values printed in papers and runs no
external code). A tool may keep a format **it** is defined to export for its users
(anisotropic-section-model's BeamDyn and windIO section tables).

## Steps

1. **Shell adapters into tidalshell.** The shell-fem backends move here as
   `tidalshell.solvers.shell` on the shared contract, with their tests and the benchmark
   CLI. Renamed for the suite's vocabulary ("kernel" is the geometry kernel here):
   `AnalysisModel` -> `ShellCase`, `KernelResult` -> `ShellResult`, `FEAKernel` ->
   `ShellSolver`, `*KernelAdapter` -> `*Solver`, `KernelRegistry` -> `SolverRegistry`.
2. **shell-fem drops its backends.** Removed with their tests, docs and the CLI; the
   cross-check examples move to tidalshell `benchmarks/` with their figures; shell-fem's
   V7 page points to the results here. 1d-fem's shell reference moves too. tidalshell's
   shell-fem pin is bumped past the removal.
3. **One writer per code.** tidalshell's blade writers (`export/bdf.py`, `export/ccx.py`)
   and the generic ones from step 1 become one Nastran and one CalculiX/Abaqus writer on
   `ShellCase`, with a `ShellCase` built from the kernel mesh and plybook laminates (the
   blade) or from a shell-fem mesh (verification plates and segments). The blade
   benchmark numbers in the report must not move; any change is diagnosed first.
4. **Section adapters.** `SectionCase` from one kernel cut and plybook laminates;
   anisotropic-section-model in process; BECAS (our writer, reader and driver from ASM's
   same-mesh benchmark) and PreComp. The BECAS stiffness numbers ASM keeps today
   (`becas_reference.json`) move with it, to this private repository.
5. **SONATA, ANBA4 and OpenFAST.** SONATA and ANBA4 as section adapters; OpenFAST
   wrapped as a beam/aeroelastic adapter whose reader returns frequencies, mode shapes and
   station loads comparable with 1d-fem, bem and rotor-dynamics.
