# Solver adapters

tidalshell is the orchestrator and the adapter for end-to-end benchmark studies against
reference blades (owner, 2026-12-04). One model of a blade goes to every solver that can
take it, the suite's own tools and the external codes alike, and every result comes back
in one record so that the codes can be compared. This page is the design of that adapter
layer and of who owns each adapter in it.

The rule is the suite standard
[G-0024](https://github.com/samhughes-fea/repository-guidelines/blob/main/decisions/G-0024-local-and-global-verification-and-validation.md)
(owner, 2026-12-04; it replaced an earlier plan to move every adapter here): verification
and validation is local in the tools and global here, and each external program has one
adapter with one owner. The tool whose own local checks use a program owns its writer,
runner and reader as an optional, lazily loaded part. tidalshell imports those adapters
behind its family interface and writes its own only for programs no single tool needs.

| Family | Suite tool | External codes: adapter owner |
|---|---|---|
| Shell FE | shell-fem | Nastran, CalculiX, Abaqus: shell-fem. MYSTRAN: tidalshell |
| Cross-section | anisotropic-section-model | BECAS, PreComp, SONATA, ANBA4, VABS, OpenSG: anisotropic-section-model ([references](https://samhughes-fea.github.io/anisotropic-section-model/v/index.html#external-section-codes)) |
| Beam and aeroelastic | 1d-fem, bem, rotor-dynamics | OpenFAST (ElastoDyn, BeamDyn, AeroDyn): tidalshell |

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

## Where each adapter lives

| Adapter | Owner | tidalshell |
|---|---|---|
| Nastran and CalculiX writers, readers, runners; deck helpers; the shell-fem in-process adapter | shell-fem `simulation_runner/backends` | imports them; `src/solvers/shell/solvers.py` maps shell-fem's adapters onto `ShellCase` and `ShellResult`, and the writers and readers are re-exported from shell-fem |
| Whole-blade CalculiX deck and results | shell-fem `CalculiXDeckWriter.write_steps`, `CalculiXResultReader.read_steps` | `src/export/ccx.py` hands them the blade as shell-fem's mesh, clamp and load cases (`src/export/shellfem_mesh.py`); `src/solvers/runner.py` starts `ccx` |
| Whole-blade Nastran and MYSTRAN decks (BDF with includes) and runners | tidalshell `src/export/`, `src/solvers/runner.py` | stay for the whole blade (PCOMP, Z0, THETA, PLOAD4); the Nastran one moves onto shell-fem's writer, keeping one writer per code |
| Whole-blade Abaqus deck and runner | tidalshell `src/export/abaqus.py`, `src/solvers/runner.py` | stays until shell-fem writes several load cases for Abaqus and both decks have been run with a licence |
| shell-fem CalculiX cross-check examples 07, 25, 32 | shell-fem (local checks) | none |
| BECAS writer, reader and MATLAB/Octave driver, recorded numbers with provenance | anisotropic-section-model `benchmarks/becas_same_mesh/` (never BECAS itself) | imports the adapter for section studies |
| PreComp (through WISDEM), ANBA4, OpenSG | anisotropic-section-model `external.precomp`, `external.anba4`, `external.opensg` (V8, V9, V10 of its manual) | imports them; 1d-fem's `make_precomp_reference.py` imports PreComp's too |
| SONATA | anisotropic-section-model (to write) | imports it |
| Beam against shell on a reference blade (1d-fem's `make_shell_reference.py` scripts) | tidalshell `benchmarks/beam_vs_shell/` (a cross-tool study; generic code, the blade passed in at run time) | owns it |
| OpenFAST decks, runner, output reader | tidalshell `src/openfast/`, `src/io/openfast.py` | owns it; to be wrapped as `tidalshell.solvers.beam.openfast` |

What stays in the tools besides their adapters: anything a tool computes itself, and
comparisons with **published** numbers (for example anisotropic-section-model's
`benchmarks/vabs_becas`). A tool may keep a format **it** is defined to export for its
users (anisotropic-section-model's BeamDyn and windIO section tables).
