# Beam against shell

Cross-tool studies (G-0024: more than one tool makes the number): 1d-fem's beam and
section models against shell-fem shells of the same implicit-geometry-kernel loft. They
moved here from 1d-fem in 2026-12; 1d-fem keeps its own checks against PreComp, a CalculiX
prism and Abaqus, each one tool against one external program.

Blade data come from a reference-blades checkout, found as reference-blades' `RULES.md`
says: `REFERENCE_BLADES_DIR`, then a git-ignored `reference_blades/` here
(`blade_data.py`). Without one the studies stop and their tests skip.

| Study | What | Run |
|---|---|---|
| [blade](blade/) | a 1d-fem beam of the IEA 15 MW outboard segment against shell-fem and CalculiX shells of the same loft: static, modal, NLGEOM (`data/shell_reference.json`) | `python benchmarks/beam_vs_shell/blade/run.py` (about 40 minutes) |
| [sections](sections/) | thin-walled and 2D sections of three IEA 15 MW stations against shell-fem shell segments (`reference/shell_<i>.json`) | `python benchmarks/beam_vs_shell/sections/run.py` |

## Sections

`stations.py` idealises the root, maximum-chord and 70 % span stations from the
reference-blades PreComp record (sandwich skin, carbon caps between the webs, foam-cored
webs, no trailing-edge reinforcement); every model runs on that geometry, so the
comparison tests the mechanics. `make_shell_reference.py` lofts each station prismatic over
8 chords, meshes it with the kernel's curved shell mesh and measures shell-fem's section
properties over the middle fifth. `run.py` computes 1d-fem's thin-walled and 2D sections and
writes [report.md](sections/report.md) and `summary.json`.

The shell matches the thin-walled section within 0.02 % in EA and bending and within
0.63 % in GJ at every station, and its centres within 0.29 % of the chord
(`tests/test_beam_vs_shell_sections.py` holds the 1 % and 3 % targets).
