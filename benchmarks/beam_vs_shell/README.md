# Beam against shell

Cross-tool studies (G-0024: more than one tool makes the number): 1d-fem's beam and
section models against shell-fem shells of the same implicit-geometry-kernel loft. They
moved here from 1d-fem; 1d-fem keeps its own checks against PreComp, a CalculiX prism and
Abaqus, each one tool against one external program.

This repository holds the code only. The blade is passed in at run time as a **section
record** (a JSON file of a blade's stations as PreComp sees them; the format is in
[`station_record.py`](station_record.py)), with the names of its sandwich core and spar-cap
materials. Every study writes to `--out`, which must be outside the repository: the
numbers, figures and reports of a real blade are kept in a private workspace, never here.
The tests run the code on a synthetic blade (`tests/beam_vs_shell_record.py`).

Every study takes `--record RECORD.json --core CORE --cap CAP --out DIR` and runs from the
repository root as a module.

| Study | What | Run |
|---|---|---|
| [sections](sections/) | 1d-fem thin-walled and 2D sections of record stations against prismatic shell-fem segments | `python -m benchmarks.beam_vs_shell.sections.make_shell_reference ... --stations I J K`, then `python -m benchmarks.beam_vs_shell.sections.run ... --stations I J K` |
| [blade](blade/) | a 1d-fem beam of a record segment against shell-fem and CalculiX shells of the same loft: static, modal, NLGEOM | `python -m benchmarks.beam_vs_shell.blade.make_shell_reference ... --root I --tip J`, then `python -m benchmarks.beam_vs_shell.blade.run ... --root I --tip J` |
| [blade](blade/) | a strip of a station's sandwich skin in CalculiX: composite `S8R` shell against bricks and sandwich theory | `python -m benchmarks.beam_vs_shell.blade.sandwich_strip_check ... --station J` |

## The idealisation

`station_record.py` idealises each station for implicit-geometry-kernel, which builds a
station with one skin thickness per section: the sandwich skin all round, the cap plies
inside the skin between the two webs, the webs' sandwich, no trailing-edge reinforcement
or trailing-edge web, and a trailing-edge gap under 1.5 % of the chord closed. A station
without a core is monolithic. Every model compared runs on this geometry, so the
comparison tests the mechanics, not the idealisation.

## Sections

`sections/make_shell_reference.py` lofts each station prismatic over 8 chords, meshes it
with the kernel's curved shell mesh (`quadratic_shell_mesh`, caps stacked on the skin) and
measures shell-fem's section properties over the middle fifth (`beam_section_properties`).
`sections/run.py` computes 1d-fem's thin-walled (`thin_walled_from_cut`) and 2D
(`section_mesh_from_cut`) sections of the same cut and writes `report.md` and
`summary.json`: each model's difference from the thin-walled section in EA, flap and edge
bending, GJ and the tension and shear centres. The targets are 1 % in EA and bending, 3 % in
GJ and 1 % of the chord for the centres.

## Blade segment

`blade/segment.py` lofts the tip station's idealisation from the root station's chord and
twist to the tip station's. `blade_beam_job` cuts a section at every beam element's
mid-point and writes the 1d-fem job; the reference axis, element frames, twist and
pretwist come from the loft. `blade/make_shell_reference.py` builds the shell blade on the
kernel's curved shell mesh (40 elements along the span, the tip open, clamped at the root)
and runs:

- static tip loads in shell-fem (10 kN flap, 10 kN edge, 10 kN·m torque through a rigid
  tip), tapered and prismatic;
- a CalculiX modal run of the same deck, written by shell-fem's CalculiX adapter;
- a CalculiX `NLGEOM` run under a growing flapwise tip force (`--load`). CalculiX does not
  converge with the caps on their offsets, so this run has every stack on the skin
  mid-surface, and the study compares how far each model departs from its own linear
  solution.

`blade/run.py` runs Timoshenko and Benscoter beams on thin-walled sections, Timoshenko on
2D sections, GBT on thin-walled sections that change shape along each element (1d-fem's
`taper="shape"`, eight distortional modes: a change of shape bends a hollow section's walls,
which a plane section leaves out), GBT on 2D sections with four distortional modes (and again with the core
made stiff in transverse shear, as the shell's single brick through the wall makes it), and
a corotational Timoshenko beam for the large deflection. It writes `summary.json` and the
figures `loft.png`, `static.png`, `modes.png` and `nonlinear.png`; `--replot` redraws them
without solving. A full run takes tens of minutes, most of it writing wall stresses.

`blade/sandwich_strip_check.py` bends a simply supported strip of a station's skin in
CalculiX: the composite `S8R` shell the shell reference writes cannot let the faces slide
over the core, so it misses the core's transverse shear that bricks and sandwich theory
carry. It tells how much of a beam-against-shell difference in the torsion modes belongs to
the shell.
