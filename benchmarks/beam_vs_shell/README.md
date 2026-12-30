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

The whole-blade study is the exception to the section record: it reads a **windIO file** (or a
key of the private blade catalogue) and keeps every layer of it.

Every other study takes `--record RECORD.json --core CORE --cap CAP --out DIR` and runs from the
repository root as a module.

| Study | What | Run |
|---|---|---|
| [sections](sections/) | 1d-fem thin-walled and 2D sections of record stations against prismatic shell-fem segments | `python -m benchmarks.beam_vs_shell.sections.make_shell_reference ... --stations I J K`, then `python -m benchmarks.beam_vs_shell.sections.run ... --stations I J K` |
| [blade](blade/) | a 1d-fem beam of a record segment against shell-fem and CalculiX shells of the same loft: static, modal, NLGEOM | `python -m benchmarks.beam_vs_shell.blade.make_shell_reference ... --root I --tip J`, then `python -m benchmarks.beam_vs_shell.blade.run ... --root I --tip J` |
| [blade](blade/) | a strip of a station's sandwich skin in CalculiX: composite `S8R` shell against bricks and sandwich theory | `python -m benchmarks.beam_vs_shell.blade.sandwich_strip_check ... --station J` |
| [whole blade](whole_blade/) | beams of a whole windIO blade against a shell of the same layers: mass, static, modal, with the junction rule and section distortion each on or off | `python -m benchmarks.beam_vs_shell.whole_blade.run BLADE [BLADE ...] --out DIR --junctions both --distortion both` |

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
(`section_mesh`, meshed by the kernel's `section_solid_mesh`) sections of the same cut and writes `report.md` and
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

## Whole blade

```
python -m benchmarks.beam_vs_shell.whole_blade.run BLADE [BLADE ...] --out DIR \
    [--junctions {off,on,both}] [--distortion {off,on,both}] [--shell-order {1,2,both}] \
    [--curved-edges] [--mid-plane-nodes] [--shear-factor {5/6,laminate}]
```

`BLADE` is a windIO file or a key of the blade catalogue (`PRIVATE_DATA_DIR`). The kernel lofts
it and places its layers, and plybook names their materials and angles, so both models have
the file's layup: the shell takes each element's layers (a layer's edge inside an element
counts as a share), the beam's thin-walled sections take each wall segment's.

- **Models.** shell-fem first-order shear shell, clamped at the root, tip open. 1d-fem beam of
  40 equal Timoshenko elements, one section each, with a node where each web starts and ends.
  Where the section has no web (inboard of the first web, outboard of the last) no element is
  longer than half the chord, because the skins there bend between the edges on their own, over
  a length of the order of the chord. A blade without webs keeps the equal elements. A node
  also goes where a ply drop changes the membrane stiffness of its wall along the span by a
  tenth or more: an element takes the plies at its middle, so a drop inside it would count for
  the whole element or not at all, and the results would move with the number of elements.
  Drops close together share a node, so `--elements` stays the scale of the mesh.
- **`--junctions`.** Walls end at the faces of the walls they meet, so overlapping material counts
  once (anisotropic-section-model's `junctions="faces"`). The shell still runs its webs to the
  skin's mid-surface, so it is no referee for this option.
- **`--distortion`.** GBT elements with eight distortional modes whose sections change shape along
  them (1d-fem's `taper="shape"`).
- **Loads.** Self weight at 1 g flapwise and edgewise; line loads that grow from zero at the root
  to 1 kN/m at the tip, flapwise and edgewise through the reference axis; a line torque that
  grows to 1 kN·m/m, applied to the shell as a shear flow round the outer wall. Ten free
  vibration modes.
- **Comparison.** Deflection is the section's rigid motion at the reference axis (for the shell, a
  least-squares fit to the section's nodes). It is compared from 20 % of the span outwards:
  nearer the root the blade hardly moves, and the section's own distortion is as large as its
  deflection. Modes are paired by shape.
- **Materials.** A card that is not admissible in 3D (a coating with Poisson's ratio 0.5) keeps
  its plane-stress constants, which is all that these models read (#66).

A beam's twist is compared as the mean turn of its section, which is how the shell's is read.
With `--distortion` that is the twist unknown plus what each section mode turns the walls by on
average (stored as `turn_<case>`); the report gives the twist unknown on a second line.

- **Trailing edge.** Before the solve the command prints how the blade's trailing edge is closed
  (the kernel's `trailing_edge`, here `"pinch"`) and, at eleven cuts, whether the outline asks for
  a closing wall or a bond there, beside the members the sections and the shell have. A
  `"pinch"` blade has neither member, so the table lists a difference and not a fault. The check is
  stored with each result; a shell and a beam closed in two ways are refused (#118).

Twist needs care. Thin noses and tails turn against the box under a torque, so such a section
has no one twist: on the synthetic blade of the tests, going from 2.8 mm to 8 mm skins takes the
beam's tip twist from 15 % above the shell's to within 1 % of it.

`--shell-order 2` solves the shell mesh with quadratic elements on the same corner nodes, and
`both` stores the two side by side (`element_order` in a file's settings). Linear elements are too
stiff where a panel bends within a few elements, which shows in local movement and higher modes.

Three more options take the shell nearer to the blade. All are off by default, and a file solved with
one has it in its name and settings.

- **`--curved-edges`** (with `--shell-order 2`) puts the mid-side nodes on the blade's surface
  instead of halfway along a straight edge. A node that lands more than a quarter of its edge
  away from the middle, and the edges of an element that would fold, are put back
  (`edges_put_back` and `elements_straight` in the file). Smaller overshoots stay in: the kernel
  places some mid-side nodes off the surface (its bug log BG-308). Do not take reference results
  with this option on a blade whose kernel has that fault. The two options below work without it.
- **`--mid-plane-nodes`** moves the skin's nodes from its outer face to the mid-planes of its
  laminates, in the plane of the section. The material stays where it is. With nodes on the outer face
  and straight edges, a closed section is too soft in torsion, and more so on a finer mesh (shell-fem bug
  log SO-006). Where walls with different offsets share a node, part of the offset is left
  (`offset_left` in the file, by the skins' area), and a node stays where its move would spoil an element
  (`nodes_kept`). A web's nodes follow its feet, each in proportion, so the webs end at the skins'
  middles on any mesh. Overlaps at corners go, so the mass falls a little.
- **`--shear-factor laminate`** uses each laminate's own transverse shear correction instead of
  5/6, which hides the shear flexibility of a soft core behind its stiff faces.

The counts named here are printed when the shell is solved. Compare a run with and without the
options before relying on either.

shell-fem can refuse a sound shell with moved nodes as if its supports were missing, when two
mesh stations are a hair apart (shell-fem bug log SO-007). Kernel 0.9.18 made such stations on
some blades; tidalshell needs 0.9.19, which does not.

`DIR/<blade>/` gets one file per model with the raw results: displacements at every node, each
station's motion, frequencies, mass and its centre along the span, and the beams' 6 x 6 matrices,
as `.npz`, and the shell also as `.vtu` for ParaView. The settings, the commit of every package and
a digest of tidalshell's own code are stored in the file, and their digest is in its name, so a result that exists is reused.
The file also has the commit of tidalshell it was solved with (`tidalshell_commit`) and a shell's
drilling factor (`drilling_factor`). They are not in the name.
The settings also name the beam's node rule (`mesh`). A beam file without `ply drops` in it was
solved before nodes went at ply drops (#111): its frequencies and mass can move by more than 1 %
with `--elements`, and it is not comparable number for number with a beam solved since. Solve it
again before comparing the two. The shells do not depend on the rule. The comparison is printed at the
end and can be printed again from the files alone:

```
python -m benchmarks.beam_vs_shell.whole_blade.compare SHELL.npz BEAM.npz [BEAM.npz ...]
```

A shell and one beam take about five minutes on one core for a 60 m blade. A beam that a
package refuses, or whose solve fails, is reported as not solved, the others are compared, and the command exits with 1.
