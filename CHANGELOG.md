# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Work before this file started is
summarised in [docs/status.md](docs/status.md).

## [Unreleased]

### Added

- The bug log has a section on loads, with four open faults in how the design loop puts bem's lift, drag and pitch moment on the shell (LDS-001 to LDS-004, issue #151). Nothing is changed yet (#152).
- A blade whose parameters name no ribs says so when it is built: a warning names the two default ribs it was given, where they are, and how to have none. The defaults are unchanged (#123).
- `benchmarks/beam_vs_shell/whole_blade` checks the trailing edge before it solves a blade: it prints and stores how the edge is closed (`"pinch"`, `"medial"`) and, by cut, whether the outline asks for a closing wall or a bond, beside the members the sections and the shell have. The comparison refuses a shell and a beam closed in two ways. No model and no stored result changes (#118, #119).
- The whole-blade benchmark's shell has three options that take it nearer to the blade, each off by default: `--curved-edges` puts the mid-side nodes of quadratic elements on the blade's surface, `--mid-plane-nodes` moves the skin's nodes from its outer face to its laminates' mid-planes, and `--shear-factor laminate` uses each laminate's own transverse shear correction instead of 5/6. An offset skin on straight-edged elements makes a closed section too soft in torsion (shell-fem SO-006). The options are in a result's name and settings. Every result also stores the commit of tidalshell it was solved with, and a shell its drilling factor. The plain shell gives the same numbers; its files get new names because its source changed (#117).
- The whole-blade benchmark places a beam node where a ply drop changes its wall's membrane stiffness along the span by a tenth or more (`ply_drops`, from the layers in whole plies and the ply book). An element takes the plies at its middle, so a drop inside an element counted for the whole element or not at all, and frequencies moved by more than 1 % with the number of elements. Drops within a quarter of an element of each other share a node, a node within a tenth of an element moves to the drop, and a web end stands for a drop beside it. Every beam's nodes change, so stored beams are solved again (the mesh rule is in a result's settings) (#111).
- The whole-blade benchmark places a beam node at every start and end of a shear web, read from the blade's layers, and shortens the elements between the root or tip and the nearest web end to half the chord at their inboard end, so a section never changes its number of cells inside an element. The twist of a beam with section distortion is also stored as the mean turn of the section's wall (`turn_<case>`, weighted by wall length, from the section's own moments of its modes), which is what a rigid fit to the shell's section measures; the comparison uses it and prints the twist unknown beside it. A change to the beam code no longer makes stored shells solve again: each model's file name covers the blade reader and that model's own file (#104).
- The whole-blade benchmark solves the junction rule and section distortion together (`--junctions on --distortion on`). The suite moves to anisotropic-section-model main after #416, which gives sections that change shape along an element the junction rule. A stored result is solved again when tidalshell's own code for the blade or the models changes, not only when a package does. Every result stores the centre of mass along the span, and `--shell-order 2` or `both` also solves the shell mesh with quadratic elements, which do not stiffen a panel that bends within a few elements. The comparison lists each beam's modes that no shell mode matches, and a result records the `OPENBLAS_CORETYPE` it was solved with (#103).
- The `internal-breaking` label, which the `api` check asks for when an inner name is removed or changed: `label-sync.yml` reads the shared label list that has it (#98).
- Every directory of `src/` says which names other directories may use, in the `__all__` of its `__init__.py`, and the shared `api` check compares those names with `main` on each pull request (guidelines decision G-0031). Changing one needs the `internal-breaking` label. `tests/golden/doors.txt` lists the 199 imports that still go past a directory's list, and other exceptions; it may only shrink. The deck-field helpers moved from `export.fields` to `core.fields`, and names of laminate-constitutive-model are imported from it instead of through shell-fem (#96).
- `benchmarks/beam_vs_shell/whole_blade` compares beams with a shell of a whole windIO blade in one command: `python -m benchmarks.beam_vs_shell.whole_blade.run BLADE --out DIR` with `--junctions` and `--distortion` each `off`, `on` or `both`. Shell and beams share the file's layers and the loads (self weight, line loads, line torque, free vibration); raw results go to files outside the repository, named by a digest of the settings and package commits, and are reused; `compare.py` prints the comparison from the files alone. The suite moves to 1d-fem main after #283, which passes the section model's junction rule through a job (#75).
- `benchmarks/beam_vs_shell/blade` compares one more beam with the shell in its static and modal runs: GBT elements with eight distortional modes on thin-walled sections that change shape along each element (1d-fem's `taper="shape"`), so the change of shape distorts the section, which a plane section leaves out. The suite moves to 1d-fem main after #278, anisotropic-section-model main after #413 (which gives GBT sections their full shear flexibility where caps sit off the wall line) and geometry kernel main after #534 (BG-149 to BG-151; #534 stops a windIO blade's trailing-edge closure from taking a piece of every layer) (#73).
- The layers of a windIO blade reach the shell mesh as covered shares by default: an element that a layer's arc edge crosses carries the layer's thickness times the share of its width the layer covers (the kernel's `mesh_lines="span"`). `BladeLayers.shell_mesh`, `element_stacks` and `scripts/compare_stacks.py` take `edges="lines"` for a mesh line at every edge, which the kernel's partition mesher cannot yet do on every reference blade (kernel #277) (#61).

- `docs/boundaries.md` and `repos.toml` follow the tools' releases since 12 December: the hand-offs that kernel 0.9.12 to 0.9.17 released no longer read "kernel main, next release", the solid mesh and fibre rules (kernel decisions 0049 and 0051) are recorded as built, plybook sets every layer's thickness (plybook decision 0005), and the section model's removals read 0.22.0. The overlaps list gains four of tidalshell's own modules, the windIO thickness path and the second CalculiX and Nastran writers. One line moves (owner, 2026-12-26): the section model may compare neighbouring sections for section distortion only; pairing the walls of neighbouring cuts is listed as the kernel's. Two owners are named (owner, 2026-12-26): the section model for the wall-junction rule of beam sections, and bem for the water loads (added mass, buoyancy, cavitation margin), whose formulas have not moved yet (#79).
- The adapter tables and the boundary record name OpenSG and VABS among the section codes, and link to anisotropic-section-model's list of external section codes with their documentation and citations (#46).
- The water loads of a blade come from bem 0.3.0: the added mass, pitch added inertia and buoyancy per length that go to 1d-fem, and the cavitation margin. tidalshell's own cavitation formula is gone, and `StripHeavePlates.settings()` and `Buoyancy.settings()` hand over `mass_per_length`, `inertia_per_length` and `buoyancy_per_length` in place of density, chord and area. Load cases are read by bem's blade-frame names (`r_m`, `force_X_n_per_m`, `force_Y_n_per_m`); stored records keep their keys. Results agree with the earlier ones to rounding. Pins: bem 0.3.0, 1d-fem main after #289 (#92).
- `docs/boundaries.md` and `repos.toml` record that the geometry kernel owns the solid mesh as well as the shell mesh (kernel decision 0049, owner 2026-12-15): a new "Solid mesh" hand-off to the section model and shell-fem; the kernel's `owns` gains the solid mesh and its `never` loses "meshing a section for the section solver"; the section model now never meshes a blade section's solid material, keeps verification builders, and its `section_mesh_from_cut` overlap row moves to the kernel (BG-106, gap G35); AGENTS.md rule 17 names both meshes (#53).
- Kernel names are imported from the kernel's package doors, not from module paths below them, which kernel 0.9.15 marks internal: the windIO arc readers, `read_windio_document` and `chord_fraction_from_pitch` from `implicit_geometry_kernel.blade`; `chord_directions` and `read_vtu_arrays` from `implicit_geometry_kernel.mesh`; `CapPlacementRule` and `SectionLayout` from `implicit_geometry_kernel.section`; the deprecated `blade.windio_layer_extents` becomes `layer_extents_from_windio` and the private `mesh.shell.orient._oriented` becomes `mesh.orient_shell_elements`. No behaviour changes (#57).
- Geometry kernel pinned at its v0.9.15 release (submodule, `pyproject.toml` `>=0.9.15,<0.9.16`, `KERNEL_SERIES`, suite manifest). 0.9.15 makes `trailing_edge="medial"` the kernel's default; the suite's solvers do not take the medial bond yet, so the kernel blades built here (`kernel_blade_from_params`, `kernel_blade_from_windio`, the beam-against-shell benchmark and the tests) ask for `trailing_edge="pinch"` by name, the same mesh as on 0.9.14 (#55).
- Geometry kernel pinned at its v0.9.14 release (submodule, `pyproject.toml` `>=0.9.14,<0.9.15`, `KERNEL_SERIES`, suite manifest): section-jet sensitivities and the removal of `section_normal_at` and `cut_layer_assignment`, which tidalshell does not call (#52).
- `docs/boundaries.md` and `[frames]` in `repos.toml` follow the kernel's frame vocabulary after its plan row CR14: frames D (the axis section frame of decision 0035, the old "beam-axis" entry) and xyz (the kernel's Cartesian order) are listed; rule 3 gives the twist as the angle measured in the plane normal to the axis, equal to windIO's only on a straight axis; a new rule says kernel tensors written as Voigt columns carry their order and shear factor, and laminate conventions stay with laminate-constitutive-model (#34).
- `docs/boundaries.md` says more plainly where each line between the tools is drawn: a
  table of the hand-offs between the tools (sender, receiver, what crosses and whether it
  is built or planned); who owns which part of the subjects that cross several tools
  (a ply, a fibre angle, a ply drop, rates, thermal and hygral loads, strength, layup
  derivatives); the kernel's, laminate-constitutive-model's, plybook's, shell-fem's and
  1d-fem's sections each state the new lines (angle rules are plybook's and the kernel
  only evaluates them; rates are analytic from the kernel; shell-fem is a reference, not
  a source; 1d-fem computes no section correction); the overlaps at 1d-fem's boundaries;
  the four rules by which a boundary moves; and one path for resolving any overlap (listed, filed with the owner, released, adopted and deprecated, closed), with the 1d-fem rows giving what each waits on and its state, and the tidalshell rows pointing to that path. `repos.toml` carries the same lines (#27).

- `docs/boundaries.md` and `repos.toml` record the kernel's accepted decisions 0035 to
  0040 and the owner's kernel boundary supplement: the kernel places geometry in metres
  and radians only (one measured twist and its Darboux rates, layer intervals through
  the wall keyed by plybook's layer keys with every offset derived, one arc coordinate,
  node parameters, topology events at their span positions with no ply keys, drop
  stations with the dropped layer keys, section-plane regions that tile and carry layer
  keys, never laminates); plybook's angle rule arrives on `LayerExtent` and the kernel
  has no default angle; plybook builds laminates on the kernel's layer intervals. New
  "Known overlaps between the kernel and plybook" rows: plybook's free laminate `offset`
  and the kernel's `PlyDrop` (#28).

- `docs/boundaries.md` and `repos.toml` record the kernel's accepted decisions 0041 to
  0044: a section is a probe of one blade field and returns a section jet (the
  "Section jet" hand-off replaces "Section station"; the shell mesh gives the same jet
  through the mesh probe), regions tile the whole section, members are records, and
  past the door the span position is `s` (E's `e1` follows the projected axis tangent).
  Hand-off states move to the kernel rows on main (layer intervals per element, segment
  and point; arc intervals; mesh node parameters) and those in review (#32).

- `docs/boundaries.md` and `repos.toml` follow the section jet into the consumers: the
  jet's rates and point records, the mesh probe and topology-event positions built on
  kernel main; shell-fem reads sections with the mesh probe; 1d-fem's blade jobs read
  the jet; laminate-constitutive-model's eigenstrains and through-thickness profiles
  reach the section model. The 1d-fem overlaps record their progress (Winkler fallback,
  two-jet taper) (#35).

- `docs/boundaries.md` and `repos.toml` record the kernel's proposed decisions 0045
  (design derivatives of the blade field, a new hand-off) and 0046 (ply angles measured
  from the projected axis tangent, `fibre_direction` with the angle required), the
  section model reading the section jet (ASM #243) and SG-044 fixed (#40).

- Rotary added inertia and buoyancy on the in-water rung (`rotation_terms='added_mass'`):
  the strip-heave plates turn on 1d-fem's `rotary_inertia`, and `Buoyancy`,
  `buoyancy_from_kernel` and `gravity_in_b` (`results.added_mass`) hand 1d-fem's
  `hydrostatic` prestress the section weight and the buoyancy at the centroid of the
  kernel's outer-mould-line area (`geometry.blade.oml_areas_b`). The suite's 1d-fem pin
  already includes 1d-fem #141 (#3).
- Mesh convergence of the integral parameters by GCI and Richardson extrapolation
  (ported from the archived repository's #59): `scripts/partition_convergence.py` records
  each mesh's representative size and the tip rotation and deflection per unit tip
  moment, and reports the observed order, the extrapolated value and GCI_fine, also with
  the order fixed at 2. `MeshParams.laminate_station` ("root", the default, or "mid")
  sets where a skin or web element takes its laminate along its bay.
  `examples/laminate_sampling_gci.py` compares the two with a constant-layup control.
  The evidence on the synthetic solver-report blade is in `docs/mesh_convergence.md` and
  `tests/test_partition_gci.py`.
- The kernel submodule moves to kernel main `7228b21` (#280: layer edges that meet partway along the span zip with triangles), so `scripts/compare_stacks.py` also meshes designs whose trailing-edge layers run onto each other.
- The kernel submodule moves to kernel main `aefb7f2`: #274 (a zero-width windIO layer window places nothing) and #278 (loop partitions keep their direction along the span; band edges a hair from a web foot or each other merge), so `scripts/compare_stacks.py` meshes more of the open reference designs.
- `scripts/compare_stacks.py` stores its data instead of CSV reports: `stacks.vtu` (the layered mesh with both stacks as cell fields, written by the kernel's `write_vtu(cell_data=...)`, kernel #272, through `geometry.layers.write_mesh_vtu`) and `stacks.npz` (every number: mesh, each element's plies in both stacks, the region table and the run's settings), so one run gives all the data and how to look at them is chosen later. New `results.stack_comparison.write_vtu` and `write_npz`; `ElementStacks` keeps its mesh and plies. The kernel submodule moves to kernel main `2ad29ac` (#267 cap offset from the skin gauge, #272), still reporting 0.9.11.
- A windIO blade carries its layers as the kernel's layer extents (`blade.blade_layers`, new `geometry/layers.py`: `BladeLayers`, `windio_blade_layers`), beside the partition stacks, with plybook's book for their plies (`BladeLayers.book()`, plybook joins the `suite` extra and `suite_manifest.toml`) and a mesh with a line at every layer edge (`BladeLayers.shell_mesh`). New `results/stack_comparison.py` (`element_stacks`, `compare_regions`) and `scripts/compare_stacks.py` give both stacks on that mesh, element by element and per region, for a blade passed in at run time; the report stays with the run. PCOMPs still come from the partition stacks: they move after the comparison has been run on the reference blades (laminate tool chain, step 7).

### Fixed

- On a sealed blade under water (`hydrostatic=True`) the plate that closes the tip carries the water's pressure, as the skin does, so the pressure on the whole blade adds up to its buoyancy. Load cases of blades with a closed tip move: on the 12 m example up to 7.3 kN towards the root, 5 % of what the skin already carries that way. Flooded blades and the whole-blade benchmark don't move (#125).
- The whole-blade benchmark's `--mid-plane-nodes` moves a web's nodes with its feet. Only the feet moved before, so on a fine mesh they were put back on the skin's outer face, and two mesh sizes were two models (RES-002). Runs without the option are unchanged (#139).
- Results on the plate that closes the tip are labelled `tip_closure`, not `skin` (`region_of`), so failure and strain energy by region no longer count it as skin. Labels only: no stress or load changes. `docs/bug_log.md` starts here, with this fault as RES-001 (#122).
- The mesh convergence table (`docs/mesh_convergence.md`) is repeated on kernel 0.9.19. With the order fixed at 2 every frequency, the mass and the tip compliances sit inside a 1.2 % band, and the frequencies' observed order is now 2.6 to 3.1. `scripts/partition_convergence.py` weights the tip moment and the fitted tip motion by the wall length each node stands for. It used to count every tip node the same, so the tip rotation changed with the node spacing: its values are not comparable with the earlier ones (#110).
- The whole-blade benchmark records a beam whose solve fails (a singular eigen solve, for one) as not solved and goes on to the next beam, as it does for a beam a package refuses. It used to stop, so the beams after it were never tried (#103).
- The CalculiX deck writer (`export/ccx.py`) writes materials in plane stress (`nu13 = nu23 = 0`), as shells are. CalculiX joins neighbouring elements of different thickness or normal with a rigid node; with real through-thickness Poisson's ratios the wall could not thin there and was too stiff: 9 % for an isotropic strip (nu = 0.3) whose element thicknesses differ by 0.01 %, 3 % for a glass ply. Decks whose elements have very different layer counts no longer stop with "increase nk_". CalculiX results of a mesh with changing walls made before this need a re-run. The suite moves to shell-fem main after #193, which fixes the same faults in the writer that `benchmarks/beam_vs_shell/blade` uses for its modal and `NLGEOM` runs (#77).

### Changed

- `docs/boundaries.md` and `repos.toml` make the geometry kernel the source of truth on all meshing: every mesher that turns geometry into a blade or section mesh, and the Gmsh comparisons that check them. The Gmsh remesh in `src/geometry/comparison.py` is listed as an overlap to move; no code moves here (#PRNUM).
- `docs/boundaries.md` and `repos.toml` give the section model an optional check of local wall buckling of one section, with the half-wavelength scanned as a number. 1d-fem keeps buckling of the blade as a beam, and shell-fem keeps panels and whole blades (#154).
- Every other directory imports the names of `aero`, `export` and `loads` from the directory itself, now that no pair of them import each other (#150).
- The load cards live in the new directory `cards` and `node_masses` in `mesh`; the old module paths stay and give the same objects (#149).
- `model_options` and `stage_log` live in `core`; the old module paths stay and give the same objects (#148).
- Names of bem, shell-fem, 1d-fem and anisotropic-section-model that are public there are imported from the public list, not from the files behind it (#147).
- The names other directories already use are now on the lists of `aero`, `blade`, `geometry` and `solvers`, and imported from there (#146).
- Every other directory imports the names of `io`, `strength`, `reference`, `geometry` and `results` from the directory itself (#143).
- Every other directory imports the solvers' names from `solvers`, not from the files behind it (#142).
- The other directories import `mesh`'s names from `mesh`, not from the files behind it (#141).
- The other directories import `composite`'s names from `composite`, not from the files behind it (#140).
- `core` offers the bulk-data field helpers (`format_float`, `large_card`, `small_card`, `write_lines`), and the other directories import core's names from `core`, not from the files behind it (#137).
- `repos.toml` and `docs/boundaries.md` register gci as the owner of grid convergence and numerical uncertainty for any grid-based result, and list the copies of its formula with how each compares (#133).
- `results.added_mass` states the limits of the added mass in water: bending reads low, more so in higher modes, twist reads low on thick sections, and edgewise reads high. No result changes (#115).
- The 2D sections of `benchmarks/beam_vs_shell` (`sections` and `blade`) are meshed by the geometry kernel's `section_solid_mesh` through 1d-fem, not by the section model's own mesher, which is deprecated. Their caps end at the webs' inner faces, so they hold slightly less than the thin-walled sections. `docs/boundaries.md` records that the section model keeps its mesher until the kernel's takes every blade section (#102).
- The suite moves to anisotropic-section-model v0.25.0 and 1d-fem main after #346, together because 1d-fem accepts one minor version of the section model. The distortional modes of neighbouring sections are now joined exactly, so beams with section distortion (`--distortion on` in the whole-blade benchmark) change where their sections differ along the blade; results without distortion do not. 1d-fem no longer gives its mode-basis beams a round-off stiffness for rigid motion. Re-run stored benchmark results with distortion before comparing them with new ones (#113).
- The suite moves to anisotropic-section-model v0.24.0 and 1d-fem main after #335, together because each needs the other. The section model now gives right stiffnesses and wall stresses where one wall is far shorter than the rest, and counts the walls' own thickness in the thin-walled Benscoter warping stiffness. 1d-fem joins the right unknowns where two sections of a beam with distorting cross-sections have different numbers of warping fields, as where a round root ends (its #311), so whole-blade benchmark results with `--distortion on` can move. No test value changes (#108).
- The suite moves to the geometry kernel's v0.9.19 release (submodule, `pyproject.toml` `>=0.9.19,<0.9.20`, `KERNEL_SERIES`, suite manifest), and with it to shell-fem v0.3.0 (the same solver code as the pin before), laminate-constitutive-model main after #174 and plybook main after #83. Shell meshes change a little: rows follow the skin's curvature along the span, edge sizes are graded along the span and layer ends stand on rows. On the synthetic convergence blade the first six frequencies move by up to 0.1 % with elements of 0.16 m and by less than 0.02 % at 0.08 m. Blades read from windIO files can move more: a trailing-edge band given as a width beside a blunt trailing edge starts at the corner (kernel BG-226), a layer that ends inside the span is no longer carried on to the root or tip (BG-227), and an aerofoil whose surface turns back at a blunt nose no longer folds (BG-184) (#106).
- The suite moves to the geometry kernel's v0.9.18 release (submodule, `pyproject.toml` `>=0.9.18,<0.9.19`, `KERNEL_SERIES`, suite manifest), and with it to laminate-constitutive-model v0.14.0, anisotropic-section-model v0.23.0, shell-fem main after #235 and 1d-fem main after #306. Results of blades read from windIO files move: between aerofoils a section now has the file's relative thickness, where it was too thin near the root (kernel BG-180); each spar cap has its own side's thickness (BG-181) and is the file's unidirectional layers, not every layer between the outer webs (BG-208); a shell element that a cap covers only in part carries that part of its plies (BG-209), where a coarse mesh could hold too much cap (a quarter too much on the test blade with elements of 1 m); and shell-fem reads a blade's laminates at the root end of each mesh bay (its #206). A windIO file that names no caps needs a unidirectional material on them: a file whose web box has only isotropic layers is now read without caps. Tapered beam sections bend their walls where the twist rate changes (section model #453). The kernel now keeps the corners of a blunt trailing edge (BG-160), so `kernel_blade_from_params` samples each station's aerofoil with 201 points per surface where it had 161: the default blade's surface stays within 0.1 mm of the one asked for (#100).
- The suite moves to laminate-constitutive-model 0.13.0, the first release with the exposure of each failure mode, to plybook 0.3.0, and to 1d-fem main after its #293, which accepts both (#94).
- `docs/boundaries.md` says who owns the stresses at a laminate's edge and at a ply drop: laminate-constitutive-model where no mesh in the plane is needed (its decision 0005), shell-fem's solids for tapered drops, small holes and corners (#93).
- plybook sets the thickness of a windIO blade's layers (its decision 0005): a layer whose material gives a ply thickness (`ply_t`) has the nearest whole number of plies at each station, on the shell mesh and on every wall, and `BladeLayers.whole_plies` reports how far that is from the file. Layers without one keep the file's thickness. Results of such blades move by up to half a ply per layer. `BladeLayers.wall_plies`, which had no caller, is removed. plybook moves to main after its #71 (#90).
- The parametric blade's sections are the kernel's aerofoils (`geometry/outer_shape.py`): the CST shape, its thickness, blunt trailing edge and root circle blend. `blade.airfoil.BladeGeometry` is now `blade.planform.BladePlanform` and holds only the span laws and CST weights. Mesh nodes move by at most 0.022 mm on the 12 m default blade, and its mass by 1.1e-5 of itself, because the kernel's surfaces are smooth where the old ones were polygons (#89).
- CalculiX decks are written and read by shell-fem (`CalculiXDeckWriter.write_steps`, `CalculiXResultReader.read_steps`), the owner of the CalculiX adapter (guidelines G-0024); `export/ccx.py` keeps its interface and hands shell-fem the blade as its mesh, clamp and load cases. The decks now take triangles and offset walls, so the default blade runs in CalculiX: its tip deflects within 1.4 % of shell-fem's. Displacements, masses and frequencies of the meshes the old writer took are unchanged, except for a material without `G2Z`, which now has `G12` as in the shell-fem runs (was half of it). Writing or reading a CalculiX deck needs the `suite` extra. The Abaqus deck, unchanged, is written by the new `export.abaqus.AbaqusDeckWriter`; `CcxDeckWriter(dialect="abaqus")` still works and is deprecated. `CcxExporter(curved=...)` and `BladeModel.midside_nodes` are deprecated: they had no effect, as the mid-side nodes were on the chords. The suite moves to shell-fem main after its #203 (#85)
- The failure criteria (Tsai-Wu, Tsai-Hill, Hashin and maximum stress) are laminate-constitutive-model's array exposures. `strength.criteria` keeps its names and what a deck needs: plane stress, MAT8 strengths, and modes left unrated where a strength is missing. Indices agree with the old ones to 1e-14. The suite moves to laminate-constitutive-model main after #141 (#88).
- Parametric layups are plybook stacks with plybook's drop schedule (`composite/layups.py`), and laminate theory, ply rotations and reduced stiffness come from laminate-constitutive-model (`composite/laminates.py`). Layups and decks are the same as before. plybook and laminate-constitutive-model move from the `suite` extra to the package's own dependencies (#87).
- The coupled 6x6 sections of a windIO blade take one laminate per wall segment, the layers that lie on it (`BladeLayers.segment_layers`, the kernel's layer assignment), instead of one per kind of wall. A blade whose layers change round the section was refused, or lost most of its layup. Each section's taper is now a rate at its own cut: with the old step of a quarter element the cuts either side often had other walls and the taper was left out without a word; a station that still has none is listed in `stations_without_taper_m` (#80).
- A windIO blade's materials need to be admissible in plane stress only, which is all that shells and thin walls use: a coating with a Poisson's ratio of 0.5 or a fabric with large through-thickness ratios no longer stops the blade. A material with no modulus adds mass only, and a transverse shear modulus left at zero takes the in-plane one. `BladeLayers.book` supplies these cards; `plane_stress_cards` moves to `tidalshell.geometry.layers` from the whole-blade benchmark (#80).
- Mesh elements are tagged from a plain feature table: `BladeModel.features` (`blade.blade_features`) replaces `BladeModel.dag.table`. Meshes, properties, material axes and Nastran decks of the parametric blade are the same to the last bit, on the production mesh and the Gmsh comparison remesh (#84).
- The beam-against-shell benchmarks and the section recovery test describe plies with laminate-constitutive-model's `MaterialCard` and `Ply` instead of the section model's `PlyMaterial` and `Ply`, which anisotropic-section-model removes in 0.22.0. The wall stiffnesses are the same to the last bit (#82).
- CI: moves the shared test workflow to guidelines 2df95cc (decision G-0030, samhughes-fea/repository-guidelines#78), which carries the geometry kernel's CI speed-ups: one maths thread per pytest worker, better balanced workers, Python 3.11 before a merge and the other versions nightly, coverage on full runs only. `tests/slow_tests.txt` lists the tests of over about 5 s, measured on GitHub's runners with the new settings; a pull request leaves them out, and `main`, the nightly run and the label `full-ci` run them. A new test checks that every listed test exists. Tests that share a blade mesh go to one worker (`--dist loadgroup`), so the default blade is meshed once instead of once per worker. The full lane now also runs the slow beam-versus-shell checks, which `addopts` kept out of CI until now; the two that need no external solver pass. (#71)
- Thin-walled sections deform in their own plane by default: `analysis_from_thin_walled`, `analyse_thin_walled` and `asm_stiffness` take `hoop="deformable"` (was `"free"`, the section kept rigid in its plane), as anisotropic-section-model does since its #382 and 1d-fem's beam jobs since its #266. The rigid section is too stiff in shear for ±45° and unbalanced walls; `"free"` and `"restrained"` stay as options. On the synthetic blade stations of `benchmarks/beam_vs_shell` no stiffness moves by more than 0.01 %. The suite moves to 1d-fem main after #266, laminate-constitutive-model v0.12.0 (was v0.8.0) and anisotropic-section-model main after #386 (was v0.19.0), both now named in the `suite` extra because 1d-fem declares them by range, in `suite_manifest.toml`, the `suite` extra and `docs/setup.md` (#58) (#59).
- Geometry kernel pinned at kernel main after its v0.9.17 release (submodule, `pyproject.toml` `>=0.9.17,<0.9.18`, `KERNEL_SERIES`, suite manifest): the shell mesh sizing rules of its decision 0052 and the fixes BG-129 to BG-133 (#491, #493, #496), with which all four IEA reference blades mesh with their layers as shares (#61).
- Geometry kernel pinned at kernel main `f8bef6e` (#501: BG-132 and BG-134 to BG-136), with which every element of a windIO blade's shell mesh carries its layers where the section's partitions change between stations (#63).
- Geometry kernel pinned at kernel main `e94cfcf` (#503: BG-139 to BG-141, #505: BG-142): a windIO anchor arc given as a width in metres is read as that width, not as the file's placeholder arc, and a web ends where its layers end, so every element of the IEA reference blades' shell meshes carries its layers (#65).
- Geometry kernel pinned at kernel main `d718a33` (#514, #515, #517, #519, #521: BG-143 to BG-147): a web's span end is one mesh row, the skin splits at one corner of a flat trailing edge along the whole span, a cap that ends beside a concave skin vertex keeps its partition, and a cap edge that jumps no longer stops the mesher. A shell solver no longer stops on folded elements of a windIO blade's mesh (#69).
- A windIO blade's PCOMPs and 6x6 sections come from its layers: the shell mesh of a blade read from a windIO file is built with the file's layers as the kernel's layer extents (layer edges as covered shares), each element's PCOMP is its own layers, outer face first, with plybook's fibre angles (`BladeLayers.element_plies`, `properties_from_kernel(element_plies=...)`), and the tip closure takes the layers that cover the whole loop. A 6x6 section's skin, cap and web laminates are the layers at each wall's middle (`BladeLayers.wall_plies`). The comparison with the partition stacks has been run on the reference blades; its results stay with the run (#63).
- The geometry kernel pin moves to its v0.9.13 release (834692a): the submodule, `suite_manifest.toml`, `pyproject.toml` (`>=0.9.13,<0.9.14`), `KERNEL_SERIES` and `docs/setup.md`. 0.9.13 adds the section jet's regions and wall-gauge rates and the GEOS validity fix, and deprecates `section_normal_at` and `cut_layer_assignment` (removed in 0.9.14), which tidalshell does not call; the trailing-edge default stays the pinch until 0.9.15 (#50).
- `docs/boundaries.md` names the kernel section jet's `layer_assignment` for the per-segment layer report and records that `cut_layer_assignment` and `section_normal_at` are deprecated in kernel 0.9.13 and removed in 0.9.14, with `section_at` kept as the builder cut (#48).
- `docs/boundaries.md`: 1d-fem's blade job takes its taper from the section jet's rates (1d-fem #247), so its known-overlap row is closed and the Reference axis hand-off says so (#37).
- The geometry kernel pin moves to its v0.9.12 release (ffd4d03): the submodule, `suite_manifest.toml`, `pyproject.toml` (`>=0.9.12,<0.9.13`), `KERNEL_SERIES` and `docs/setup.md`. 0.9.12 adds the blade field with its section probe and jet and the mesh probe, and removes the strip loft, which tidalshell did not use; the trailing-edge default stays the pinch until 0.9.13.
- The `dev` extra declares matplotlib. Four test modules import `scripts/solver_report.py`, which plots; matplotlib used to arrive with the old suite pins and stopped after the move to LCM 0.8.0 (#18), so the GitHub pytest jobs failed at collection.
- A windIO file's blade is now built by the kernel's own reader, `blade_from_windio(cap_id="between_webs", skin_id="whole_loop", span_interp="linear")` (kernel #261, #263; pinned at the kernel's v0.9.11 release, 8329a92, `>=0.9.11,<0.9.12`), instead of tidalshell's loft of its own sections. Spar caps are still the one-sided bands between the outer web feet, and the skin gauge is still every layer that covers the whole loop, so the walls keep their gauges. The outer surface is now the kernel's reading of the file, which lies closer to the file's aerofoils, and meshes change with it. `WindIOBlade.source` records the file read; a blade another format's adapter built has none and goes through the old loft with a `DeprecationWarning`. The partition stacks (`WindioStacks`) are unchanged (#20).
- The suite moves to laminate-constitutive-model v0.8.0 (0c417b9) and anisotropic-section-model v0.19.0 (2c16ff1), through shell-fem main after #109 (e10a76f: per-element `build_layered`, kernel v0.9.9) and 1d-fem main after #174 (78c43ab: beam nodes at ply drops), in `suite_manifest.toml`, the `suite` extra and `docs/setup.md`. `PartitionedShellMesh` gains `name`, the kernel's word for `region`, which shell-fem's kernel-mesh builder reads; the old shell-fem pin carried a tidalshell-only shim for it. This is step 6 of the laminate tool-chain plan: the suite installs on one constitutive model, so plybook can join it.
- The geometry kernel pin moves to its v0.9.9 release (8a20590): the submodule, `suite_manifest.toml`, `pyproject.toml` (`>=0.9.9,<0.9.10`), `KERNEL_SERIES` and `docs/setup.md`. 0.9.9 removes the ruled mesher, which tidalshell no longer used; the production-mesh test now checks that no kernel warning fires. No result changes in the test suite (#17).

### Added

- The shared development standard: tidalshell is the suite's orchestrator. Its
  values are in `.github/standard.yml`, and from them the synced workflows (PR title
  and authorship, labels, the shared tests, release), issue forms, Dependabot,
  community files and the shared `AGENTS.md` and `SECURITY.md` blocks are rendered;
  `SCOPE.md`, `CONTRIBUTING.md`, `RELEASING.md`, `docs/typing.md` and
  `requirements/lint.txt` (#62).
- `benchmarks/beam_vs_shell/`: the cross-tool beam-against-shell studies (G-0024), from
  1d-fem by way of the archived repository's #73 and #74, as generic code. A sections
  study (1d-fem thin-walled and 2D sections against prismatic shell-fem segments) and a
  blade-segment study (1d-fem beams against shell-fem and CalculiX shells: static, modal,
  `NLGEOM`), with the sandwich-strip check of the shell's core shear. The blade is a
  section record passed in at run time with its core and cap materials named, and every
  output goes to a directory outside the repository; no blade data, recorded numbers or
  figures are committed. Tests run them on a synthetic blade.

### Changed

- `docs/boundaries.md`: the section model's deprecated types are removed in its 0.20.0, not 0.19.0 (ASM #169), and Puck's `R_TT` comes from laminate-constitutive-model (ASM #177).

- `docs/boundaries.md`: the anisotropic-section-model overlaps are marked done where
  they are (own laminate theory, 3D material and rotation, `PlyStrength`, the
  `laminate_lookup` fallback, the engine frame letter, the ply-angle map, `SCOPE.md`);
  the two-cut taper stays open until the kernel's gap G33, and ply placement until G30.

- `tidalshell.solvers.shell` imports shell-fem's Nastran, CalculiX and in-process
  adapters instead of keeping copies (G-0024). Its API is unchanged; the solvers are thin
  mappers over shell-fem's adapters (`solvers/shell/solvers.py`), and the writers,
  readers and deck helpers are re-exported from shell-fem. The copied `calculix.py`,
  `nastran.py`, `decks.py`, `shellfem.py`, their writer and reader tests and
  `scripts/shell_solver_benchmark.py` are removed (shell-fem's `shell-fem-benchmarks`
  replaces the script). Ported from the archived repository's #65.

- `docs/boundaries.md` and `repos.toml` state anisotropic-section-model's line with each
  neighbour (takes, gives, never), the thermal and hygral split and the local-rates rule,
  and list the overlaps found at its boundaries. Ported from the archived repository's #72.

- The DLC template reader and inflow expansion (`read_template`, `template_rows`,
  `inflow_points` and their helpers) move from `loads/matrix.py` to a new
  `loads/templates.py`, which imports nothing else from `tidalshell.loads`. This removes
  the `matrix`/`tidal`/`wind` import cycle. `loads.matrix` still re-exports the three
  public names; behaviour is unchanged.

- Design load cases read their rows, load factors and tidal site from data, not code:
  `loads/factors.py` picks each row's partial load factor from the design standards
  database's factor table, the wind cases come from its IEC template rows, and the tidal
  chain runs the DNV-ST-0164 rows on a site file (`loads/placeholder_tidal_site.yaml`).
  The hard-coded `iec_dlcs`, `GAMMA_F` and `placeholder_cases` are gone. Ported from the
  archived repository's #70.

- Boundaries follow G-0024 again: a tool owns the adapters to the external programs its
  local checks use and tidalshell imports them; tidalshell owns global V&V and only the
  adapters no single tool needs (OpenFAST, MYSTRAN). The reference databases are
  inputs to orchestrators (tidalshell among others), handed to the tools as data. The overlaps table lists the windIO
  readers, cantilever modes, structure model, strength recovery and hard-coded material
  factors still on the tools' side (`repos.toml`, `docs/boundaries.md`,
  `docs/solver_adapters.md`, `SCOPE.md`).

- The package version has one home, `__version__` in `src/__init__.py`; `pyproject.toml`
  reads it, and declares the README as the long description (#62).
- `main` is the only working branch; `wind` was merged into it (#60).
- The repository's rules move from `CLAUDE.md` to `AGENTS.md`; commits name the owner
  only, with no co-author trailer (#62).
- `ruff check .` and `mypy` run in CI and are clean: the lint findings are fixed and
  the typing levels are stated, with six modules in a typing backlog (#62).

### Removed

- tidalshell's own aerofoils: `blade.airfoil` (`CSTAirfoil`, `AirfoilFamily`, `naca4`, and the section polygons of `BladeGeometry`) (#89).
- tidalshell's own classical laminate theory and layup classes: `composite.materials.CLT`, `LaminateStiffness`, `PlyRun`, `PlyGroup`, `LayupDefinition`, `build_layup` and the materials' `q_matrix` (#87).
- The readers that built blade geometry and layups from files, which the kernel, plybook and the blade database replaced: `io.sector_layup` (the converter to windIO now lives with the blade files), `io.dtu`, `io.windio_anchors`, `io.windio_v1` (the kernel refuses windIO 1 files too), `reference.arc`, `blade.airfoil.StationShapes`. `io.windio.read_windio` keeps what tidalshell itself uses: materials, polars, the relative thickness law and the published layers. In a rotor's published ply book, a layer that runs through the trailing edge is one row under its own name; it used to be two (`~ps`, `~ss`) (#85).
- tidalshell's own geometry and section code, which the tools replaced: the signed-distance kernel (`kernel`), the structure model (`structure`, `blade.structure`), the wing box (`wingbox`), the wall footprints (`composite.laminate`, `composite.properties.PropertyAssigner`, `reference.layered`, `reference.domain`, `reference.periphery`), section integrals and cantilever modes (`section`), `core.geometry`, and the `BladeModel` fields and `model.json` entries that were always empty (`networks`, `topology`, `from_cache`, `residual`, `section_properties`; `stations`, `zones`). Also the scripts that could no longer run without them (`visualize.py`, `visualize_results.py`, `export_viewer.py`, `convergence.py`, the blade part of `solver_report.py`, the solves of `kernel_convergence.py`), `examples/laminate_plies.py`, and the `numba` dependency. `material_from_windio` moved to `reference.materials` (#84).
- The partition stacks of a windIO blade (`WindioStacks`, `reference_gauges`, the cap names it kept) and the comparison that checked the new layers against them (`results/stack_comparison.py`, `scripts/compare_stacks.py`). Parametric blades keep their stacks (`ParametricStacks`, `install_stacks`) (#63).
- tidalshell's own windIO loft (`_native_blade_from_windio`, `windio_structure`), deprecated since #20: `kernel_blade_from_windio` now refuses a blade with no windIO file. Convert another format to windIO in the blade database (#63).
- Blade, material and standards data, the jobs that run named blades, their results
  and the report made from them. The engine now reads private data only from the
  folders that `PRIVATE_DATA_DIR`, `PRIVATE_STANDARDS_DIR` and `PRIVATE_MATERIALS_DIR`
  name, and callers pass blade-specific values (rotor specs, published series, suite
  solver rows) in (docs/setup.md#private-data).
- `pytest.yml`, replaced by the shared `tests.yml` (#62).
