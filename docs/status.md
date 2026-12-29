# Status and roadmap

The engine's plan doc (AGENTS.md rule 21): what is done, what is in progress, what is
next, and the decisions behind it. It records the engine only. Studies that run the
engine on private blade data keep their own status with those studies.

Last updated: 2026-12-29.

## Goal

A composite shell finite-element model of rotor blades (tidal and wind), built from a
parametric geometry kernel, that every solver of the suite and the external codes take
from the same geometry and laminates, so their results can be compared one to one.

Faults found in the engine are listed in the [bug log](bug_log.md).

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

* Suite boundaries written out per hand-off (2026-12-12): the hand-offs between the
  tools and their state, which tool owns which part of a subject that crosses several
  (plies, fibre angles, drops, rates, thermal loads, strength, layup derivatives), the
  overlaps at 1d-fem's boundaries, and how a boundary moves
  ([boundaries](boundaries.md#hand-offs-between-the-tools)).

* The boundary record carries the kernel's canonical representations, decisions 0035 to
  0040 (one measured twist, layer intervals `X(s, t, n)`, one arc coordinate in metres,
  node parameters, topology as a step function of span, trailing-edge regions that
  tile), and the owner's kernel boundary supplement: topology events carry no ply keys,
  drop stations report plybook's dropped keys, the kernel evaluates plybook's angle rule
  with no default angle, and section-plane regions carry layer keys, never laminates
  (2026-12-12, #28; [boundaries](boundaries.md#geometry-implicit-geometry-kernel-only)).
  Two overlaps between the kernel and plybook are listed with their fix
  ([boundaries](boundaries.md#known-overlaps-between-the-kernel-and-plybook)).

* The boundary record carries the kernel's decisions 0041 to 0044 (2026-12-12): a
  section is a probe of one blade field and returns a section jet, read by the section
  model by duck typing and, from the shell mesh, by shell-fem; regions tile the whole
  section; members are records; past the door the span position is `s`, so E's `e1`
  follows the axis tangent on a bent blade. The hand-offs record the kernel rows on
  main (layer intervals per element, segment and point; arc intervals; mesh node
  parameters) and those in review ([boundaries](boundaries.md#hand-offs-between-the-tools)).

* The boundary record follows the section jet into the consumers (2026-12-12): the jet's
  rates, point records, the mesh probe and topology events with their positions are on
  kernel main; shell-fem reads sections with the mesh probe, 1d-fem's blade jobs read
  the jet, and curved elements take the Winkler correction from the section model.
  Two overlaps stay open with what they wait on: 1d-fem's two-jet taper and the
  Winkler fallback ([boundaries](boundaries.md#known-overlaps-at-1d-fems-boundaries)).

* The kernel owns the solid mesh too (owner, 2026-12-15): kernel decision 0049 adds a
  partition-conformal solid mesher beside the shell mesher, for the section-plane mesh of
  a section and the layered blade solid. The section model stops meshing blade sections
  itself; the overlap row and the hand-off are recorded, planned until the kernel
  release (implicit-geometry-kernel #357;
  [boundaries](boundaries.md#hand-offs-between-the-tools)).

* The boundary record carries the kernel's proposed decisions 0045 (design derivatives
  of the blade field) and 0046 (ply angles from the projected axis tangent, no default
  angle), the section model reading the section jet, and SG-044 fixed
  ([boundaries](boundaries.md#hand-offs-between-the-tools)).

* Added mass in water on the beam (2026-12-08): the `added_mass` rung hands 1d-fem the
  strip-heave plates with their rotary added inertia (`rho pi (c/2)^4 / 8` about the
  mid-chord) and, through `results.added_mass.Buoyancy`, the section weight and the
  buoyancy `rho g A` at the centroid of the kernel's `oml_area`, in the parked blade's
  gravity field (`gravity_in_b`, the run's azimuth and pitch). 1d-fem solves the modes
  about that static state (1d-fem #141). The limits of the plate model in
  bending, twist and edgewise are in `results/added_mass.py` (2026-12-29).

* Section-code benchmark references (2026-12-15): OpenSG and VABS join the section
  family's external codes. Their documentation and citations are listed by
  anisotropic-section-model, which owns the adapters (G-0024;
  [external section codes](https://samhughes-fea.github.io/anisotropic-section-model/v/index.html#external-section-codes)).

* The beam-against-shell study has a beam whose sections distort where the blade changes
  shape (2026-12-26, #72): GBT elements with 1d-fem's `taper="shape"`, in the static and
  modal runs. It is the study's option; the production beam is unchanged.

* One command compares beams with a shell of any whole windIO blade (2026-12-26, #74), with the
  junction rule and section distortion each on or off and the raw results kept outside the
  repository ([benchmark](../benchmarks/beam_vs_shell/README.md#whole-blade)). Both options
  can be on together, and the shell can be solved with quadratic elements on the same mesh
  (2026-12-27, #103). The beams have a node at every
  web start and end, and a beam with section distortion reports its twist as the mean turn of
  the section's wall, the quantity a rigid fit to the shell measures (2026-12-27, #104). A
  node also goes where a ply drop changes its wall's stiffness by a tenth or more, so the
  results no longer move with where the elements fall on the drops (2026-12-28, #111).
  The shell has three options, all off by default (2026-12-29, #117): curved edges, nodes on the
  laminates' mid-planes and each laminate's own shear factor. Whether they become the standard
  settings of the grouped blade solve is the owner's decision.
  Beams stored before #111 predate this node rule and have not been solved again yet; that is
  to be done once, with the shells, on the next kernel release that moves the shell mesh.

* The coupled 6x6 sections of a windIO blade carry each wall segment's own layers, and its
  materials need to be admissible in plane stress only (2026-12-26, #66, #67).

* CalculiX decks in plane stress (2026-12-26): walls no longer stiffen where the thickness
  or normal changes between elements, in the whole-blade deck and
  in the beam-against-shell study's (shell-fem #193).
* One CalculiX writer (2026-12-26): the whole-blade deck is shell-fem's, so CalculiX takes the
  blade's triangles and offset walls, and the default blade runs in it for the first time.
* The boundary record re-checked against the tools' code and releases (2026-12-26, #44): stale
  hand-off states corrected, missing overlaps listed, and one exception recorded:
  section distortion may compare neighbouring stations (owner)
  ([boundaries](boundaries.md#hand-offs-between-the-tools)).
* Water loads come from bem (2026-12-26): the added mass, pitch added inertia and buoyancy
  per length and the cavitation margin are bem's functions, and 1d-fem takes the
  coefficients (`loads/water.py`). The parked modes in water agree with the earlier ones
  to rounding ([boundaries](boundaries.md#known-overlaps-in-the-water-loads)).

* plybook sets the layer thickness of a windIO blade (2026-12-26, #81): a layer whose material
  gives a ply thickness has whole plies on meshes and walls; the others keep the file's.

## In progress

* A check before every blade solve (owner, 2026-12-29, #118): warn about poor meshes, refuse a
  shell and a section that close the trailing edge in two ways. The trailing-edge part is built
  for the whole-blade benchmark. The mesh part (corners by class of element, narrow strips, size
  jumps at web feet) waits on a kernel release with those measures.
* Thin-walled sections that deform in their own plane by default, with the section model's
  new standard section and 1d-fem's (#58). Waits on the owner and on 1d-fem #266.
* Move the tool pins to release tags as each tool releases (rule 20).
* The laminate tool chain ([boundaries](boundaries.md#how-a-run-flows-through-the-tools)):
  the tools close their hand-offs first (kernel web layer extents and wall layer keys,
  shell-fem and section-model laminate callbacks, pins on kernel 0.9.9 and
  laminate-constitutive-model 0.8.0), then tidalshell takes its laminates from plybook.
* Retire tidalshell's copies of tool code (owner, 2026-12-09). Step 2: a windIO file's
  blade is built by the kernel's `blade_from_windio` (caps chosen between the webs,
  whole-loop skin gauge), and tidalshell adds the file's layers as the kernel's layer
  extents, with plybook's book for their fibre angles. A windIO blade's PCOMPs and 6x6
  sections take each element's (or wall's) own layers; the partition stacks and
  tidalshell's own windIO loft are gone, so a blade another format's adapter builds
  must be converted to windIO in the blade database.
  Step 3: elements are tagged from a plain feature table (`blade/features.py`), and the
  signed-distance kernel, the structure model, the wing box, the wall footprints and the
  section integrals are gone (#81). The sector-layup converter
  moved to the blade database, and `io/windio.py` reads only materials, polars and the
  published layers. The parametric layups
  are plybook stacks with its drop schedule, and laminate theory and the failure criteria
  are laminate-constitutive-model's. The parametric sections are the kernel's aerofoils
  (`geometry/outer_shape.py`), and plybook sets the thickness of windIO layers.

## To do (in order)

1. Clear the `ignore_errors` mypy backlog ([typing](typing.md)).
2. Move generic models that other tools could use down into those tools.

## Decisions

* A boundary moves only by four rules: the owner builds first and the consumer pins it
  and adapts; upstream ships before downstream; the pull request that moves a line
  updates `docs/boundaries.md` and `repos.toml` in the same round; the section model
  takes values at one station only, except the neighbouring sections that section
  distortion compares (owner, 2026-12-11 and 2026-12-26;
  [boundaries](boundaries.md#how-a-boundary-moves)).

* Per-material Tsai-Wu and Puck criterion settings live in laminate-constitutive-model;
  ASM's `PlyStrength` is a deprecated alias (owner, 2026-12-09).

* Skin and spar caps share one wall mid-surface and one combined stack (owner,
  2026-11-05).
* `main` is the only working branch (owner, 2026-12-05).
* T5 mesh convergence stops at 0.040 m: the integral parameters (frequencies, mass, tip
  compliances) are judged by GCI with Richardson extrapolation to h → 0 on three coarser
  meshes (owner, 2026-12-04; [mesh convergence](mesh_convergence.md)).
* Ply drops reach the kernel through plybook, not tidalshell: mesh stations at every ply
  drop with mid-bay laminate sampling cut the mode 1–3 GCI from 1.6–2.1 % to
  0.05–0.11 % on the meshes of that date (at most 0.12 % on kernel 0.9.19 without them), and the kernel already ends a mesh station at every layer extent (owner,
  2026-12-05; [mesh convergence](mesh_convergence.md#laminate-sampling-and-the-frequencies-order-2026-12-28)).
* The engine names no private repository and holds no data from one (owner,
  2026-12-05).

## Waiting on the owner

* Whether tidalshell takes the section model's deformable thin-walled section as its
  default (#58).
