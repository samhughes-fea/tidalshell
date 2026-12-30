# Repository roles and boundaries

tidalshell orchestrates a suite of separate repositories. Every one of them follows the
general rules in [repository-guidelines](https://github.com/samhughes-fea/repository-guidelines)
(commits, labels, releasing, CI). This document is the other half: the **specific** lines
between the repositories tidalshell runs, which no single tool repository can hold on its
own. A tool's `SCOPE.md` says what it owns; this document says how the pieces fit and where
each line is drawn.

The machine-readable version is [`repos.toml`](../repos.toml) at the repository root. It is
the single source of truth for each repository's role, what it owns, what it must never
hold and which suite packages it may import. Change a boundary there and here in the same
pull request. `tests/test_repo_registry.py` checks the file.

## Roles

Each repository has one role, shown on GitHub as a topic so that, for example,
`user:samhughes-fea topic:role-tool` lists every tool.

| Role | Topic | Repositories | What it means |
|---|---|---|---|
| Guideline | `role-guideline` | repository-guidelines | General rules that every repository follows. No suite code, no blade data. |
| Orchestrator | `role-orchestrator` | tidalshell | Composes tools and databases into runs, pins the suite, compares results with references. Owns no physics of its own. |
| Tool | `role-tool` | implicit-geometry-kernel, laminate-constitutive-model, plybook, shell-fem, anisotropic-section-model, 1d-fem, bem, rotor-dynamics, gci | One engineering capability, as an importable package with a public contract. Generic: never names a downstream project. |
| Database | `role-database` | private (not named here) | Curated inputs and validation data, read by orchestrators such as tidalshell (not only tidalshell) and handed to the tools as data: the blade catalogue, the materials data and the design standards. No analysis code beyond format conversion, and never the outputs of the suite's own tools. |

The topics are set from `repos.toml` with `python scripts/sync_repo_topics.py` (needs the
`gh` CLI signed in as the owner; `--dry-run` shows the changes first).

## How the suite fits together

Imports point one way only. An arrow means "may import"; nothing imports upwards, and no
tool imports tidalshell.

```
tidalshell                      orchestrator: imports every tool, reads the private databases
  1d-fem                        -> anisotropic-section-model, laminate-constitutive-model, kernel (optional)
  shell-fem                     -> implicit-geometry-kernel, laminate-constitutive-model
  plybook                       -> implicit-geometry-kernel, laminate-constitutive-model
  anisotropic-section-model     -> laminate-constitutive-model
  bem, rotor-dynamics           -> nothing (tables and arrays in)
  gci                           -> nothing (grid sizes and results in, as numbers)
  laminate-constitutive-model   -> nothing (NumPy only)
  implicit-geometry-kernel      -> nothing
private databases              data only: read from separate checkouts, never imported
```

| Tool | Layer | May import from the suite |
|---|---|---|
| implicit-geometry-kernel | 1 | nothing |
| bem | 1 | nothing (chord, twist and aerofoil coordinates arrive as inputs) |
| gci | 1 (proposed) | nothing (grid sizes and results arrive as numbers) |
| laminate-constitutive-model | 2 | nothing (NumPy only) |
| plybook | 3 | implicit-geometry-kernel, laminate-constitutive-model (shell-fem, anisotropic-section-model and 1d-fem take its laminates through the maps and callbacks they already accept, so none of them imports it) |
| shell-fem | 4 | implicit-geometry-kernel, laminate-constitutive-model |
| anisotropic-section-model | 5 | laminate-constitutive-model (the kernel is read by duck typing; shell-fem only in tests and examples) |
| 1d-fem | 6 | anisotropic-section-model, laminate-constitutive-model, implicit-geometry-kernel (optional) |
| rotor-dynamics | 7 | nothing (1d-fem's blade modes and bem's loads arrive as arrays) |

Two registries describe the suite, and they answer different questions. The **layer**
is a tool's place in the release and import order; its one home is `layer` in
repository-guidelines' `repos.yml` ([G-0022](https://github.com/samhughes-fea/repository-guidelines/blob/main/decisions/G-0022-layer-order-lives-in-repos-yml.md)), and the column above copies it. A
tool may import only tools in lower layers, but need not import any: rotor-dynamics sits
in layer 7 because it consumes what 1d-fem and bem produce, while today it imports
nothing. The **imports** are what a tool's `src/` may import; their home is `imports` in
`repos.toml`, and each tool repository enforces its own row with an import-boundary test.
A change to either is made in its home and copied here.

### How a run flows through the tools

tidalshell feeds the tools and compares what comes back; every number in between comes
from a tool. This is the laminate tool chain the suite is moving to. A windIO blade's
plies and angles come from plybook in tidalshell's decks (#63) and in the whole-blade
benchmark (#75); a parametric blade still uses tidalshell's own stacks (see
[status](status.md)).

![tidalshell feeds the tools and compares; every number in between comes from a tool](figures/toolchain.svg)

The kernel's mesh and section cuts also go straight to shell-fem and the section model;
plybook adds only the laminate each element or wall needs, keyed by the layer names the
kernel carries. The external solvers take the PCOMPs tidalshell writes from those same
laminates, with THETA from the kernel's element axes.

### Hand-offs between the tools

Every line between two tools is crossed by a named hand-off, and each hand-off has one
sender and one form. A tool takes only what its row says and never rebuilds it from
something else. "Planned" rows are agreed but not built yet; until they land, the
consumer's stop-gap is listed under the known overlaps below.

| Hand-off | From | To | What crosses, and in what form | State |
|---|---|---|---|---|
| Solid mesh | implicit-geometry-kernel | anisotropic-section-model (1d-fem through it), shell-fem | the section-plane mesh of a section (quadrilaterals, linear and quadratic, triangles only where a region degenerates) and the layered blade solid (hexahedra, wedges where a region degenerates), conforming, no ties; per element its region, partition, sub-partition, layer key and stack position and the wall and fibre reference frames; per node its parameters (run, `a`, `n`, station), layer-thickness velocities and span rates. No material or ply angle (kernel decision 0049, BG-106) | section-plane mesh `mesh.section_solid_mesh` released (kernel 0.9.15) and read by the section model (`SectionMesh.from_kernel`, ASM #364, on ASM main); 1d-fem's blade solid sections still use ASM's own mesher (1d-fem #263). Layered blade solid `mesh.layered_solid_mesh` released (kernel 0.9.15); more topology events to do (implicit-geometry-kernel #357) and shell-fem does not read it yet |
| Ply extents | plybook | implicit-geometry-kernel | layer keys, span and arc windows, thickness, stack position and drop schedule of every ply | built |
| Angle rule | plybook | implicit-geometry-kernel | a rule type on the kernel's `LayerExtent(fibre=)`: fixed to a reference direction on the surface (`AlongDirection`) or a geodesic tow (`GeodesicFrom`). The kernel evaluates it and reports one angle per layer of every element (`ShellMesh.layer_angles`, kernel decision 0051); it has no default angle. A constant angle or a law of span stays in the book (`PlyDefinition.angle`) and is bound there | built: kernel 0.9.16 (#289), plybook main (`PlyDefinition(fibre=)`, #62; `PlyBook.laminate(..., angles=)`, #61; next plybook release), shell-fem main (#162). Angles per segment of a section cut are still to do in the kernel |
| Layer report | implicit-geometry-kernel | plybook | each layer as an interval `[n0, n1]` through the wall, keyed by plybook's layer key, inside first (kernel decision 0036): per shell element (`mesh.layer_intervals`), per wall segment (the section jet's `layer_assignment`, `CutLayerAssignment.intervals`; `cut_layer_assignment` was deprecated in kernel 0.9.13 and removed in 0.9.14) and per point along a wall (`blade.point_layers`); with the fibre direction evaluated from the angle rule | built (kernel 0.9.12): keys, thicknesses and intervals per element, segment and point (#287, #291), the fibre direction at a point for a given angle (`BladeField.fibre_direction`, #305); the angle per element from plybook's rule (`layer_angles`, kernel 0.9.16) |
| Drop stations | implicit-geometry-kernel | plybook, anisotropic-section-model, 1d-fem | the exact span positions where a plybook layer extent starts or ends (`drop_stations`), with the layer keys that drop there (`drop_stations(..., keys=True)` gives each as a `DropStation`) | built (keys since kernel 0.9.12, #297) |
| Topology events | implicit-geometry-kernel | anisotropic-section-model, plybook | the runs, faces and branches of the shell graph as a step function of span; each event (a web, cap, bay, rib, stringer or tip closure appearing or going) at its span position (kernel decision 0039). Events carry no ply keys: ply drops are the drop stations | built (positions in `blade.topology_events`, #297, kernel 0.9.12); the blade field brackets each event and never interpolates across one (#302) |
| Laminate | plybook | shell-fem, anisotropic-section-model, 1d-fem | a laminate-constitutive-model `Laminate`, through the laminate map or callback each tool already accepts; none of them imports plybook | callbacks built in shell-fem, ASM and 1d-fem's blade jobs (`laminate_for`), and used by tidalshell's whole-blade benchmark (#75); not yet in its other runs. 1d-fem jobs without the callback use their own region rule |
| Material, free strain | laminate-constitutive-model | plybook, anisotropic-section-model, shell-fem, 1d-fem | ply stiffness (orthotropic today, general anisotropic planned), its rotation, expansion coefficients and free strains, strength criteria | built; eigenstrains and through-thickness temperature and moisture profiles built (`PlyProfile`, `ThroughThicknessProfile`, laminate-constitutive-model 0.10.0, integrated over the section by ASM #249); general anisotropic material planned |
| Section jet | implicit-geometry-kernel | anisotropic-section-model | the section as a probe of the one blade field, `probe(s, plane)` with the plane normal to the axis or of constant `z` (kernel decision 0041), read by duck typing through its versioned protocol: placement (axis point, frame `d1, d2, d3` in B with the measured twist, Darboux vector `k` per metre of arc, `ds/dz`), wall mid-lines `xi(a)` with the arc coordinate `a` in metres (decision 0037), tangents, curvature and junctions, each point's layer intervals with their keys, the regions that tile the whole section and carry layer keys, never laminates (decision 0042), rates (`v_n` of each wall point and partition end velocities in the moving frame, rates of the layer intervals), topology context and provenance | built (kernel 0.9.12, jet protocol 0.5): the field and `probe(field, s, plane)` on the `"z"` and `"normal"` planes with runs, cells, layer assignment and point layers, topology context, `rates()` (total, normal, tangential and shape rates per metre of axis arc) and point records with the through-thickness metric (#300, #302, plan CR7 to CR10b). ASM reads it with `ThinWalledSection.from_section_jet` (ASM #243). Regions that tile the whole section (decision 0042): SG-044 (kernel #306) and SG-045 (kernel #286) fixed |
| Reference axis | implicit-geometry-kernel | 1d-fem | station positions in `s` (decision 0044), the pitch-axis line, its frame and Darboux rates (prebend, presweep, measured pretwist; decision 0035), and at a section the section jet's placement (frame, `k`, `ds/dz`) | built; 1d-fem's blade job reads the section jet: stations equal in `s`, pretwist and initial curvature from the jet's Darboux vector, sections on the field on either plane (1d-fem #245) and the taper from the jet's rates, each wall's normal rate with junctions from both walls' normals, no two-jet difference (1d-fem #247) |
| Section | anisotropic-section-model | 1d-fem | the versioned `SECTION_API` contract: D, M, centres, mode basis, load offsets, thermal and hygral section forces, stress and strength influence, layup derivatives | built, grows by contract minors |
| Station inputs | 1d-fem | anisotropic-section-model | numbers at one station: twist, curvature and taper rates, a temperature and moisture field over the section | built |
| Design variables | plybook | 1d-fem | named ply-group parameters (count, start and end, drop spacing, angle) and the layup parameters each one moves (thickness or angle of a layer key) | planned |
| Design derivatives | implicit-geometry-kernel | 1d-fem, anisotropic-section-model, tidalshell | `dX/dp` of the blade field for a named blade parameter (`BladeField.derivative`): points of runs, mesh nodes and a section jet's points and thin-wall integrals, with the topology frozen; a step that changes the topology is refused (decision 0045) | built (kernel 0.9.12, #305); no consumer reads it yet |
| Shell mesh | implicit-geometry-kernel | shell-fem | linear and quadratic shell meshes with their curvature, each node's parameters (host and arc position, `node_host` and `node_arc`; decision 0038), and sections of the mesh, `probe(mesh, s, plane)`, which return the same section jet with each crossed element's id, weights and point record (decision 0041) | built: node parameters (#296), `mesh.probe(mesh, z)` or any plane, exactly the station's nodes at a station, and `mesh.node_records()` with the through-thickness metric (#302); shell-fem reads blade sections with the mesh probe and places stacks on `mesh.layer_intervals` (shell-fem #119). Released in kernel 0.9.12, which shell-fem's pin has passed |
| Reference results | shell-fem | anisotropic-section-model, 1d-fem (in their tests and examples) | verification cases to compare with; never an input to another tool's `src/` | built, more planned |

## The hard boundaries

### Geometry: implicit-geometry-kernel only

All geometry belongs to the kernel: aerofoils, planform, span laws, the structural layout
(skins, caps, webs, cores, ribs, tip closure), section cuts, the shell graph and the
conforming analysis shell mesh. This is the owner's decision of 2026-11-12: tidalshell
hands **all** geometry to the kernel, and whatever an adapter still computes, converts,
approximates or refuses is a kernel to-do, listed in the kernel's plan doc ("Consumer
adapter gaps") until the adapter can drop it (kernel
[decision 0009](https://github.com/samhughes-fea/implicit-geometry-kernel/blob/main/docs/decisions/0009-consumer-gaps-are-kernel-work.md)).
The fix is generic and never names the consumer that found the gap.

- The kernel's two meshes are the production meshes for every consumer: the
  partition mid-surface conformal shell mesh, and the partition-conformal solid mesh
  (kernel decision 0049, owner 2026-12-15), both the section-plane mesh of a section
  and the layered blade solid.
- The kernel is the source of truth on all meshing (owner, 2026-12-30). It owns every
  mesher that turns geometry into a blade or section mesh, and the Gmsh comparisons that
  check those meshes. Gmsh is never a second production mesh. The Gmsh remesh still in
  tidalshell is listed under the [known overlaps](#known-overlaps-in-tidalshell-today).
- Three things that are not meshing in this sense stay with the tools: a solver divides
  its own model (1d-fem's beam nodes, the wall elements of ASM's `WallMesh`), a test or
  example may write out a small mesh by hand, and any tool may read a mesh file.
- ASM's `SectionMesh.from_thin_walled` stays in ASM as a check tool only. It gets fixes but
  no new features. Proposed, not yet decided: 1d-fem's `[Section_Mesh_2D]` jobs, and the
  example, validation cases and tests built on them, may go on using it until the kernel's
  section mesher reproduces their sections
  ([overlaps at 1d-fem](#known-overlaps-at-1d-fems-boundaries)).
- Proposed, not yet decided: the goal is Gmsh reference meshes built from the outline and
  the list of layers, independently of the kernel's own surfaces, so that they can show a
  fault in them. None exists yet: today's comparisons start from the kernel's own regions
  and surfaces. ASM keeps some checks that use no kernel code.
- Where each ply lies, in metres, is geometry: the kernel places the named ply extents
  plybook hands it on its sections and mesh, and reports the ordered layer keys and
  thicknesses of every element and wall. The names are opaque keys to the kernel.
- A fibre direction on a surface is geometry, but the rule that sets it is not: plybook
  hands the kernel each ply's angle rule with its extent, the kernel evaluates the
  direction at points, and it holds no default angle of its own.
- Topology events stay runs (webs, caps, bays, ribs, stringers, tip closure) and carry
  no ply keys; the drop stations report where plybook's layer extents start and end,
  at exact span positions, with the layer keys that drop there. Section-plane regions
  (trailing-edge closures and bonds, joints, web feet) carry layer keys, never a
  laminate or a material, so plybook binds them like any wall.
- Span rates of a cut (twist, axis curvature, taper of wall points and thicknesses) are
  the kernel's, analytic, at one station and in B. No consumer differences two cuts or
  two stations to get them.
- The kernel places geometry in metres and radians only, each quantity described once
  (kernel decisions 0035 to 0040, accepted by the owner on 2026-12-12):
  - **One twist** (0035): the chord angle measured in the plane normal to the axis, from
    the rotation-minimising frame; the frame's Darboux rates carry prebend, presweep and
    pretwist, and every frame is an explicit map from B. An authored twist about z is
    an input convention converted once at import.
  - **Through the wall** (0036): a point is `X(s, t, n)`; each layer is an interval
    `[n0, n1]` of `n` keyed by plybook's layer key, and the layers tile the wall. Every
    offset (eccentricity, PCOMP `Z0`) is derived from the intervals, never stored
    separately.
  - **Around the wall** (0037): one arc coordinate `a` in metres along each mid-line;
    partition `t`, metric insets and windIO arc fractions are derived from it.
  - **Mesh nodes** (0038) carry their parameters (partition, station, arc position), so
    a consumer finds a node, a fibre angle or a field from them, never by a search.
  - **Topology** (0039) is a step function of span; events are its jumps, reported at
    their positions.
  - **Trailing edge** (0040): at most one treatment per station; its regions tile the
    trailing-edge zone in `(a, n)` and are the section-plane regions the kernel's
    solid mesh is built on.
- The blade is one field and every section is read from it (kernel decisions 0041 to
  0044, accepted by the owner on 2026-12-12):
  - **A section is a probe** (0041): the blade field `X(s, a, n)` is exact at the
    builder's stations and within a stated `eps` (1 mm) between them;
    `probe(s, plane)` returns a section jet, and `probe(mesh, s, plane)` returns the
    same object from the shell mesh, so a section model and a shell model read the same
    material. `section_normal_at` was deprecated in kernel 0.9.13 and removed in 0.9.14
    for `probe(field, s, plane="normal")`; `section_at` stays as the builder cut the
    field is built through (owner's choice, 2026-12-13). The jet's protocol is versioned in the kernel's `contract/`, for consumers
    that read it by duck typing.
  - **Regions tile the section** (0042): skins, caps, webs, cores, inserts, bonds,
    closures and foot bands are intervals in `(a, n)` of their host; they tile the
    whole section, carry layer keys, and both property methods (boundary and area)
    read them. This widens 0040 from the trailing-edge zone to the whole section.
  - **Members are records** (0043): each web, cap, core, band or stringer is one record
    in `(s, a)`; catalogue codes, authored laws and windIO files compile to records at
    the door.
  - **The span position is `s`** (0044): past the door every span quantity uses the
    axis's arc length `s`; `z` is an input format. On a bent axis, E's `e1` is the axis
    tangent `d3` projected onto the element (not `+Z`), and ribs and the tip closure
    are placed at `s` with an explicit plane rule.
- Three further kernel decisions (0045 and 0046 accepted on 2026-12-15, 0051 decided by
  the owner on 2026-12-18):
  - **Design derivatives** (0045): `dX/dp` of any geometric output for a named blade
    parameter is the field's own, `BladeField.derivative`, with the topology frozen; no
    consumer rebuilds and differences blades.
  - **Ply-angle reference** (0046): a ply angle of zero points along the axis tangent
    projected onto the surface (`BladeField.reference_frame`, the same `e1` as E), not a
    parallel transport; `fibre_direction` takes the angle as a required argument, so
    the kernel still holds no default angle.
  - **Fibre rules** (0051): a rule plybook hands over with an extent (a fixed direction,
    a geodesic tow) is evaluated by the kernel into one angle per layer and element. A
    layer with no rule reports none, and the kernel never chooses an angle.
- The kernel holds no materials, ply definitions or angle rules, stiffness, loads, solvers or solver decks. Data a
  consumer applies to geometry, such as a spar cap's offset from the skin mid-surface, is
  produced by the kernel as geometry and applied downstream (PCOMP `Z0` in tidalshell).
- Frame maps of force and moment vectors are geometry; computing loads is not.

### Laminates: laminate-constitutive-model

Ply and laminate behaviour (Q, Q-bar, ABD, through-thickness theories, ply stress
recovery, failure criteria) lives only here, in NumPy alone. shell-fem and
anisotropic-section-model pin it by tag, so a change they need is released here first.
Measured coupon data and fitted material cards are not code: they live in the
private materials data and are passed in as data.

Anything a material law needs grows here first, before a consumer uses it: a general
anisotropic 3D stiffness, a full expansion tensor and other eigenstrains, temperature or
moisture profiles through the thickness, and the derivatives of ply stiffness and free
strain with respect to ply angle and thickness. laminate-constitutive-model takes a
temperature and moisture state as given; it never solves for one, and it never knows
where a ply lies, which plies exist or anything about a whole section.

### Ply book: plybook

The ply book of a blade: which plies exist, their material cards, thicknesses and fibre
angles (about e1 of the kernel's E), their stacking order, and the design rules for where
they start and stop (drop schedules, stagger, ramp ratio, plies per step). plybook turns
ply groups and drop rules into named ply extents for the kernel to place, builds plies
from the material, fibre orientation and thickness of a windIO layer table it is handed
(the kernel places the arc bands under the same layer names), and turns the layer keys the kernel reports
into laminate-constitutive-model laminates, as the laminate maps and callbacks shell-fem,
anisotropic-section-model and 1d-fem already accept. It never places a band on a section
(kernel), computes a stiffness (laminate-constitutive-model) or writes a solver card
(tidalshell). Every layer thickness the kernel places comes from plybook, as whole plies
(plybook decision 0005, owner 2026-12-12); tidalshell's windIO blades take it from
`whole_ply_extents`, and a layer whose material gives no ply thickness keeps the file's. plybook never reads a database: the orchestrator loads a blade's layer
table from the blade catalogue and material cards from that catalogue (design plies) or
the materials data (fitted cards), and populates plybook with that data or data derived
from it. Which ply book and which material source a run uses is tidalshell's run
composition. A fact about a ply has three owners, and plybook holds only the first: what
the ply is (its card, angle rule, order and drop schedule) is plybook's, where it lies is
the kernel's, and how it behaves is laminate-constitutive-model's. The design variables
of a layup (ply count, start and end, drop spacing, angle) are plybook's too, with the
map from each to the layup parameters it moves, so derivatives chain back to them.
plybook builds each laminate on the kernel's layer intervals: the plies, their
thicknesses and the laminate's offset all come from the `[n0, n1]` intervals the kernel
reports (decision 0036), and plybook never chooses an offset of its own (see the
plybook row of the known overlaps). Its angle rule goes to the kernel as a rule type on
`LayerExtent`, and the angle plybook binds equals the direction the kernel reports.
Owner's decision of 2026-12-04, after tidalshell's own layups were found to
compute geometry and laminates; shell-fem keeps its mesh-level `Layup` for meshes that are
not the kernel's.

### Shell model: shell-fem

The high-fidelity reference: shell and layered solid elements, the 3D blade model built
on the kernel's mesh with laminates from plybook, nonlinear statics, buckling of panels and
whole blades, through-thickness stresses and failure. Beam section properties extracted from a shell model are a
reference for anisotropic-section-model, not a replacement for it: shell-fem is a
reference, never a source, and none of its results is an input to another tool's `src/`.
Its curved, tapered, heated and drop-region cases are what the section and beam tools'
examples compare with. It reads a section of its blade mesh with the kernel's mesh probe
(`BladeMesh.section`, shell-fem #119), never by searching nodes by their distance from a
station, and binds laminates by layer key or label, not by wall kind. A geometry gap found
here is a kernel to-do, not a local workaround. shell-fem also owns the optional writers,
runners and readers of the external shell codes its own local checks use (Nastran,
CalculiX, Abaqus), lazily loaded; tidalshell imports them rather than keeping copies
([G-0024](https://github.com/samhughes-fea/repository-guidelines/blob/main/decisions/G-0024-local-and-global-verification-and-validation.md),
[solver adapters](solver_adapters.md)).

### Section: anisotropic-section-model

anisotropic-section-model (ASM) answers *what is this cross-section?* for one section at
one station: its 6 x 6 (and 4 x 4) stiffness, mass and centres, warping and GBT
cross-section modes, the section terms a beam code needs for geometric nonlinearity and
stability, stress and ply-stress recovery, failure exposures, layup derivatives, and the
station modifiers that act on that one section (pretwist, initial curvature, taper,
thermal and hygral section loads). It is the single source of section properties for
1d-fem, isotropic sections included.

The test for every function is **one section, given inputs, no span**: it can be written
for one cross-section from the section's geometry, its laminates and a few local rates,
with no span coordinate, no second station, no beam element and no beam mesh. ASM's own
manual holds the contract with 1d-fem in detail
([D10 · Package boundary](https://github.com/samhughes-fea/anisotropic-section-model/blob/main/docs/d/D10_package_boundary.md));
this table is the line with each neighbour, and where they disagree this table wins.

| Neighbour | ASM takes from it | ASM gives to it | ASM never |
|---|---|---|---|
| implicit-geometry-kernel | The section jet of decision 0041 (`ThinWalledSection.from_section_jet`, ASM #243) or a section cut: wall mid-lines, thicknesses, labels, kinds, junctions, the layer intervals placed on each wall in metres, the regions that tile the section (decision 0042), the section's solid mesh (decision 0049), wall curvature (decision 0029), the beam-axis frame's local rates (initial twist and the two curvatures, the Darboux vector of decision 0024) and geometric derivatives along the span (taper rates of the wall points, node velocities). Read by duck typing, never imported | nothing | cuts a blade, meshes a blade section's solid material (`SectionMesh.from_thin_walled` is a check tool only), offsets a wall to its outer mould line, decides where a ply, cap, web foot or trailing-edge fill lies in metres, or differentiates geometry along the span by cutting two stations |
| laminate-constitutive-model | Everything at a point of a ply or a laminate: Q, Q-bar, ABD and offsets, the wall's transverse shear stiffness (FSDT, with its shear correction), the 3D ply stiffness and its rotation to the section, expansion coefficients, free thermal and hygral strains (`HygrothermalEngine`), temperature-dependent properties, failure criteria, exposures and their stress gradients | nothing | computes a ply or laminate constitutive law, a strength criterion or a free strain itself, or keeps its own material or strength types beyond a thin adapter |
| plybook | The laminate of each wall or element, as the laminates map keyed by the kernel's layer, wall or element keys; ply angles about e1 of the kernel's E | nothing (layup derivatives, per ply angle and thickness, go to 1d-fem and tidalshell) | builds, chooses or edits a layup, applies a drop or stagger rule, or guesses a wall's laminate from its name; it does not import plybook |
| shell-fem | nothing in `src/` (shell-fem in tests and examples only, as a reference) | nothing (shell-fem never imports ASM) | builds a shell or solid model of the blade surface, or takes shell-extracted beam properties as an input to 1d-fem. ASM's wall elements, straight or curved, lie along the section contour in the section plane; they are not shell elements |
| 1d-fem | the local rates and section loads of one station, passed in as numbers: twist and curvature rates, taper rates, a temperature and moisture field over the section | the section under the versioned `SECTION_API` contract: D, M, centres, constants, second-order (Wagner), GBT geometric and Brazier terms, thermal and hygral section forces, stress and strength influence, layup derivatives | holds a span coordinate, a neighbouring station, a beam element, shape functions, assembly, a solve, a buckling half-wavelength or signature curve (except the scanned half-wavelength of the local wall buckling check, below), or a load case. The three reference beams (`TimoshenkoBeam`, `RestrainedTorsionBeam`, `GeneralizedBeam`) are the exception for beam elements: frozen, prismatic, for checking a section in tests and examples (ASM decision 0002) |
| tidalshell | parsed data and run inputs (the tool's `src/` reads no database) | section results; the adapters to the section codes (`external`: BECAS, PreComp, ANBA4, OpenSG, VABS) and their recorded numbers, which tidalshell imports (G-0024) | runs studies of reference or private blades against other section codes (tidalshell's global V&V) |

**Thermal and hygral loads** split three ways: laminate-constitutive-model gives each ply's
free strain for a temperature and moisture state; ASM integrates the restrained free
strains over one section into thermal section forces and the residual ply stresses, for
a field given on that section; 1d-fem carries the field along the span and applies the
section forces as beam loads. shell-fem applies hygrothermal states on its own mesh and is
the reference for both.

**Initial twist, curvature and taper** enter ASM only as local rates at the station, in
B, from the kernel's beam-axis frame and geometric derivatives, handed in by 1d-fem or
tidalshell. ASM never derives a rate from two cuts, with the one exception below. The
frame's turning along the span stays 1d-fem's.

**Section distortion** is the one exception to "no second station" (owner, 2026-12-26).
Where a section changes shape along the beam, its GBT distortional modes change with it,
and geometric rates alone do not give the modes' own rates. ASM may therefore compare the
section with the same section at neighbouring stations, for this purpose only
(`gbt_neighbours` and `gbt_step`, contract 3.21, ASM #398). 1d-fem chooses the stations and
the step and hands the sections over; ASM still holds no span coordinate, element or solve.

**Local wall buckling of one section** is ASM's, as an optional check (owner, 2026-12-30,
[ASM #657](https://github.com/samhughes-fea/anisotropic-section-model/issues/657)): do the
walls of this section buckle under the wall forces at this station? The half-wavelength is a
number the check scans, up to a longest one the caller gives. It is not a position along the
span, so the section still has no span coordinate, second station or beam element. The check
changes no stiffness, mass or stress, and sets no limit or safety factor. The blade buckling
as a beam, and GBT buckling along a member with its signature curve, stay 1d-fem's; panels and
whole blades stay shell-fem's. The check is not in an ASM release yet.

### Beam: 1d-fem

Everything along the span is 1d-fem's: elements, assembly, supports, solver load cases and
every solve. 1d-fem never computes a section's stiffness itself: it reads sections
through its section provider (ASM), under the versioned `SECTION_API` contract agreed
between the two repositories (a change is a new contract version in both).

- No section integral or correction is computed in 1d-fem, curvature and pretwist
  corrections included: every section on a curved or twisted element is solved by the
  section model with its local rates.
- Rates come from the kernel's reference axis, not from differencing 1d-fem's own
  stations or an axis polyline of its own. The frame's turning between stations stays
  1d-fem's.
- Strength: the section model checks one station; 1d-fem builds the envelope along the
  span from those station checks.
- Laminates for a kernel blade come from plybook's binding; 1d-fem's own region rule
  (`region_laminate.txt`) is for hand-written jobs.

### Aerodynamics and rotor: bem and rotor-dynamics

bem is steady blade-element momentum for one blade: outer shape in, an aerodynamic load
case in the blade frame out. It owns everything about the aerodynamics that needs no
mesh: the BEM solve and its corrections (Prandtl, Buhl, the Ning guaranteed-convergence
fallback), parked rotors, sheared and yawed inflow, rotor totals (thrust, torque, power,
Cp, Ct), the section polars (XFOIL as a polar provider, Viterna extrapolation, spanwise
interpolation) and the chordwise Cp at each station's solved angle of attack. Aerofoil
coordinates arrive as input, so bem never imports the kernel; tidalshell passes the
kernel's aerofoil so the pressures match the meshed shape. Mapping that Cp onto the
shell's skin elements, the residual traction that keeps the totals equal to BEM, and the
PLOAD4 cards are tidalshell's, because they need the mesh and the solver deck (owner
2026-12-03).

bem also owns the loads a blade takes from the water around it, because they follow from
the outer shape and the fluid with no mesh (owner, 2026-12-26). Per station, and with
fluid density, depth and vapour pressure as inputs, these are the added mass of the
section (heave and pitch), the buoyancy per length and the cavitation margin. The kernel
gives the geometry they need (`chord_point`, `oml_area`); 1d-fem and shell-fem put the
coefficients they are handed on their elements and solve; tidalshell keeps the site
(currents, waves, depth) and the blade's position in it. The inputs that still
compute them in 1d-fem and shell-fem are listed under
[the water loads](#known-overlaps-in-the-water-loads).

rotor-dynamics assembles a rotor from blade modal models, hub, shaft and load series. It
never computes blade modes or sections: centrifugal stiffening and the blade eigenproblem
stay in the tool that produced the modes (1d-fem, later shell-fem).

### Grid convergence: gci

gci owns grid convergence and numerical uncertainty for any grid-based result (owner,
2026-12-29): the observed order, the Richardson extrapolation, the grid convergence index
and the verdict on whether the grids converge. Grid sizes and results go in as numbers, so
it knows nothing of beams, shells or sections and imports no tool of the suite. The tool
that has the mesh measures its grid size (such as shell-fem's `mesh_size`) and runs the
grids. A tool's local checks choose their own grids and limits; tidalshell chooses them for
checks across tools. No other repository keeps its own copy of the formula; the copies that
remain are listed under
[the grid convergence index](#known-overlaps-in-the-grid-convergence-index).

### Load cases: four meanings, four owners

"Load case" names four different things in the suite. Use the qualified name.

| Term | Owner | What it is |
|---|---|---|
| DLC template | the design standards database, with each rotor's DLC parameters in the blade catalogue | the site-invariant rows of one standard's DLC table and the standard's partial safety factor tables, as data; a rotor's operating speeds, controller states and faults |
| Design load case | tidalshell | a template row bound to a rotor and a site and expanded into operating points: wind or current conditions, rotor speed, pitch, yaw, gravity and the factors that apply. tidalshell builds the cases, chooses which ones a study runs, applies the factors and forms envelopes across cases (`src/loads/`) |
| Aerodynamic load case | bem | the distributed lift, drag and pitch moment in B and the chordwise Cp, for one operating point tidalshell hands it. Mapping it onto a mesh (PLOAD4) is tidalshell's |
| Solver load case | shell-fem, 1d-fem | one set of applied loads and supports for one solve. A tool's envelope (for example 1d-fem's) is the extreme of its own responses over the solver load cases it is given; which cases those are, and their factors, is tidalshell's |

No tool's `src/` reads a DLC template or a site file, and no tool holds a partial safety
factor of a standard. A tool that needs a factor takes it as an input.

### Databases (private)

The input databases are private repositories and are not named in this public
repository: a blade catalogue (blade definitions as windIO YAML, their primary sources,
published and external results, turbine models, each rotor's design load case
parameters), a materials database (coupon data and fitted material cards) and a design
standards database (DLC templates, partial safety factor tables, standards extracts and
reviews). Each is the source of truth for its own kind of data, and none holds analysis
code beyond format conversion.

They are inputs to orchestrators, not to tools: tidalshell is one consumer, and other
orchestrators and the private projects that run studies may read them too. tidalshell
reads them from separate, git-ignored checkouts named by settings: `PRIVATE_DATA_DIR` (blade catalogue), `PRIVATE_STANDARDS_DIR` (design
standards) and `PRIVATE_MATERIALS_DIR` (materials), see
[`tidalshell.io.private_data`](../src/io/private_data.py). It loads the records and hands
them to the tools as data, as any orchestrator does. A tool's installed package (`src/`) never opens a database or
depends on one; a tool's own tests, examples and validation scripts may read a local
checkout through the same settings and skip when it is absent (the blade catalogue's own
rules). plybook goes further and never reads a database at all. Never commit a checkout, a submodule or copies of the files, and never
commit results computed from them: the studies that run on private data, and their
results, live in a private project.

**Material cards.** Three kinds of card exist, each with one home:

| Card | Source of truth | What it describes |
|---|---|---|
| Design ply | the blade's own definition in the blade catalogue (its windIO `materials` block) | the ply a published blade was designed with |
| Fitted | the materials database | one tested laminate state, with measured principal-axis statics and S-N fits; fields not measured are marked missing |
| Curated | the materials database | a ply from coupon or manufacturer data, with a page citation |

Any other list of design plies (a materials index in the blade catalogue, a design-ply
mirror in the materials database) is a derived index, never a second source: a run loads
design plies from the blade's definition. The orchestrator chooses per run which kind a
ply book uses and turns the card into a laminate-constitutive-model `MaterialCard`. A
fitted card is not a ply card as it stands (no ply thickness, out-of-plane constants
often missing), so the conversion reports every missing field and never fills one by
estimate. laminate-constitutive-model owns the card type and a small handbook library for
its examples, not a material library of record.

A database never stores the output of the suite's own codes: a benchmark that checks a
code against its own output proves nothing.

### Orchestrator: tidalshell

tidalshell decides which tool runs on which input and in what order, pins the suite
([`suite_manifest.toml`](../suite_manifest.toml)), adapts one tool's contract to the
next, writes and runs external solver decks (Nastran, MYSTRAN, CalculiX, Abaqus,
OpenFAST), builds design load cases and envelopes, and compares every tool with the
others on the same model.

It is the adapter for end-to-end studies (owner 2026-12-04): every solver of a family,
the suite's own tool and the external codes alike, takes the same model built from the
kernel's geometry and plybook's laminates, and returns one comparable result. That
covers the shell FE codes (shell-fem against Nastran, MYSTRAN, CalculiX, Abaqus), the
section codes (anisotropic-section-model against BECAS, PreComp, SONATA, ANBA4, VABS and
OpenSG; [references](https://samhughes-fea.github.io/anisotropic-section-model/v/index.html#external-section-codes)) and the
beam and aeroelastic codes (1d-fem and bem against OpenFAST).

Verification and validation is local in the tools and global here
([G-0024](https://github.com/samhughes-fea/repository-guidelines/blob/main/decisions/G-0024-local-and-global-verification-and-validation.md),
owner 2026-12-04). A tool checks its own formulation against closed forms, published
benchmarks and proven external programs on the same model, and owns the adapter to each
program those checks use. tidalshell runs the global checks: reference blades against
their published studies, whole-system codes such as OpenFAST, and cross-tool comparisons
such as beam against shell. One program, one adapter, one owner: tidalshell imports a
tool's adapter and writes its own only for programs no single tool needs (OpenFAST,
MYSTRAN). The design is in [solver_adapters.md](solver_adapters.md).

It never re-implements a tool. When tidalshell needs something a tool does not yet
provide, the change goes into that tool (released, then the pin is bumped here), not
into a local copy. Adapters convert between contracts; they do not compute physics or
geometry of their own.

## Subjects that cross several tools

Some subjects touch three or four tools. Each part of them has one owner:

| Subject | Who owns which part |
|---|---|
| A ply | plybook: what it is (card, angle rule, order, drop schedule). Kernel: where it lies in metres. laminate-constitutive-model: how it behaves. The section, beam and shell tools take the bound laminate |
| A fibre angle | plybook: the rule, as a rule type on `LayerExtent`. Kernel: the reference frame (`e1` the projected axis tangent, decision 0046) and the direction an angle gives at a point on the surface (`fibre_direction`, frame E), with no default angle of its own. laminate-constitutive-model: the ply frame M and the rotated stiffness |
| A ply drop | plybook: the drop schedule and its rules. Kernel: where it lies, and the drop station that reports it at its exact span position with the ply's key (topology events carry no ply keys). Section model: the section on each side and its end effects at one station |
| Twist, curvature and taper | Kernel: one measured twist and the frame's Darboux rates (decision 0035), taper rates at fixed `t`, analytic, in B. Section model: the twisted, curved or tapered section at one station. 1d-fem: the turning of the frame between stations |
| Thermal and hygral loads | laminate-constitutive-model: each ply's free strain for a given state. Section model: the section forces and residual ply stresses for a field on the section. 1d-fem: the field along the span and the beam loads. shell-fem: the reference. The field itself is an input |
| A mesh | Kernel: every mesher that turns geometry into a blade or section mesh, and the Gmsh comparisons that check it (owner, 2026-12-30). 1d-fem and the section model: the division of their own model (beam nodes, `WallMesh`). Any tool: small hand-made test meshes and mesh file readers. tidalshell: runs that solve on the kernel's meshes, such as mesh convergence of a result |
| A wall junction (a web on a cap, a corner, a closure) | One rule for every junction (owner, 2026-12-25): the geometry stays on the mid-surfaces, and each wall's stiffness and mass count only the material really there. Kernel: where walls meet, and the overlaps and offsets that follow from the layer intervals. Section model: the rule itself for beam sections (`junctions="faces"`, ASM #388; an option, not yet the default) and the joint's flexibility. shell-fem: the same rule on its own elements, checked against solids; it does not take the section model's numbers. plybook: the laminates only. 1d-fem: passes the choice through |
| Water loads | bem: added mass, buoyancy and cavitation margin per station. Kernel: chord points and displaced area. 1d-fem and shell-fem: the matrices and load vectors from the coefficients handed to them. tidalshell: density, depth, currents, waves and the blade's position |
| Stresses at a laminate's edge or a ply drop | laminate-constitutive-model: solutions that need only the laminates, the direction of the edge and the local strains or resultants, with no mesh in the plane (its decision 0005): a straight free edge (built on its main, #150), then the energy release rate there, holes and square ply drops (planned). shell-fem: solid elements for tapered drops, holes about as small as the laminate is thick, and corners. Shell and section tools call the solution and pass their local loads |
| Buckling | Section model: local wall buckling of one section, as an optional check with the half-wavelength scanned as a number (owner, 2026-12-30). 1d-fem: the blade buckling as a beam, and GBT buckling along a member. shell-fem: panels and whole blades. Whether a load factor is good enough is for whoever selects the section |
| Strength | laminate-constitutive-model: the criteria and exposures at a point. Section model: ply stresses and exposures at one station. 1d-fem: the envelope along the span. tidalshell: design load cases and their factors |
| Layup derivatives | plybook: the design variables and what each one moves. Kernel: geometric derivatives `dX/dp` of the blade field (decision 0045). laminate-constitutive-model: derivatives of ply stiffness and free strain. Section model: derivatives of section quantities. 1d-fem: the chain through the span solve |

## Coordinate frames

One set of frames for the whole suite, defined by implicit-geometry-kernel (its R1 and R8
manual pages, decisions 0001, 0022 and 0025). Owner's decision of 2026-12-03: the
kernel's frames are the reference, every tool exchanges vectors in them, and a tool that
deviates is brought into line with the kernel, never the other way round. A tool may
compute in any frame internally (shell-fem's and 1d-fem's element frames,
anisotropic-section-model's engine frame); everything that crosses a repository boundary
is in these frames. `[frames]` in `repos.toml` is the machine-readable list.

| Frame | What it is | Defined by |
|---|---|---|
| R | Rotor: radius r and r/R. Maps the span only, r = z + R - L (R1.13) | implicit-geometry-kernel |
| B | Blade: origin on the pitch axis, X flapwise towards the suction side, Y edgewise towards the trailing edge, Z from root to tip; right-handed; the section appears twisted | implicit-geometry-kernel |
| S, S' | Station: B without the twist (chord-aligned); S' has its origin at the centroid | implicit-geometry-kernel |
| C | Contour of a wall mid-line: e_s along the arc, e_n into the section on the skin, e_Z | implicit-geometry-kernel |
| E | Laminate: e3 the shell mesh normal (out of the section on the skin, towards the trailing edge on webs, +Z on ribs and the tip), e1 the reference axis tangent `d3` projected onto the surface (+Z on a straight axis; the chordwise fallback on ribs and the tip, flagged), e2 = e3 x e1 (`mesh.shell.frames.reference_frames`, R8.22). Decision 0044: on a bent axis e1 follows `d3`, not `+Z`, so ply angles about e1 moved on prebent or swept blades (kernel 0.9.17, #438). The blade field's `reference_frame` gives the same frame off the mesh (decision 0046) | implicit-geometry-kernel |
| M | Ply material: E turned by the ply angle about e3, counter-clockwise; 1 is the fibre. The kernel names no ply or fibre (decision 0001) | laminate-constitutive-model |
| D | Axis section frame (beam axis; decision 0035): d1 along the chord towards the trailing edge, d2 = d3 x d1, d3 the reference-axis tangent; the rotation-minimising frame turned by the measured twist. `blade.reference_axis_frames` gives its rows and its Darboux vector (prebend, presweep, pretwist rates) in it (R1 item 12, R8.27) | implicit-geometry-kernel |
| xyz | The kernel's Cartesian order: x towards the trailing edge, y towards the suction side, z root to tip. B in swapped order, a reflection of B; cuts and meshes are built in it (R1.11) | implicit-geometry-kernel |

Rules at every boundary:

1. **Vectors in B, (X, Y, Z) order.** Forces, moments, displacements, rotations,
   generalised strains and section matrices are given in B, flapwise component first.
   Section quantities keep the kernel's names (EI_flap = E I_YY,B, EI_edge = E I_XX,B).
2. **The kernel's Cartesian order is a reflection of B.** Cuts and meshes are built in
   (x, y, z) with x = Y_B, y = X_B, z = Z. Vectors read in B by swapping their first two
   components; moments, rotations, curvatures and twist rates also change sign (R1.27 to
   R1.29). Use `frames.transform_vectors_swapped_to_B` and `SWAPPED_TO_B_WRENCH`; never
   swap the components of a pseudo-vector by hand.
   Kernel outputs declare the frame and kind of each array, and the kernel's typed
   vectors and tensors carry them (kernel plan CR14, R1.30 to R1.33):
   `frames.typed_field(output, name).to("B")` needs no convention from the caller.
3. **Twist is the kernel's measured twist** (decision 0035): the chord line's angle in
   the plane normal to the reference axis, from the rotation-minimising frame, with the
   sense of theta (R1.3): positive turns the leading edge towards the pressure side
   (towards feather). On a straight axis it is the same number as windIO's and BeamDyn's
   twist; on a prebent or swept axis it is not, and the authored twist about z is an
   input convention converted once at import. `BladeGeometry`'s nose-up input
   tau = -theta is an input convention of the kernel only; no tool reports it.
4. **Frame maps come from the kernel.** Twist, pitch-axis shift, the swapped-order
   reflection and E are taken from `implicit_geometry_kernel.frames` and
   `mesh.shell.frames`, not re-derived. A frame a tool needs and the kernel lacks is a
   kernel to-do (decision 0009).
5. **The turbine is tidalshell's.** Hub, azimuth, precone, tilt, yaw and shaft are not in
   any tool. tidalshell passes gravity, the rotation vector and the inflow to each tool
   as vectors in B for each load case, and gives rotor-dynamics the blade-to-hub
   transform. bem keeps yaw, tilt and precone as scalar inputs of its physics.
6. **Voigt columns say their order and shear factor.** A kernel tensor written as a
   column (curvature, second moments of area, metric) carries its order and shear factor
   with it. Voigt conventions of laminates, materials, strains and stresses belong to
   laminate-constitutive-model and the solvers; the kernel maps no stiffness.
7. **Published formats convert at the reader.** windIO, BeamDyn and OpenFAST tables
   convert to and from B in the tool that reads or writes them, in one named function.

### Known frame deviations

Each is to be brought into line with the table above (owner, 2026-12-03):

| Where | Deviation |
|---|---|
| anisotropic-section-model | Public results in B since 0.12.0 (section contract 3.0). Its engine frame is now called A (ASM #163); its twist and swapped-order maps stay its own constants in `axes.py`, because it may not import the kernel, and a test checks them against `implicit_geometry_kernel.frames` (ASM #165) |
| 1d-fem | Blade interface (`interfaces/blade`) takes the section model's swapped order as its blade frame; job axes X = span |
| bem | Blade frame labelled x towards the trailing edge, y towards the suction side; span coordinate called z although it is the radius r |
| shell-fem | Blade layer (`load_library/blade_loads.py`, `blade_static_simulation.py`, section cuts) in the kernel's Cartesian order. The 0-degree axis of every element, ribs and tip included, is the kernel's E since shell-fem #185 |
| tidalshell `src/mesh/axes.py` | Own material axes; the rib axis is the twisted chord, not the kernel's E |

## Known overlaps in tidalshell today

tidalshell predates the split into tools, and some of its own code still sits on the
tools' side of these lines. Each one is to be moved out or replaced by the tool, not
extended, by the path in [Resolving an overlap](#resolving-an-overlap): where the tool
already has the capability, tidalshell switches to it and deprecates its copy; where it
does not, the gap is filed in the tool first. Progress is kept in
[status](status.md) ("Retire tidalshell's copies of tool code"):

| tidalshell code | Belongs to |
|---|---|
| `src/geometry/stacks.py` (one plybook stack per wall kind on the parametric blade, `install_stacks`) | implicit-geometry-kernel (where each ply lies), once the parametric blade's plies are layer extents like a windIO blade's |
| `src/geometry/comparison.py` (`comparison_shell_mesh`, the Gmsh remesh behind `kernel_mesh=False`) | implicit-geometry-kernel (every mesher, and the Gmsh comparisons that check its meshes) |
| `src/mesh/shell.py` tags and `src/geometry/production.py` (`_side`, `_feature_id`) | implicit-geometry-kernel (element surface, partition, bay, side, root and tip node sets) |
| `src/strength/recovery.py` (mid-surface strains from a shell solution; ply rotation and stiffness are already laminate-constitutive-model's) | shell-fem (recovery on its model) |
| `src/strength/factors.py` (GL2010 material factors in code) | the design standards database's partial safety factor tables, read at run time |

## Known overlaps at anisotropic-section-model's boundaries

Found by the ASM boundary audit of 2026-12-05 (ASM `b3dd062`, 1d-fem `32b06d50`,
laminate-constitutive-model `4998f81`, shell-fem `890ba91`, plybook `644d879`, kernel
`3b5fd21`). Each is to be moved to its owner or replaced by it, not extended; the fix is
made in the owner and released, then the consumer drops its copy.

| Where | What it does today | Belongs to | Fix |
|---|---|---|---|
| ASM `thin_walled/laminate.py` (`PlyMaterial`, `Ply`, `WallLaminate`) | Its own classical laminate theory: Q, ABD, offsets and the transverse shear stiffness `H` with its own shear correction | laminate-constitutive-model | Done (ASM #129, 0.17.0): the wall law and ply stiffness are LCM's; `WallLaminate` is the wall-axes adapter; `PlyMaterial` and `Ply` are deprecated, removal now set for 0.22.0. Mindlin walls take `H` from LCM |
| ASM `solid/material.py` (`SolidMaterial`, `material_axes`, `bond_matrix`) | Its own 3D orthotropic stiffness and its rotation to the section | laminate-constitutive-model (3D elasticity) | Done (ASM #137, 0.18.0): 3D constants from LCM's `ElasticProperties3D.from_ply_constants`, rotation from LCM's `ply_axes_3d` / `bond_matrix_3d`; `SolidMaterial` stays a thin adapter; `solid.bond_matrix` deprecated, removal now set for 0.22.0 |
| ASM `ply_failure.PlyStrength` | Its own strength type, converted to LCM's for every call | laminate-constitutive-model (`StrengthProperties3D`, `PuckParameters`) | Done (LCM #73 `MaterialStrength`, 0.7.0; ASM #131, #137, 0.18.0): per-material Tsai-Wu and Puck settings live in LCM (owner, 2026-12-09); `PlyStrength` is a deprecated alias, removal now set for 0.22.0; Puck's `R_TT` from LCM (ASM #177); 1d-fem moved (#166) |
| ASM `solid/from_geometry.py` (`section_mesh_from_cut`) | Places plies in metres on a kernel cut: skin stacked inward from the outer mould line, caps stacked inside the skin, web feet moved to the cap's far face, trailing-edge fill | implicit-geometry-kernel (kernel BG-106 and gap G35, the solid mesh of decision 0049; G30 for ply placement) | The kernel meshes the section's solid material (owner, 2026-12-15, superseding the owner's 2026-12-05 line that ASM meshes the kernel's regions into its own elements). The kernel builds and releases the solid mesh; ASM adds an adapter from it to `SectionMesh`, deprecates `section_mesh_from_cut` and removes it one minor release later; 1d-fem's blade solid sections switch with it. ASM keeps `from_thin_walled` as a check tool with no new features (owner, 2026-12-30), and `rectangle` and mapped patches as small test meshes. State: the kernel's mesh is released (0.9.15), the adapter is on ASM main (#364, #367), and `section_mesh_from_cut` is deprecated in ASM 0.22.0 (ASM #375). 1d-fem's blade jobs, example and validation, and tidalshell's sections benchmark, take the kernel's mesh (1d-fem #297). The old mesher stays in ASM and 1d-fem as the way round the blade sections the kernel's mesh cannot be used on yet (sections where the outline or an element folds), and goes once there are none |
| ASM `thin_walled/taper.py` (`section_taper_from_geometry`) | Cuts the blade at two stations a distance apart and differences them for the taper rates | implicit-geometry-kernel (geometric derivatives along the span) | The kernel's section jet carries its rates (`SectionJet.rates()`, #302, kernel 0.9.12; gap G33, implicit-geometry-kernel #244); ASM reads the jet (ASM #243), and 1d-fem's blade job feeds the taper from `rates()` (1d-fem #247). `section_taper_from_geometry` still cuts twice for any other caller; deprecating it is still to do. Rates already enter ASM in B: `SolidSection(node_rates=)` (ASM #165); `section_taper` of two given sections stays as a check |
| ASM `thin_walled/matched_walls.py` (`matched_sections`) | Pairs the points and walls of neighbouring blade cuts (by web, corner, layer edge and arc) so that the section distortion can compare them | implicit-geometry-kernel (which material point of one cut is which of the next is geometry along the span) | The kernel gives neighbouring cuts of a blade on the same walls; 1d-fem's blade job uses them; ASM deprecates `matched_sections`. Waits on the kernel (implicit-geometry-kernel #548) |
| ASM `thin_walled/from_geometry.py` (`laminate_lookup`) | Falls back from a wall's label to its region, then its kind, to find a laminate | plybook (binding layer keys to laminates) | Done (ASM #163): exact labels, or a callable binder such as plybook's; the region and kind fallback is deprecated, removal now set for 0.22.0 |
| ASM docs, "engine frame E" | Names ASM's internal frame E, the letter of the kernel's laminate frame E | the kernel's frame names | Done (ASM #163): the manual calls it engine frame A |
| ASM, ply angles | Wall axes (x, s, n) with n = x cross s; the map from plybook's angle about e1 of the kernel's E to ASM's `theta` and stacking direction is not written down | implicit-geometry-kernel (E), plybook (angles) | Done (ASM #165): `axes.ply_angle_from_laminate_frame`, tested against the kernel's `reference_frames` on a blade mesh |
| ASM `SCOPE.md` | "Section builders (2D meshes, geometry-kernel cuts)", "benchmarks against external results"; no plybook or tidalshell row in Out of scope | this document | Done (ASM #165) |
| shell-fem `post_processing/beam_section_properties.py` `transform_beam_stiffness` | Moves a 6 x 6 to another reference point and angle | ASM (`axes`) | Accepted: shell-fem may not import ASM; its extracted properties are a reference only |

## Known overlaps between the kernel and plybook

By the path in [Resolving an overlap](#resolving-an-overlap); "now" means the owner already
has what the fix needs.

| Where | What it does today | Belongs to | Fix | Waits on | State |
|---|---|---|---|---|---|
| plybook `PlyBook.laminate(keys, thicknesses, z, offset=)` (0.2.0) | Builds the laminate from the kernel's keys and thicknesses, with an `offset` the caller passes through (shell-fem passes the mesh eccentricity) | implicit-geometry-kernel (the layer intervals `[n0, n1]` and every offset derived from them, decision 0036) | plybook builds the laminate from the kernel's layer intervals and derives its offset from them; the free `offset` argument is deprecated; a check that the derived offset equals the kernel's eccentricity | the kernel's layer intervals (`mesh.layer_intervals`, `CutLayerAssignment.intervals`, `blade.point_layers`, #287 and #291), released in kernel 0.9.12: now | open |
| implicit-geometry-kernel `blade.stations.PlyDrop` | A geometry-only thickness ramp in a chord-fraction and span window, with its own taper, outside the layer extents | plybook (drop rules: stagger, ramp ratio, plies per step, producing layer extents the kernel places) | the kernel deprecates `PlyDrop` in favour of plybook's drop rules handed in as `LayerExtent`s, then removes it; a consumer that used it moves to a ply book | a kernel deprecation release (filed in the kernel's plan) | open |

## Known overlaps at 1d-fem's boundaries

Each is to be moved to its owner or replaced by it, not extended, by the path in
[Resolving an overlap](#resolving-an-overlap). "Waits on" names what must be released
first; "now" means the owner already has it.

| Where | What it does today | Belongs to | Fix | Waits on | State |
|---|---|---|---|---|---|
| 1d-fem `pre_processing/element_library/section_curvature.py` (`with_curvature`, `with_pretwist`) | A Winkler curvature and a pretwist correction of a section, used when a section is not solved again by the section model | anisotropic-section-model (the section on a curved, twisted beam) | Curved elements call the provider's `with_curvature` through `onedfem.sections.element_curvature` (1d-fem #239) and `section_curvature.with_curvature` is deprecated (removal in 1d-fem 0.9.0); the local integral stays only as the fallback for a provider older than contract 3.7, then goes; a test checks that no function in `src/` integrates over a section | now: `with_curvature` is in ASM's contract (ASM #241) and 1d-fem requires contract 3.21, so every provider that declares its contract has it; only the fallback's removal is left | in progress |
| 1d-fem `[Section_Mesh_2D]` jobs (`pre_processing/section_job.py`) | Mesh a user's own section from its wall lines with ASM's `SectionMesh.from_thin_walled` | implicit-geometry-kernel (every mesher) | Proposed: the jobs keep the frozen mesher as it is, then move to the kernel's section mesher, with a comparison before and after (blade sections: 1d-fem #286) | a kernel entry from wall lines, points and offsets that carries ply tags, laminate offsets, junction choices and mesh velocities; and the owner's decision, because results could change and the kernel would no longer be optional for these jobs | open |
| 1d-fem `RegionLaminates` (`region_laminate.txt`) on kernel blades | Decides a region's laminate from a label, region and kind rule | plybook (binding layer keys to laminates) | plybook ships a binding in the shape 1d-fem's blade jobs accept; kernel blades use it as the main path; the region rule stays, documented, for hand-written jobs | a plybook release with that binding | open |

## Known overlaps in the water loads

bem has owned these since 2026-12-26 and has the formulas since 0.3.0. 1d-fem
takes the coefficients from the caller, and tidalshell gets them from bem
(`src/loads/water.py`, `src/aero/pressure_map.py`). What is left is the inputs that
still compute them in the structural tools:

| Where | What still computes them | State |
|---|---|---|
| 1d-fem `element_library/added_mass.py` | flat-plate added mass and pitch added inertia from fluid density and chord | deprecated, removed in 1d-fem 0.9.0 |
| 1d-fem `element_library/hydrostatic.py` | buoyancy from fluid density and displaced area | deprecated, removed in 1d-fem 0.9.0 |
| shell-fem `element_library/added_mass.py` | flat-plate added mass from fluid density and chord | next: a coefficient from the caller, then the same deprecation; tidalshell does not use it |

## Known overlaps in the grid convergence index

gci owns the formula since 2026-12-29. Every copy below was run beside gci's
`grid_convergence_index` (main, 9ead20a) on the same three-grid examples.

| Where | What it does today | Against gci | State |
|---|---|---|---|
| shell-fem `processing/diagnostics/gci.py` (`grid_convergence_index`, `GCIResult`) | the same procedure, used by its `mesh_convergence_study` and by tidalshell | the same numbers in every example | waits on gci's fixes (gci #12) and first release |
| tidalshell `scripts/partition_convergence.py` (`gci_table`), `examples/laminate_sampling_gci.py`, `tests/test_partition_gci.py` | no formula of its own: calls shell-fem's | the same numbers for all nine recorded results | calls gci once it is released (#134: two recorded values then have no order) |
| 1d-fem `verification/` and `validation/` (`_richardson_gci`, 12 copies) | a formula for grids refined by exactly 2 each time | the same for converging results at that ratio; no value for an oscillating result, and a wrong one at any other ratio | reports only, outside the package; to call gci once it is released |

## Adapter work still to do

Each item brings the suite into line with G-0024 (one adapter per program, owned by the
tool whose local checks use it):

| Where | To do |
|---|---|
| 1d-fem `validation/iea15mw_sections/make_precomp_reference.py` | builds PreComp inputs itself; import anisotropic-section-model's PreComp adapter (`external.precomp`, ASM #140): now |
| tidalshell `src/export/bdf.py`, `src/export/abaqus.py` | writers of whole-blade Nastran and Abaqus decks beside shell-fem's; move onto shell-fem's writers ([solver adapters](solver_adapters.md#where-each-adapter-lives)). The CalculiX one has moved (#85) |

What stays in the tools: shell-fem's backends and its CalculiX cross-check examples,
anisotropic-section-model's BECAS same-mesh benchmark (its own writer, reader and recorded
numbers, never BECAS itself), and every comparison with published numbers.

## How a boundary moves

When work needs a capability on the other side of a line, the line does not bend:

1. **The owner builds first.** A capability that belongs to another tool lands there, in
   its own release; the consumer then pins that release and adds only an adapter. A
   stop-gap in the consumer is listed under the known overlaps until it goes.
2. **Upstream ships before downstream.** A new contract field goes out in the sending
   tool's release before the receiving tool's pull request pins it (for example the
   section model before 1d-fem).
3. **The record moves with the work.** Each piece of work names the boundary it crosses
   before it starts, and the pull request that moves a line, or adds or changes a
   hand-off, updates this document and `repos.toml` in the same round.
4. **Stations stay stations.** The section model takes everything as values at one
   station; nothing gives it a span coordinate or a neighbouring station, except the
   neighbouring sections of a GBT section that changes shape (owner, 2026-12-26). The
   half-wavelength of its local wall buckling check is a scanned number, not a station.

### Resolving an overlap

Every overlap listed in this document is resolved the same way, and each row says where
it stands:

1. **Listed.** The overlap gets a row here, naming the code, its owner and the fix.
   The consumer does not extend the copy from then on.
2. **Filed with the owner.** An issue in the owning tool describes the capability the
   consumer needs, without naming the consumer's project (in the kernel, a row in its
   consumer adapter gaps table with the `consumer-gap` label).
3. **Built and released by the owner.** Rule 1 above; the owner's release notes say
   which hand-off changed.
4. **Adopted by the consumer.** The consumer pins that release, switches to it, and
   deprecates its own copy with a removal version (deprecate before removing); a test
   checks the consumer now matches the owner.
5. **Closed.** The row reads "Done", with the pull requests and the removal version;
   once the copy is removed in a release, the row is dropped.

If the owner turns the capability down, the maintainer decides where it goes
instead, and the row and `repos.toml` change with that decision.

## Deciding where something belongs

Ask in order and stop at the first yes:

1. Is it shape, position or topology, measurable in metres or radians without knowing a
   material? implicit-geometry-kernel.
2. Is it the behaviour of a ply or a laminate at a point? laminate-constitutive-model.
3. Is it which ply is where, what it is made of, or a rule for laying up and dropping
   plies? plybook.
4. Can it be written for one cross-section with no span coordinate, given the section's
   geometry, its laminates and local rates? anisotropic-section-model.
5. Is it along the span of a beam? 1d-fem.
6. Does it need the full 3D shell or solid model? shell-fem.
7. Is it a fluid load on one blade, in air or water, from its outer shape? bem.
8. Does it couple several blades through a hub and shaft? rotor-dynamics.
9. Is it how far a result on a grid is from its grid-free value, whatever the result? gci.
10. Is it an input or a published result, not computed by the suite? A private
   database (blades, measured materials or design standards).
11. Is it about running, comparing or reporting the tools together, or a program no
    single tool's own checks need? tidalshell. (A program one tool's local checks use
    is that tool's adapter, G-0024.)

If two tools would both need it and compute it the same way, it belongs in the lower one
of the two, so they share one answer.
