# tidalshell

Parametric **implicit-tree / explicit-leaf** geometry kernel that turns a composite tidal
(or wind) rotor blade definition into a conformal **CQUAD4 shell model for Nastran**, with
per-element layups (PCOMP/MAT8), feature tags, material axes (THETA), RBE3 tied junctions,
hydrodynamic loads (XFOIL + BEM → PLOAD4), section properties and blade axes.

```
parameters (JSON) ─▶ implicit-geometry-kernel blade (the trailing edge is the kernel's)
                  ─▶ kernel shell mesh (production) or Gmsh comparison remesh of that
                     same shell graph
                  ─▶ properties (real laminate stacks, cap offset in PCOMP Z0;
                     bond and core stay materials, not shell geometry)
                  ─▶ Nastran / CalculiX decks + sidecar JSON
bem: XFOIL polars ─▶ steady BEM (Prandtl, Buhl, Ning fallback) ─▶ XFOIL Cp ─▶ PLOAD4 (here)
```

**Where things stand:** [docs/status.md](docs/status.md) (done, in progress, to do,
decisions). tidalshell is the public engine: it holds no blade, material or
design-standard data and no results computed from them. Runs on reference blades read
private data from the folders that `PRIVATE_DATA_DIR`, `PRIVATE_STANDARDS_DIR` and
`PRIVATE_MATERIALS_DIR` name ([docs/setup.md](docs/setup.md#private-data)). What each repository of the suite owns, and the hard lines between
them, are in [docs/boundaries.md](docs/boundaries.md) (registry: [repos.toml](repos.toml)). The external section codes (OpenSG, VABS, BECAS, ANBA4, PreComp)
and their documentation are listed by anisotropic-section-model, which owns their
adapters ([external section codes](https://samhughes-fea.github.io/anisotropic-section-model/v/index.html#external-section-codes)). Short demonstrations of single mechanisms, with
figures, are in [examples/](examples/README.md).

## Quick start

```bash
pip install -e .[validation,dev]   # numpy, scipy, gmsh, pyNastran, matplotlib
python -m tidalshell build --preset coarse -o out                 # mesh + deck
python -m tidalshell build --loads xfoil -o out                   # + hydrodynamic PLOAD4
python -m tidalshell example my_blade.json                         # editable parameters
python -m tidalshell build my_blade.json --preset medium -o out
python -m tidalshell build --loads analytic --solve mystran -o out  # + MYSTRAN SOL 101/103
```

### Design loads and strength (placeholder site data)

```bash
python scripts/load_envelope.py --case x2 --out runs/envelope  # root flap-edge-torsion envelope
python scripts/design_cases.py --case x2 --out runs/design     # FE + ply failure, critical states
python scripts/size_laminate.py --case x2 --out runs/sizing    # monolithic sizing (FI <= 1)
python scripts/ply_failure.py --case x1 --out runs/strength    # default operating loads only
```

The design load chain: the DNV-ST-0164 rows of the design standards database's template on the
placeholder site file (`tidalshell.loads.tidal`: sheared current, linear waves, 30 m depth,
sealed-blade hydrostatic pressure; needs a design standards checkout) -> each case swept
over blade azimuth -> root loads by statics -> envelope and critical states along directions in the
flap-edge plane and flap-edge-torsion space (`tidalshell.loads.envelope`) -> MYSTRAN static
per critical state -> ply stresses and Tsai-Wu, Tsai-Hill, Hashin and maximum-stress failure
indices (`tidalshell.strength`, FI = 1 / strength ratio, no partial safety factors). Every
number from this chain is a placeholder until real site data and factors are supplied.

On a sealed blade the water presses on the plate that closes the tip as well as on the skin.
That plate gets no hydrodynamic pressure, because the blade-element loads are per section; each
case's summary gives the most it could be (`tip_closure_hydrodynamic`, the dynamic pressure at
the tip times the plate's area: up to about 2.5 kN on the 12 m example, which can be more than
the water's own force on the plate when the blade points up). Run a tidal blade that is out of
the water, for example a test in air, with `hydrostatic=False`.

### External tools (`tools/`)

Full new-machine setup (all tools, sources, commands): `docs/setup.md`; check with
`python scripts/check_tools.py`.

| tool | how it is found | use |
|---|---|---|
| Gmsh 4.15.2 | Python package (pinned in `pyproject.toml`; `gmsh` command opens the GUI) | comparison remesher of the kernel shell |
| XFOIL 6.99 | `XFOIL_PATH` or `tools/xfoil/xfoil.exe` | section polars and Cp |
| MYSTRAN 19.0.0 | `MYSTRAN_PATH` or `tools/mystran/mystran.exe` | open-source Nastran-compatible solver |
| CalculiX 2.23 | `CCX_PATH` or `tools/calculix/Library/bin/ccx.exe` (conda-forge `calculix` environment, e.g. created with micromamba) | independent second solver (S8R composite shells) |
| MSC/Simcenter Nastran | `NASTRAN_PATH` (licensed, not bundled) | production runs, same decks |

The solver and XFOIL binaries are not part of the repository (`tools/` is ignored): download
XFOIL 6.99 and MYSTRAN 19.0.0 into the paths above, or point the environment variables at
existing installs.

MYSTRAN reads the same decks as Nastran. Two MYSTRAN defects are worked around by its
solver dialect (PCOMP mass from the previous ply's density; PLOAD4 P1 read as zero when a
LOAD card exists) — see `docs/mystran_issues.md`.

XFOIL is found through `XFOIL_PATH` (the tests also pick up `tools/xfoil/xfoil.exe`).
On Windows, any script that builds with `workers > 1` must guard its entry point with
`if __name__ == "__main__":` (worker processes re-import the main module).

### Outputs (`-o out`)

| file | contents |
|---|---|
| `model_static.bdf` | SOL 101: subcases 1 RFORCE, 2 PLOAD4 (if loads), 3 GRAV, 4 combined; `STRESS(CORNER)`, PCOMP `SOUT=YES` |
| `model_modal.bdf` | SOL 103, EIGRL 20 modes |
| `grid.bdf`, `elements.bdf`, `properties.bdf`, `constraints.bdf`, `loads_*.bdf` | includes (a property-only change rewrites only `properties.bdf`/`elements.bdf`) |
| `model.json` | sidecar: root nodes, skin elements, feature/bond tags, element areas/normals/THETA, node masses, quality, hashes |
| `hydro.json` | BEM per station (α, W, dFn/dr, dFt/dr), Cp_min and cavitation margin |

## Architecture (SOLID)

Abstractions live in `src/core/interfaces.py`; `src/app.py` is the single
composition root that chooses implementations. The package folder `src/` is installed and
imported as `tidalshell`:

| subpackage | contents |
|---|---|
| `core` | value types, spanwise laws, the feature table, interfaces, model options, stage reports |
| `mesh` | shell mesh value, material axes, element quality, nodal masses |
| `geometry` | kernel adapter, production mesh, Gmsh comparison remesh |
| `composite` | the deck's materials and plies, layups on plybook's stacks, laminates through laminate-constitutive-model, shell properties |
| `cards` | load cards (gravity, centrifugal, pressure, nodal force), shared by `aero`, `loads`, `export` and `solvers` |
| `loads`, `aero`, `openfast` | tidal and wind design load cases, envelopes; BEM/XFOIL; OpenFAST |
| `export`, `solvers`, `strength` | Nastran/CalculiX decks and sidecar; solver runners; ply stress recovery and failure criteria |
| `blade`, `reference`, `io` | blade parameters and aerofoils; windIO materials and polars; data readers |
| top level | `app` (composition root), `cli`, `params`, `factories` |

Extension points are ABCs with contract
test suites (`tests/contracts`) that discover subclasses automatically:

| extension point | implementations |
|---|---|
| `CardBuilder` | GRID, CQUAD4/CTRIA3, PCOMP/PSHELL, MAT8/MAT1, CORD2R, RBE3, SPC1 |
| `LoadCaseSource` | gravity, centrifugal, pressure, combined |
| `PolarProvider` / `PolarSource` / `CpProvider` | XFOIL, analytic, tabulated; thin-airfoil Cp |
| `TipLossModel`, `HighInductionCorrection`, `PolarExtrapolator` | Prandtl, Buhl (k-form), Viterna |
| `FailureCriterion` (`tidalshell.strength`) | Tsai-Wu, Tsai-Hill, Hashin, maximum stress (failure index = 1 / strength ratio) |

Key design decisions:

* **The kernel shell is the production mesh.** Gmsh is the comparison remesher of the
  same kernel geometry (shell graph, partition edges, forced stations). The kernel owns the trailing edge. Bond and core stay materials inside the section.
  Caps and skin are one element on the skin mid-surface; cap eccentricity is PCOMP `Z0`.
* **One wall shell for skin and spar/box (standing standard).** The skin is the base
  laminate; spar caps (and windIO/sector box layers) are partitions or overlapping plies
  on that same mid-surface, one `PCOMP` / composite shell section per element — not a
  second shell tied to the skin. Justification: it matches co-cured manufacture and the
  reference conventions (windIO, NuMAD/PreComp, Bir); one loft and one web junction rule;
  in a 2D study a dual-midsurface idealisation changed section properties by under 1 %
  median. The kernel places each partition and plybook says which plies lie on it; element
  stacks derive from those.

## Validation status

Kernel and solver checks from the first stages (October 2026), on synthetic and textbook
cases.
`pytest`: 120+ tests at the time, ruff and `mypy --strict` clean. Highlights:

| check | result |
|---|---|
| BEM vs Glauert optimum (TSR 5/7.5/10) | Cp within 0.01, a → 1/3 outboard, residual < 1e-6 every annulus |
| XFOIL NACA 0012, Re 3e6, α 5° | CL 0.5503 (XFOIL built-in geometry) within 0.5 % |
| PLOAD4 integral vs continuous BEM loading | exact per band (1e-9) |
| pyNastran round trip (xref) | card counts, mass within 0.1 %, RBE3 for tied junctions |
| material axes | x1 = exact in-plane projection of the span axis; THETA reproduces it |
| MYSTRAN cantilever strip (isotropic) | beam theory within 1 % |
| MYSTRAN UD strip, elements numbered across (THETA ≈ 90°) | CLT within 2 % at 0°/90°; 30° ply inside the free/restrained-twist bounds |
| MYSTRAN blade statics (`pytest -m slow`) | reactions balance RFORCE, PLOAD4, GRAV and the LOAD combination to 1e-6 |
| MYSTRAN and CalculiX closed sections (tube, two-cell box) | beam theory within 1.5 %; solvers agree within 0.3 % in frequency |
| Mesh conformity to the kernel | every node within 0.1 mm of its surface(s); junctions checked against an independent oracle |
| Ply stress recovery (`tidalshell.strength`), [0/45/−45/90]s strip | every ply (bottom/mid/top) within 2 % of CLT; MYSTRAN's own F06 ply stresses within 1 % |

## Known open issues

Issues of the early tidal model (stages A-D); current open items are in
[docs/status.md](docs/status.md).

* **Edgewise frequency** — the shell's first edgewise mode (6.20 Hz in MYSTRAN) is 23 % below
  an uncoupled Euler-Bernoulli beam built from the section properties (8.08 Hz), while
  flapwise agrees within 7.5 %. Candidates: cross-section deformation of the thin TE panels
  (only two ribs), flap-edge coupling from the 20° twist, or the edgewise EI itself. Next
  check: a pure edgewise tip moment, comparing mid-span curvature with M/EI.
* **Transition-band warping at the leading edge** — on the x1 mesh about 190 quads (0.6 %)
  exceed 10° warp (max 26°), all skin around the LE/TE in unstructured transition bands.
  Outboard, the LE radius (~16–20 mm) is about one element width, so one element turns
  through 60–75° around the nose; structured strips stay planar, skewed transition quads
  cannot. Needs curvature-aware element counts with matching spanwise refinement, or
  structured transitions.
* **Rib TE corners** — about 11 rib elements reach a scaled Jacobian of ~0.21 at the TE
  corner of the rib cell, where the mid-surface loop closes at a very small angle
  (bounded by sin θ of the geometric corner).
* **Root-transition warp** — 2–4 structured elements at z ≈ 1.6 m are just over 10°.
* **Root compliance peak and edgewise hump** — shell/beam bending compliance reaches ~9×
  (flap, 1.6 m) and ~2× (edge, 2.4–3.9 m). Physical: the peak follows the circle-to-airfoil
  transition (3× smaller with a 2.3× longer transition), the hump is caused by twist (gone
  without twist). Sectional beam theory does not represent non-prismatic shells.
* **Default laminate is wind-derived** — under tidal loads (≈50× the dynamic pressure of
  wind) it deflects and fails by large margins; `scripts/size_laminate.py` sizes a
  monolithic tidal laminate against the placeholder load envelope.

## Parameters

`docs/params.schema.json` is the JSON schema (`python -m tidalshell schema`);
`examples/tidal_12m.json` is the default synthetic 12 m tidal blade (3 blades, 1 m hub,
TSR 5.5, S814-like CST sections, two spar caps, two shear webs, two ribs, TE and web
bondlines). Topology keys (blade, structure geometry, mesh) and property keys (materials,
layups) hash separately; a property-only change reuses the cached mesh.
