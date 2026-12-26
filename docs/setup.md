# Setting up tidalshell on a new machine

Everything under `tools/`, `runs/`, `private_data/`, `private_standards/`,
`private_materials/` and caches is git-ignored: a clone contains the code, tests and
docs, not the external tools, results or any blade data. This page rebuilds the rest.
Check the result at any point with

```
python scripts/check_tools.py      # every tool / package: ok, MISSING (required) or -- (optional)
```

## 1. Repository

```
git clone https://github.com/samhughes-fea/tidalshell.git
cd tidalshell
git submodule update --init        # external/implicit-geometry-kernel at its pinned tag
```

The geometry kernel ([implicit-geometry-kernel](https://github.com/samhughes-fea/implicit-geometry-kernel),
public) is a tracked submodule in `external/implicit-geometry-kernel`, pinned to a release tag,
or to a commit on its `main` until a change tidalshell needs is released.
To move to a new tag: `git -C external/implicit-geometry-kernel fetch --tags`, check out the
tag, then commit the submodule change.

`main` is the only working branch: branch from it and open pull requests against it.

**Choose the folder's final location and name before building anything.** `.venv`,
`tools/wisdem-venv` and the `tools/calculix` conda env store absolute paths. After moving or
renaming the clone, delete and rebuild those three. The downloaded binaries and `tools/r-test`
can move as they are.

## Private data

tidalshell holds no blade data, material data or standards tables. Runs that need them
read them from folders outside this repository, named by environment variables:

| variable | holds | local fallback (git-ignored) |
|---|---|---|
| `PRIVATE_DATA_DIR` | a blade catalogue: `catalogue.yaml` with a `blades` map, each blade's `folder` | `private_data/` |
| `PRIVATE_STANDARDS_DIR` | design-load-case templates and partial safety factors (`design_load_cases/`) | `private_standards/` |
| `PRIVATE_MATERIALS_DIR` | material records | `private_materials/` |

Never copy those files into this repository, its tests, docs or issues. A run records which
folder it read (`run_header`), not the data. Tests that need a catalogue build a synthetic
one in a temporary folder; tests that need the real one skip when the variable is unset.

Calculation jobs (scripts that run tidalshell on a named blade), their raw results and the
reports and figures made from them live in the user's private workspace, not here.

## 2. Python

Python 3.11+ (3.12 on the original machine, 3.11.9 on the second). Install into a virtual
environment (`.venv/` is git-ignored). Windows PowerShell 5.1 has no `&&`, so run the lines
one at a time:

```
python -m venv .venv
.venv\Scripts\activate
pip install -e external/implicit-geometry-kernel shapely==2.2.0
pip install -e .[validation,windio,dev,suite]
# Or, without the suite solvers: pip install -e .[validation,windio,dev]
```

`shell-fem` is the production solver for the kernel mesh (`tidalshell build --solve shell-fem`).
It is not on PyPI. Install the locked suite with `pip install -e .[suite]`, or clone
[shell-fem](https://github.com/samhughes-fea/shell-fem) beside this repository for an editable
checkout. Nastran, MYSTRAN, CalculiX and Gmsh stay the benchmark set. CalculiX decks are written and
read by shell-fem; the others do not need it. The geometry kernel pin is the submodule at kernel main after its `v0.9.17` release
(`d6173f3a8414f32c8dee533f3be082f7dab02b4f`: the shell mesh sizing rules of the kernel's decision 0052, the BG-129 to BG-142 fixes for windIO layer extents, anchor arcs given as a width, webs that end with their layers and the partition mesher, #491, #493, #496, #501, #503, #505, and the BG-143 to BG-147 fixes for folded or sheared shell elements at web ends, flat trailing edges and cap ends, #514, #515, #517, #519, #521, with which every element of a windIO blade's mesh carries its layers, and BG-149 to BG-151, webs that leave the section and return, web feet at shallow angles and the layers of the trailing-edge closure, #529, #532, #534; `v0.9.15` (`ba3a97f`): `trailing_edge="medial"` becomes the kernel's default, and tidalshell asks for `trailing_edge="pinch"` by name until the suite's solvers take the bond, #413 and #418; `v0.9.14` brought the CR17 removals of `section_normal_at` and `cut_layer_assignment` and the section-jet sensitivities, #322 and #324; `v0.9.13` brought section jet regions, wall-gauge rates and the GEOS validity fix, #309 to #316; `v0.9.12` brought the blade field with its section probe and jet,
the mesh probe and node records, #297 to #306, and the strip loft removed, #303; before it
#261 and #263, #267, the cap offset fix, #272, `write_vtu` cell data; #274, #278 and #280,
windIO layer edges on the partition mesher); tidalshell reads
windIO files with the kernel's `blade_from_windio`; 0.9.9 adds #196, #197 and #195,
whose chord points the added-mass plates use, and removes the ruled mesher): kernel
#182 gives the twisted chord that ribs and the tip closure take as 0°; #173, #174 and #185
make the partition mesher, which tidalshell uses, honour partial-span webs and one owning
station per element.

`bem` and `rotor-dynamics` are dependencies of this package, pinned to
`dcdffb942692c84aa262dbdf39041ada2a8cc6d7` and
`253f79b8a1fe4a0cf10ad92648e9744249cb4fec`. `pip install -e .` fetches them.
The design loop calls them for one blade and one load case and does not
recompute blade modes.

The optional `suite` extra pins `shell-fem`, `onedfem` and `plybook` (main after #37, the ply book of a windIO blade's layers) (shell-fem main after #193, 1d-fem main after #283) to the commits
in `suite_manifest.toml`. It also pins `laminate-constitutive-model` (v0.12.0) and
`anisotropic-section-model` (main after #413: the section that deforms in its own plane and distorts where the blade changes shape;
sections in the kernel's blade frame B), because 1d-fem and shell-fem declare them by
version range and neither is on PyPI. A benchmark-only install
omits `[suite]`. The same file also
locks `implicit-geometry-kernel`, `bem` and `rotor-dynamics`. A matrix run records any revision mismatch in
`run_header.suite_mismatch` and continues.

The kernel is not on PyPI, so install it from the submodule first. It loads GEOS
(`geos_c`) through ctypes: on Windows point `GEOS_LIBRARY_PATH` at the `geos_c-*.dll`
that the Shapely wheel ships in `.venv\Lib\site-packages\shapely.libs\` (or install
conda-forge `geos` and use that environment); on Linux `apt install libgeos-dev` also
works. `pytest tests/test_geometry_adapter.py` checks the kernel version and meshes a small
blade through it (which loads GEOS).

## 3. External tools (`tools/`)

| tool | where it goes | source |
|---|---|---|
| XFOIL 6.99 | `tools/xfoil/xfoil.exe` (or `XFOIL_PATH`) | web.mit.edu/drela/Public/web/xfoil/ — `XFOIL6.99.zip`; `xfoil.exe` sits at the top level of the zip |
| MYSTRAN 19.0.0 | `tools/mystran/mystran.exe` (or `MYSTRAN_PATH`) | github.com/MYSTRANsolver/MYSTRAN releases: the asset `mystran-19.0.0-windows-x86_64.exe`, saved as `mystran.exe` |
| CalculiX 2.23 | `tools/calculix` conda env (or `CCX_PATH` to `ccx.exe`) | conda-forge, see below |
| OpenFAST v5.0.0 | `tools/openfast/` (or `TIDALSHELL_OPENFAST`, `TIDALSHELL_TURBSIM`) | github.com/OpenFAST/openfast/releases/tag/v5.0.0 |
| OpenFAST r-test decks | `tools/r-test/` | github.com/OpenFAST/r-test at tag `v5.0.0`, sparse, see below |
| WISDEM 4.2.8 | `tools/wisdem-venv/` + `tools/wisdem-cases/` | PyPI wheel, see below |
| BECAS 3.3 | `tools/BECAS-BECASv3.3.zip` or unpacked in `tools/becas/` | **licensed (DTU agreement): copy by hand, never via git** |
| PreComp 1.00.03 | `tools/precomp_v10003-zip.zip` or unpacked in `tools/precomp/` | NREL; copy by hand |
| MATLAB | on `PATH` | for BECAS only |
| Abaqus/Standard 2025 | `C:\SIMULIA\Commands\abaqus.bat` (or `ABAQUS_CMD`) | licensed (University of Edinburgh licence server); optional: composite-shell linear buckling beyond CalculiX's SPOOLES limit |

**CalculiX** (conda-forge environment, created with micromamba into the repo):

```
# micromamba: the asset micromamba-win-64.exe from github.com/mamba-org/micromamba-releases
# (check it against micromamba-win-64.sha256), saved as tools/micromamba/micromamba.exe.
# MAMBA_ROOT_PREFIX keeps the package cache in tools/ instead of the user profile (cmd.exe):
set MAMBA_ROOT_PREFIX=%CD%\tools\micromamba\root
tools\micromamba\micromamba.exe create -y -p tools\calculix -c conda-forge calculix=2.23 "libblas=*=*mkl"
```

The original environment held `calculix 2.23 (pl5321)`, `arpack 3.9.1`, MKL BLAS/LAPACK. The
second machine (October 2026) got `calculix 2.23 pl5321h7abefab_8`, `arpack 3.9.1`, `mkl 2026.2`.
`tidalshell.solvers.runner.CcxRunner` adds the environment's `Library\bin` folders to `PATH` itself.

**OpenFAST** release binaries (no compiler needed; ~86 % Fortran, run as executables). The
loop below is `cmd.exe` syntax:

```
mkdir tools\openfast && cd tools\openfast
for %f in (OpenFAST.exe TurbSim.exe DISCON.dll AeroDyn_Driver.exe) do curl -sSL -o %f https://github.com/OpenFAST/openfast/releases/download/v5.0.0/%f
```

**r-test reference decks** (the public 5 MW land deck and its shared inputs),
plus the controller DLL in the place the deck expects:

```
cd tools
git clone --depth 1 --branch v5.0.0 --filter=blob:none --sparse https://github.com/OpenFAST/r-test.git r-test
cd r-test
git sparse-checkout set glue-codes/openfast/5MW_Baseline glue-codes/openfast/5MW_Land_DLL_WTurb
copy ..\openfast\DISCON.dll glue-codes\openfast\5MW_Baseline\ServoData\DISCON.dll
```

Check: `5MW_Land_DLL_WTurb` (60 s, turbulent) reproduces the shipped `.outb` within 0.2 % on
wind, rotor speed, power, pitch, root moments and tip deflection; 3.3× faster than real time.
Outputs are read by `tidalshell.io.openfast`.

**WISDEM** in its own environment (it pins OpenMDAO, numpy and scipy):

```
python -m venv tools\wisdem-venv
tools\wisdem-venv\Scripts\python -m pip install wisdem==4.2.8
```

The WISDEM venv installs its own numpy 2.x and OpenMDAO 3.4x. Keep it separate from `.venv`,
which uses numpy 1.26.

## 4. Verify

```
python scripts/check_tools.py
python -m ruff check src scripts tests && python -m mypy src
python -m pytest -q                       # fast suite (~25 min, needs MYSTRAN/CalculiX/XFOIL)
python -m pytest -q tests/test_openfast.py tests/test_ccx.py -k "buckling or turbsim"
```

## 5. Results are not in git

`runs/` is git-ignored. Results that a report or figure uses are made by jobs in the
private workspace, which install a pinned tidalshell and write raw tables there.

## 6. Machine limits (from the original 15 GB machine)

* Run **one large FE solve at a time** (MYSTRAN or CalculiX on a reference blade takes
  several GB). A SuperLU `INFO` larger than the matrix size means out of memory.
* **CalculiX buckling of a whole utility-scale blade** (composite S8R expanded to C3D20R:
  ≈ 2.4 M DOF) peaked at ~10 GB RAM and ~32 GB committed and crashed with an access
  violation (0xc0000005) after the factorisation on the 15 GB machine. Retry on a machine
  with more memory; otherwise use a sub-model of the buckling region loaded at the cut
  (`DesignLoadBuilder.section_loads`).
* CalculiX writes its console output buffered when redirected: a crash loses it; watch
  memory/CPU of `ccx.exe` instead.
