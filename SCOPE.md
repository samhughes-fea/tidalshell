# Scope

**Type: orchestrator** ([repository types](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/repo-types.md#orchestrator)).
tidalshell runs the suite's tools end to end for composite rotor blades (tidal and
wind): from a parameter file to meshes, solver decks, loads, results and reports,
checked against published results. Nothing depends on it.

The detailed lines between tidalshell and each tool or database are in
[docs/boundaries.md](docs/boundaries.md), and the machine-readable registry is
[repos.toml](repos.toml); this page summarises them.

## In scope

- Run composition: which tool runs on which input, in what order; the command line
  (`tidalshell`) and the composition root (`src/app.py`).
- The parameter schema ([docs/params.schema.json](docs/params.schema.json)) and the
  glue that maps database records onto tool inputs.
- Drivers for external programs: Nastran, MYSTRAN, CalculiX, Abaqus, OpenFAST,
  XFOIL and the section codes, found by environment variable, their version
  recorded with each result.
- Models specific to its application: design load cases, load envelopes, the
  turbine placement of a blade, the benchmark matrix and acceptance gates.
- The locked suite ([suite_manifest.toml](suite_manifest.toml)): the tool releases
  each result is made with. Private data is found through settings, never pinned here.

## Out of scope

| Topic | Where it belongs |
| --- | --- |
| Geometry, a blade's shape, its mesh | implicit-geometry-kernel |
| Ply and laminate constitutive behaviour | laminate-constitutive-model |
| Ply books, layups, drop and stagger rules | plybook |
| Cross-section stiffness | anisotropic-section-model |
| Beam elements and beam solves | 1d-fem |
| Shell elements of its own | shell-fem |
| Blade-element momentum, polars | bem |
| Rotor assembly | rotor-dynamics |
| Blade, material and standards data | private databases, read through settings, never copied |
| Calculation jobs, raw results, figures and reports | a private calculation workspace |

A generic model found here moves down into a tool, and a gap in a tool is filed
in that tool, not patched here
([bugs flow back to the tool](https://github.com/samhughes-fea/repository-guidelines/blob/main/standards/repo-types.md#bugs-flow-back-to-the-tool)).
