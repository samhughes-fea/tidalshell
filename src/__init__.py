"""tidalshell: finite element models of composite rotor blades, built with the tool suite.

The package turns a blade definition into a shell model with a laminate, a feature tag and
material axes on every element, solves it with shell-fem or exports it as a Nastran,
CalculiX or Abaqus deck. The geometry is implicit-geometry-kernel's.

Layering (dependencies point downwards only)::

    cli / app (composition root)
      ├── aero, loads        (pressure mapping, design load cases)   -> LoadCaseSource
      ├── export, solvers    (decks, sidecar JSON, solver runners)
      ├── results, strength  (records, ply recovery, failure criteria)
      ├── geometry           (kernel adapter, production and comparison meshes)
      ├── mesh, composite    (mesh value, axes, quality; materials and properties)
      └── core               (value types, laws, feature table, interfaces, errors)
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
