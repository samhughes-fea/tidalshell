"""tidalshell — implicit-tree / explicit-leaf geometry kernel for composite rotor blade shell FEA.

The package turns a parametric blade definition into a conformal CQUAD4 shell model with
per-element layup, feature tags and material axes, exported as a Nastran bulk data deck.

Layering (dependencies point downwards only)::

    cli / app (composition root)
      ├── aero      (XFOIL, polars, BEM, pressure mapping)   -> LoadCaseSource
      ├── export    (BDF cards, sidecar JSON)                -> consumes MeshSource/PropertySource
      ├── mesh      (stacking, ribs, assembly, axes, quality)
      ├── extract   (marching squares, dual contouring, curve networks)
      ├── kernel    (SDF leaves, combinators, feature DAG, BVH, narrow band)
      └── core      (value types, laws, interfaces, errors)
"""

__version__ = "0.1.0"
