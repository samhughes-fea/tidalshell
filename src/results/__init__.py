"""Result records.

One :class:`~tidalshell.results.record.ResultRecord` is one blade and one load
case. One :class:`~tidalshell.results.matrix_run.MatrixRun` is every case of one
rotor's design-load-case matrix. shell-fem is the production solver. Nastran,
MYSTRAN, CalculiX and Gmsh write
the same record when they run. A solver that cannot be run is named under
``not_run`` with the reason, and does not write a result. The record keeps the
solver name, the mesh identity, the mass, the first four frequencies when that
solver printed them, and the station-wise compliance or displacement summary
the solver already produced.
"""

from ..model_options import (
    BEAM_ELEMENT,
    DEFAULT_RUNGS,
    LABELS,
    ROLE_DEFAULT,
    ROLE_VARIANT,
    RUNGS,
    STAGES,
    ModelOptions,
    options_of,
    production_options,
)
from .commercial_rows import (
    FRD_ABSENT,
    evaluate_commercial_rows,
    mac,
    stored_calculix_frd,
)
from .consistency import MESH_SWEEP_ABSENT, evaluate_ladder
from .energy_maps import (
    CATALOGUE_MODAL_ENERGY,
    CATALOGUE_STATIC_ENERGY,
    evaluate_energy_maps,
    with_energy_maps,
)
from .matrix_run import (
    SCHEMA,
    STATUS_AWAITING_SITE,
    STATUS_RUN,
    STATUS_UNRESOLVED,
    TRACKS,
    CaseRecord,
    MatrixRun,
)
from .record import (
    SOLVER_CALCULIX,
    SOLVER_GMSH,
    SOLVER_MYSTRAN,
    SOLVER_NASTRAN,
    SOLVER_SHELL_FEM,
    BladeResult,
    ResultRecord,
    StationSummary,
    from_calculix,
    from_gmsh,
    from_mystran,
    from_nastran,
    from_shell_fem,
    mesh_identity,
)
from .result_levels import (
    BEAM_SOLVER,
    Locator,
    ResultLevelsArchive,
    from_beam,
    from_extractor,
    locators_from_kernel,
    region_of,
)
from .result_levels import (
    GROUPS as RESULT_LEVEL_GROUPS,
)
from .result_levels import (
    SCHEMA as RESULT_LEVELS_SCHEMA,
)
from .section_recovery import (
    PLY_POINT_ABSENT,
    PRODUCTION_INTEGRATOR,
    compare_asm_to_props,
    compare_asm_to_published,
    compare_ply_points,
    forces_from_onedfem,
    recover_plies,
)

__all__ = [
    "BEAM_ELEMENT",
    "BEAM_SOLVER",
    "CATALOGUE_MODAL_ENERGY",
    "CATALOGUE_STATIC_ENERGY",
    "DEFAULT_RUNGS",
    "FRD_ABSENT",
    "LABELS",
    "MESH_SWEEP_ABSENT",
    "PLY_POINT_ABSENT",
    "PRODUCTION_INTEGRATOR",
    "RESULT_LEVELS_SCHEMA",
    "RESULT_LEVEL_GROUPS",
    "ROLE_DEFAULT",
    "ROLE_VARIANT",
    "RUNGS",
    "SCHEMA",
    "SOLVER_CALCULIX",
    "SOLVER_GMSH",
    "SOLVER_MYSTRAN",
    "SOLVER_NASTRAN",
    "SOLVER_SHELL_FEM",
    "STAGES",
    "STATUS_AWAITING_SITE",
    "STATUS_RUN",
    "STATUS_UNRESOLVED",
    "TRACKS",
    "BladeResult",
    "CaseRecord",
    "Locator",
    "MatrixRun",
    "ModelOptions",
    "ResultLevelsArchive",
    "ResultRecord",
    "StationSummary",
    "compare_asm_to_props",
    "compare_asm_to_published",
    "compare_ply_points",
    "evaluate_commercial_rows",
    "evaluate_energy_maps",
    "evaluate_ladder",
    "forces_from_onedfem",
    "from_beam",
    "from_calculix",
    "from_extractor",
    "from_gmsh",
    "from_mystran",
    "from_nastran",
    "from_shell_fem",
    "locators_from_kernel",
    "mac",
    "mesh_identity",
    "options_of",
    "production_options",
    "recover_plies",
    "region_of",
    "stored_calculix_frd",
    "with_energy_maps",
]
