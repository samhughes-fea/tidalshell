"""Code that a tool now owns stays out of this package (docs/boundaries.md)."""

from __future__ import annotations

from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

RETIRED = {
    "kernel": "implicit-geometry-kernel (signed distance fields)",
    "structure": "implicit-geometry-kernel (skin, caps, webs and ribs as geometry)",
    "wingbox": "implicit-geometry-kernel",
    "section": "anisotropic-section-model (section properties), 1d-fem (beam modes)",
    "composite/laminate.py": "plybook (ply drops), implicit-geometry-kernel (footprints)",
    "reference/layered.py": "plybook, implicit-geometry-kernel (layer extents)",
    "reference/arc.py": "implicit-geometry-kernel (arc coordinates)",
    "blade/airfoil.py": "implicit-geometry-kernel (aerofoils and the loft)",
    "io/sector_layup.py": "the blade database (its converter to windIO)",
    "io/windio_anchors.py": "implicit-geometry-kernel (windIO anchors)",
    "io/windio_v1.py": "windIO's own version 1 converter",
}


@pytest.mark.parametrize("path", sorted(RETIRED))
def test_retired_code_stays_out(path: str) -> None:
    assert not list(SRC.glob(f"{path}/*.py")) and not (SRC / path).is_file(), (
        f"src/{path} belongs to {RETIRED[path]}")


def test_no_laminate_theory_or_drop_schedule_here() -> None:
    from tidalshell.composite import materials

    for name in ("CLT", "LaminateStiffness", "PlyRun", "PlyGroup", "LayupDefinition"):
        assert not hasattr(materials, name), f"{name}: use laminate-constitutive-model or plybook"
    assert not hasattr(materials.OrthotropicMaterial, "q_matrix")
