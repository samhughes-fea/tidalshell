"""The coupled 6x6 of a windIO blade takes each wall segment's own layers, and its materials
need to be admissible in plane stress only."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tests.test_windio_kernel_reader import CAP, GELCOAT, LINING, SKIN, _doc, _layer
from tidalshell.composite.materials import IsotropicMaterial
from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.geometry.layers import plane_stress_cards
from tidalshell.model_options import ModelOptions

pytest.importorskip("anisotropic_section_model")

RHO, PAINT_RHO, FOAM_RHO, GEL_RHO = 1900.0, 1200.0, 200.0, 1235.0
FOAM = 0.03
FABRIC = {"name": "fabric", "orth": 1, "E": [11e9, 11e9, 11e9], "G": [12e9, 4e9, 4e9],
          "nu": [0.6, 0.6, 0.6], "rho": RHO}
PAINT = {"name": "paint", "orth": 0, "E": 3e9, "nu": 0.5, "rho": PAINT_RHO}


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The box-spar blade with a paint of nu 0.5, a fabric of nu 0.6, a gelcoat with no modulus
    and foam near the trailing edge of the suction side only."""
    doc = _doc()
    outer = doc["components"]["blade"]["outer_shape"]  # type: ignore[index]
    outer["chord"]["values"] = [1.5, 0.9]
    outer["section_offset_y"]["values"] = [0.75, 0.45]
    layers = doc["components"]["blade"]["structure"]["layers"]  # type: ignore[index]
    material = {"gelcoat": "paint", "skin": "fabric", "lining": "gel"}
    for layer in layers:
        layer["material"] = material.get(layer["name"], "glass")
    layers.append({**_layer("te_foam", FOAM, 0.02, 0.12), "material": "foam"})
    doc["materials"] += [  # type: ignore[operator]
        PAINT, FABRIC, {"name": "gel", "orth": 0, "rho": GEL_RHO},
        {"name": "foam", "orth": 0, "E": 1.3e8, "nu": 0.3, "rho": FOAM_RHO}]
    root = tmp_path_factory.mktemp("catalogue")
    (root / "blade.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    (root / "catalogue.yaml").write_text(yaml.safe_dump({"blades": {"box": {
        "folder": ".", "inputs": [{"format": "windio", "file": "blade.yaml"}]}}}), encoding="utf-8")
    return root


def test_only_cards_that_are_not_admissible_in_3d_are_replaced() -> None:
    good = {"name": "good", "orth": 0, "E": 20e9, "nu": 0.3, "rho": 1900.0}
    cards = plane_stress_cards((good, PAINT, FABRIC))
    assert set(cards) == {"paint", "fabric"}
    paint, fabric = cards["paint"].elastic, cards["fabric"].elastic
    assert (paint.E1, paint.v12, paint.v13, paint.v23) == (3e9, 0.5, 0.0, 0.0)
    assert float(paint.G12) == pytest.approx(1e9)
    assert (fabric.v12, fabric.G12, fabric.G13) == (0.6, 12e9, 4e9)
    # a transverse shear modulus left at zero takes the in-plane one
    unset = plane_stress_cards(({**FABRIC, "G": [12e9, 0.0, 0.0]},))["fabric"].elastic
    assert (unset.G13, unset.G23) == (12e9, 12e9)
    with pytest.raises(ValueError):
        plane_stress_cards(({**PAINT, "nu": 1.5},))


@pytest.mark.parametrize("nu", [0.3, 0.5])
def test_the_shell_solver_takes_an_isotropic_ply_in_plane_stress(nu: float) -> None:
    from laminate_constitutive_model.laminate_kinematics import integrate_abd
    from laminate_constitutive_model.laminate_mechanics import Laminate, Ply

    from tidalshell.composite.laminates import material_card

    e = 3e9
    material = IsotropicMaterial("paint", e, nu, PAINT_RHO)
    plane = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1 - nu) / 2]]) * e / (1 - nu**2)
    abd = integrate_abd(Laminate([Ply(material_card(material), 0.002, 30.0)]))
    assert abd[:3, :3] == pytest.approx(plane * 0.002, rel=1e-9, abs=1.0)


def test_the_shell_model_of_such_a_blade_is_built(catalogue: Path) -> None:
    pytest.importorskip("shell_fem")
    from tidalshell.results.reference_rotors import _kernel_shell

    _model, _materials, n_elements = _kernel_shell(catalogue / "blade.yaml", 0.5, 1.0)
    assert n_elements > 0


def test_each_wall_segment_of_the_6x6_carries_its_own_layers(catalogue: Path) -> None:
    """The mass per length is the sum of the layers', each over the arc it covers. With one
    laminate per kind of wall the foam went on every skin wall or on none."""
    from tidalshell.results.reference_rotors import _coupled_6x6

    z = np.array([0.0, 5.0, 10.0])
    scalar = SimpleNamespace(coordinates=np.column_stack([z, 0 * z, 0 * z]), distributed=None,
                             outer_profile=np.zeros((3, 2)))
    chosen = ModelOptions(beam_theory="timoshenko", section_source="coupled_6x6")
    beam, note = _coupled_6x6(catalogue, {}, "box", scalar, chosen)  # type: ignore[arg-type]
    kernel = kernel_blade_from_windio(catalogue / "blade.yaml")
    for row in note["stations"]:
        mid = kernel.section_at(row["station_m"]).mid_surface()
        points = np.asarray(mid.points)
        length = {"loop": 0.0, "web": 0.0}
        for segment in mid.segments:
            kind = "web" if "web" in segment.name else "loop"
            length[kind] += float(np.linalg.norm(points[segment.end] - points[segment.start]))
        loop = (PAINT_RHO * GELCOAT + RHO * SKIN + GEL_RHO * LINING
                + 2 * 0.16 * RHO * CAP + 0.10 * FOAM_RHO * FOAM)
        expected = loop * length["loop"] + RHO * 0.004 * length["web"]
        assert row["mass_per_length"] == pytest.approx(expected, rel=0.01)
    # the blade tapers, and every section carries it
    assert note["stations_without_taper_m"] == []
    assert all(section.tapered for section in beam.section_analyses)
