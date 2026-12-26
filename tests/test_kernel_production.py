"""T3: the kernel shell is the blade's production mesh."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tidalshell.app import CcxExporter, create_builder
from tidalshell.export.abaqus import AbaqusDeckWriter
from tidalshell.export.bdf import ExportModel, PropertyCards, ShellElementCards
from tidalshell.export.fields import format_float
from tidalshell.loads.cards import NodalForceLoad
from tidalshell.mesh.shell import RIB_BRANCH
from tidalshell.params import ModelParams
from tidalshell.solvers.runner import CcxRunner
from tidalshell.solvers.shellfem import ShellFemRunner


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    mesh = replace(ModelParams().mesh, chord_element_size=0.5, span_element_size=0.5)
    return create_builder(workers=1).build(replace(ModelParams(), mesh=mesh))


def test_the_builder_defaults_to_the_kernel_mesh() -> None:
    assert create_builder().kernel_mesh is True


def test_skin_webs_ribs_and_tip_come_from_the_kernel(model) -> None:  # type: ignore[no-untyped-def]
    mesh = model.mesh
    assert model.networks == [] and model.from_cache is False
    for tag in ("skin_elements", "web_elements", "rib_elements", "tip_elements"):
        assert mesh.tags[tag].size > 0
    assert set(np.unique(mesh.branch[mesh.tags["web_elements"]]).tolist()) == {1}
    assert set(np.unique(mesh.branch[mesh.tags["rib_elements"]]).tolist()) == {RIB_BRANCH}
    assert set(np.unique(mesh.branch[mesh.tags["tip_elements"]]).tolist()) == {2}
    # an odd rib or tip cell is a triangle; the rest of the shell is quads
    assert mesh.is_tri.any()
    assert (~mesh.is_tri).any()
    assert mesh.quads[:, 3].min() >= -1


def test_pcomp_uses_the_layup_stack_not_one_gauge(model) -> None:  # type: ignore[no-untyped-def]
    """T6: ply drops change the PCOMP thickness, and a cap's offset is half its
    own plies over the full stack. Bond and core are not elements."""
    caps = [p for p in model.properties.properties if p.feature.startswith("cap_")]
    skins = [p for p in model.properties.properties if p.feature == "skin"]
    assert len({round(p.thickness, 6) for p in caps}) > 1
    assert len({round(p.thickness, 6) for p in skins}) > 1
    for prop in caps:
        cap_only = sum(p.thickness for p in prop.plies if p.material == "ud_glass")
        assert cap_only > 0.0
        assert prop.offset * prop.thickness == pytest.approx(0.5 * cap_only, rel=1e-9)
        assert prop.thickness > cap_only  # the skin base stays in the stack
    names = {p.feature for p in model.properties.properties}
    assert "bond" not in names and "core" not in names
    assert set(model.mesh.tags) >= {"skin_elements", "web_elements"}


def test_caps_carry_the_offset_and_the_tip_uses_the_skin(model) -> None:  # type: ignore[no-untyped-def]
    by_pid = {p.pid: p for p in model.properties.properties}
    caps = [p for p in model.properties.properties if p.feature.startswith("cap_")]
    assert caps and all(p.offset > 0.0 and p.plies[0].material == "ud_glass" for p in caps)
    skin = [p for p in model.properties.properties if p.feature == "skin"]
    assert skin and all(p.offset == 0.0 for p in skin)
    tip = model.mesh.tags["tip_elements"]
    for e in tip:
        prop = by_pid[int(model.properties.element_pid[e])]
        assert prop.feature == "skin" and prop.offset == 0.0
        assert {ply.material for ply in prop.plies} == {"triax_glass"}
    # nodes stay on the reference surface: the offset is a property, not a moved node
    z = model.mesh.centroids()[tip, 2]
    assert np.allclose(z, model.params.blade.span)


def test_the_deck_writes_z0_and_the_triangles(model, tmp_path) -> None:  # type: ignore[no-untyped-def]
    export = ExportModel(model.mesh, model.properties)
    elements = "\n".join(ShellElementCards().lines(export))
    cards = "\n".join(PropertyCards().lines(export))
    assert "CTRIA3" in elements and "CQUAD4" in elements
    written = False
    for prop in model.properties.properties:
        if not prop.offset:
            continue
        z0 = -(0.5 + prop.offset) * prop.thickness
        assert z0 < -0.5 * prop.thickness
        assert format_float(z0) in cards
        written = True
    assert written
    path = AbaqusDeckWriter().write(
        tmp_path / "blade.inp", model.mesh, model.properties, model.axes, [], modal=False)
    text = path.read_text(encoding="utf-8")
    assert "*ELEMENT,TYPE=S3R,ELSET=EALL" in text
    assert "*ELEMENT,TYPE=S4R,ELSET=EALL" in text


@pytest.mark.slow
@pytest.mark.solver
@pytest.mark.skipif(not CcxRunner().available, reason="CalculiX not available")
def test_calculix_bends_the_production_blade_as_shell_fem_does(model, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The kernel mesh as it is, triangles and offset caps included (about a minute)."""
    pytest.importorskip("shell_fem")
    mesh = model.mesh
    tip = np.nonzero(np.isclose(mesh.xyz[:, 2], model.geometry.span))[0]
    tip = tip[tip < len(model.kernel_shell.nodes)]  # not the nodes the deck adds in a split cell
    forces = np.zeros((tip.size, 3))
    forces[:, 1] = 1000.0 / tip.size
    loads = [NodalForceLoad(tip, forces, 201, "TIP", 5)]
    native = ShellFemRunner().solve(model, loads).cases[0].translation((tip + 1).tolist())
    deck = CcxExporter().export(model, tmp_path, loads, modal=False, print_nodes=tip.tolist())
    result = CcxRunner(threads=1).run(deck).raise_on_failure()
    calculix = np.mean(list(result.displacements()[0].values()), axis=0)
    assert calculix[1] == pytest.approx(native[1], rel=0.02)
    mass = float((model.properties.element_areal_mass * mesh.areas()).sum())
    assert result.total_mass() == pytest.approx(mass, rel=0.01)
