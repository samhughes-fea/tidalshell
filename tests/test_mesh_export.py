"""Mesh invariants (Gmsh backend), material axes, Nastran export round trip, cache."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from tidalshell.app import BladeModel, create_builder, create_exporter
from tidalshell.core.types import FeatureClass
from tidalshell.export.fields import format_float, large_card, small_card
from tidalshell.params import ModelParams, PlyGroupSpec


def test_no_duplicate_nodes_except_ties(model: BladeModel) -> None:
    pairs = cKDTree(model.mesh.xyz).query_pairs(1e-9)
    tied = {t.dependent for t in model.mesh.ties}
    assert all(a in tied or b in tied for a, b in pairs)


def test_lofted_oml_is_exact_for_mixed_z_batches(model: BladeModel) -> None:
    """A batch spanning many stations must equal per-station evaluation."""
    c = model.mesh.centroids()[model.mesh.tags["skin_elements"]]
    batch = model.dag.oml.evaluate(c).phi
    one = np.array([model.dag.oml.evaluate(c[i:i + 1]).phi[0] for i in range(0, len(c), 97)])
    np.testing.assert_allclose(batch[::97], one, atol=1e-12)


def test_material_axes_spanwise_for_walls(model: BladeModel) -> None:
    walls = np.isin(model.mesh.feature, [s.id for s in model.dag.table
                                         if s.feature_class in (FeatureClass.SKIN,
                                                                FeatureClass.SPAR_CAP,
                                                                FeatureClass.WEB)])
    x1 = model.axes.x1[walls]
    n = model.axes.normal[walls]
    # a face whose normal is along the span (the tip plate) has no in-plane span direction
    zhat = np.array([0.0, 0.0, 1.0])
    proj = zhat - n[:, 2:3] * n
    span = np.linalg.norm(proj, axis=1)
    keep = span > 1e-8
    proj = proj[keep] / span[keep, None]
    x1, n = x1[keep], n[keep]
    np.testing.assert_allclose(np.linalg.norm(x1, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(x1, proj, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", x1, n), 0.0, atol=1e-12)
    # THETA reproduces x1 when rotating the projected G1->G2 edge about the normal
    m = model.mesh
    c = m.corners()[walls][keep]
    e = c[:, 1] - c[:, 0]
    e -= np.einsum("ij,ij->i", e, n)[:, None] * n
    e /= np.linalg.norm(e, axis=1)[:, None]
    th = np.radians(model.properties.element_theta[walls][keep])
    rot = (e * np.cos(th)[:, None] + np.cross(n, e) * np.sin(th)[:, None])
    np.testing.assert_allclose(rot, x1, atol=1e-9)


def test_ply_drops_change_pid_along_span(model: BladeModel) -> None:
    cap = model.dag.table.by_name("cap_ss").id
    sel = model.mesh.feature == cap
    t = model.properties.element_thickness[sel]
    z = model.mesh.centroids()[sel, 2]
    root, tip = t[z < 0.5].mean(), t[z > 11.5].mean()
    assert root > 3 * tip
    assert len(np.unique(model.properties.element_pid[sel])) > 5


# ----------------------------------------------------------------------------- export
@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 0.0012, 41.8e9, -3.5e-7, 123456.789,
                                   1e-30, 9.87654321e12, 0.3])
def test_format_float_round_trip(value: float) -> None:
    s = format_float(value, 8)
    assert len(s) <= 8
    body = s.replace("+", "E+").replace("-", "E-") if "e" not in s.lower() else s
    if body.startswith("E-"):
        body = "-" + body[2:]
    body = body.replace("E-E", "E-")
    parsed = float(body.replace("EE", "E")) if body.count("E") == 1 else float(s)
    assert parsed == pytest.approx(value, rel=1e-4, abs=1e-300)


def test_card_layouts() -> None:
    lines = small_card(["SPC1", 1, 123456, *range(1, 20)])
    assert all(len(line) <= 72 for line in lines)
    assert lines[1].startswith(" " * 8)
    g = large_card(["GRID", 7, None, 1.0, 2.0, 3.0])
    assert g[0].startswith("GRID*") and g[1].startswith("*")


@pytest.fixture(scope="module")
def exported(model: BladeModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("deck")
    create_exporter().export(model, out)
    return out


def test_pynastran_round_trip(model: BladeModel, exported: Path) -> None:
    pytest.importorskip("pyNastran")
    from pyNastran.bdf.bdf import read_bdf
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties

    bdf = read_bdf(str(exported / "model_static.bdf"), xref=True, debug=None)
    cc = bdf.card_count
    n_tri = int(model.mesh.is_tri.sum())
    assert cc["CQUAD4"] + cc.get("CTRIA3", 0) == model.mesh.n_elements
    assert cc.get("CTRIA3", 0) == n_tri
    assert cc["GRID"] == model.mesh.n_nodes + 1  # + hub grid
    assert cc["PCOMP"] == len(model.properties.properties)
    assert {"RFORCE", "GRAV", "LOAD", "SPC1"} <= set(cc)
    assert len(bdf.subcases) >= 4
    mass = mass_properties(bdf)[0]
    side = json.loads((exported / "model.json").read_text())
    assert mass == pytest.approx(side["total_mass"], rel=1e-3)
    # PCOMP ply angles and SOUT
    pcomp = next(iter(bdf.properties.values()))
    assert all(s == "YES" for s in pcomp.souts)

    modal = read_bdf(str(exported / "model_modal.bdf"), xref=False, debug=None)
    assert "EIGRL" in modal.card_count


def test_sidecar_contents(model: BladeModel, exported: Path) -> None:
    side = json.loads((exported / "model.json").read_text())
    assert len(side["root_node_ids"]) == len(model.mesh.root_nodes) > 0
    assert len(side["elements"]["area"]) == model.mesh.n_elements
    assert len(side["stations"]) == len(model.networks)
    assert {"skin", "cap_ss", "web_fore", "te_bond", "web_fore_bond"} <= set(side["features"]) | \
        set(side["tags"])
    assert side["total_mass"] == pytest.approx(
        float(np.sum(model.mesh.areas() * model.properties.element_areal_mass)), rel=1e-9)
    assert len(side["section_properties"]) == len(model.networks)


def test_layup_change_keeps_topology_hash(params: ModelParams) -> None:
    lay = tuple(replace(s, groups=(*s.groups, PlyGroupSpec("biax_glass", 0.001)))
                if s.name == "skin" else s for s in params.layups)
    assert replace(params, layups=lay).topology_hash() == params.topology_hash()


def test_pload4_writes_all_corner_pressures() -> None:
    from tidalshell.loads.cards import SID_PRESSURE, CombinedLoad, PressureLoad

    lines = PressureLoad(np.array([7]), np.array([1234.5])).bulk_lines()
    card = next(ln for ln in lines if ln.startswith("PLOAD4"))
    fields = [card[i:i + 8].strip() for i in range(0, len(card), 8)]
    assert fields[0] == "PLOAD4" and len(fields) == 7
    assert len(set(fields[3:7])) == 1  # P1 = P2 = P3 = P4, explicitly
    load = CombinedLoad((101, 103, SID_PRESSURE)).bulk_lines()[0]
    assert load[24:40].strip().endswith(str(SID_PRESSURE))  # pressure set listed first


def test_density_as_nsm_preserves_mass(model: BladeModel) -> None:
    from tidalshell.composite.properties import density_as_nsm

    moved = density_as_nsm(model.properties)
    assert all(m.material.rho == 0.0 for m in moved.materials)
    rho = {m.material.name: m.material.rho for m in model.properties.materials}
    for before, after in zip(model.properties.properties, moved.properties, strict=True):
        areal = sum(rho[p.material] * p.thickness for p in before.plies) + before.nsm
        assert after.nsm == pytest.approx(areal, rel=1e-12)


def test_mesh_is_reproducible(params: ModelParams, model: BladeModel) -> None:
    """Same parameters -> bit-identical mesh (node numbering included)."""
    again = create_builder(workers=1).build(params).mesh
    assert again.n_nodes == model.mesh.n_nodes
    np.testing.assert_array_equal(again.quads, model.mesh.quads)
    np.testing.assert_array_equal(again.xyz, model.mesh.xyz)
