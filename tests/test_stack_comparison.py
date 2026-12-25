"""A windIO blade's layers as kernel layer extents, beside the partition stacks (tool chain step 7).

On a box blade whose layers either cover the whole loop or sit on one band per cap,
the two stacks agree on the webs and the tip closure, every element is reached by a
layer, and the masses of each region agree to within the band edges. The book plybook
makes from the same file gives each element its laminate.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from test_windio_kernel_reader import _doc

from tidalshell.geometry import kernel_blade_from_windio
from tidalshell.io.windio import read_windio
from tidalshell.results.stack_comparison import (
    REGIONS,
    compare_regions,
    element_stacks,
    write_npz,
    write_vtu,
)

H = 1.0


@pytest.fixture(scope="module")
def blade(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    path = tmp_path_factory.mktemp("layers") / "blade.yaml"
    path.write_text(yaml.safe_dump(_doc()), encoding="utf-8")
    return kernel_blade_from_windio(read_windio(path))


@pytest.fixture(scope="module")
def stacks(blade):  # type: ignore[no-untyped-def]
    return element_stacks(blade, H)


def test_every_layer_is_placed(blade) -> None:  # type: ignore[no-untyped-def]
    layers = blade.blade_layers
    assert layers.skipped == ()
    assert {e.layer for e in layers.extents} == {
        str(layer["name"]) for layer in _doc()["components"]["blade"]["structure"]["layers"]
    }
    assert layers.drop_stations(0.0, 10.0) == ()  # every layer runs root to tip


def test_webs_and_tip_agree_and_masses_agree_to_the_band_edges(stacks) -> None:  # type: ignore[no-untyped-def]
    assert stacks.covered.all()
    region = np.asarray(stacks.region)
    for name in ("web", "tip_closure"):
        sel = region == name
        assert sel.any()
        np.testing.assert_allclose(stacks.new_thickness[sel], stacks.old_thickness[sel], rtol=1e-12)
    rows = {r.region: r for r in compare_regions(stacks)}
    assert set(rows) == {"skin", "cap", "web", "tip_closure", "all"}
    assert rows["all"].elements == len(stacks.region)
    for row in rows.values():
        # the old stacks put a cap band on its whole partition; the new ones on the band
        assert abs(row.mass_change) < 0.02, row


def test_the_book_gives_each_element_its_laminate(blade) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("plybook")
    layers = blade.blade_layers
    book = layers.book()
    mesh = layers.shell_mesh(blade, H)
    for i in range(0, len(mesh.elements), 7):
        keys, ts = tuple(mesh.layers[i]), tuple(mesh.layer_thicknesses[i])
        lam = book.laminate(
            keys, ts, float(np.asarray(mesh.nodes)[list(mesh.elements[i]), 2].mean())
        )
        assert lam.thickness == pytest.approx(sum(ts))
        assert [p.name for p in lam.plies] == list(keys)


def test_one_run_stores_the_mesh_fields_and_every_ply(stacks, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from implicit_geometry_kernel.mesh import read_vtu_arrays

    n = len(stacks.region)
    vtu = read_vtu_arrays(write_vtu(stacks, tmp_path / "stacks.vtu"))
    np.testing.assert_array_equal(vtu["old_thickness"], stacks.old_thickness)
    np.testing.assert_array_equal(vtu["new_areal_mass"], stacks.new_mass)
    assert [REGIONS[k] for k in vtu["region"]] == list(stacks.region)
    assert len(vtu["covered"]) == n

    rows = compare_regions(stacks)
    path = write_npz(stacks, tmp_path / "stacks.npz", regions=rows, meta={"element_size": H})
    with np.load(path, allow_pickle=False) as data:
        off = data["old_ply_offsets"]
        assert len(off) == n + 1
        i = n // 2
        t = data["old_ply_thickness"][off[i] : off[i + 1]]
        assert t.sum() == pytest.approx(stacks.old_thickness[i])
        off = data["new_layer_offsets"]
        t = data["new_layer_thickness"][off[i] : off[i + 1]]
        assert t.sum() == pytest.approx(stacks.new_thickness[i])
        assert list(data["region_table_region"]) == [r.region for r in rows]
        np.testing.assert_array_equal(data["region_table_new_mass"], [r.new_mass for r in rows])
        assert data["element_offsets"][-1] == len(data["element_nodes"])
        assert float(data["meta_element_size"]) == H


def test_layer_edges_as_shares_or_as_lines_carry_the_same_mass(blade, stacks) -> None:  # type: ignore[no-untyped-def]
    """Shares (the default) smear a band edge over the element it crosses; lines put a
    mesh line there. Each region's layer mass is the same either way."""
    lines = element_stacks(blade, H, edges="lines")
    shares = {r.region: r.new_mass for r in compare_regions(stacks)}
    for row in compare_regions(lines):
        assert shares[row.region] == pytest.approx(row.new_mass, rel=1e-2), row.region
    with pytest.raises(ValueError, match="edges must be one of"):
        blade.blade_layers.extents_for("ramps")
