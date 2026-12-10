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
from tidalshell.results.stack_comparison import compare_regions, element_stacks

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
