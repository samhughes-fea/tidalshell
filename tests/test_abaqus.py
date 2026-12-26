"""Abaqus/Standard as an optional (licensed) solver: deck dialect, result parsing, and
composite strip buckling against Euler (as tests/test_ccx.py does for CalculiX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from laminate_constitutive_model import integrate_abd
from test_ccx import UD, B, L, T, strip  # tests/ is on the path (pytest rootdir)

from tidalshell.composite.laminates import laminate_of
from tidalshell.composite.materials import IsotropicMaterial, Ply
from tidalshell.composite.properties import ElementProperties, MaterialCard, ShellProperty
from tidalshell.core.features import FeatureTable
from tidalshell.export.abaqus import AbaqusDeckWriter
from tidalshell.export.ccx import CcxDeckWriter, CcxLoadCase
from tidalshell.mesh.axes import MaterialAxisCalculator
from tidalshell.solvers.runner import AbaqusResult, AbaqusRunner

RUNNER = AbaqusRunner(cpus=1, memory="2gb")


def _strip_case(composite: bool) -> tuple[object, ElementProperties, object, CcxLoadCase,
                                           float, float]:
    m = strip(nz=40, nx=2)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(m)  # type: ignore[arg-type]
    n = m.n_elements
    if composite:
        mat: object = UD
        plies = tuple(Ply("ud", T / 4, a) for a in (0.0, 90.0, 90.0, 0.0))
        abd = integrate_abd(laminate_of(plies, {"ud": UD}))
        ei = B / np.linalg.inv(abd[3:, 3:])[0, 0]
    else:
        mat = IsotropicMaterial("al", 70e9, 0.0, 2700.0)
        plies = (Ply("al", T, 0.0),)
        ei = 70e9 * B * T**3 / 12
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "s", plies),),
                              (MaterialCard(1, mat),))  # type: ignore[arg-type]
    tip = np.nonzero(np.isclose(m.xyz[:, 2], L))[0]
    p = 10.0
    forces = np.zeros((tip.size, 3))
    forces[:, 2] = -p / tip.size
    return m, props, axes, CcxLoadCase("compression", nodal_forces=(tip, forces)), ei, p


def test_abaqus_dialect_deck(tmp_path: Path) -> None:
    m, props, axes, lc, _, _ = _strip_case(True)
    text = AbaqusDeckWriter(buckling=4).write(
        tmp_path / "b.inp", m, props, axes, [lc], modal=False).read_text()  # type: ignore[arg-type]
    assert "*BUCKLE\n4,,16,300\n" in text  # number, (no max eigenvalue), vectors, iterations
    assert "*NODE OUTPUT\nU\n" in text and "*NODE FILE" not in text
    # every orientation rotates about local 3 (the shell normal): material axes = local 1, 2
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith("*ORIENTATION")]
    assert starts and all(lines[i + 2] == "3,0." for i in starts)
    with pytest.raises(ValueError):
        CcxDeckWriter(dialect="nastran")


def test_the_abaqus_dialect_of_the_calculix_writer_is_deprecated(tmp_path: Path) -> None:
    m, props, axes, lc, _, _ = _strip_case(True)
    with pytest.warns(DeprecationWarning, match="AbaqusDeckWriter"):
        writer = CcxDeckWriter(dialect="abaqus")
    old = writer.write(tmp_path / "old.inp", m, props, axes, [lc])  # type: ignore[arg-type]
    new = AbaqusDeckWriter().write(tmp_path / "new.inp", m, props, axes, [lc])  # type: ignore[arg-type]
    assert old.read_text() == new.read_text()


def test_abaqus_eigenvalue_tables(tmp_path: Path) -> None:
    dat = tmp_path / "j.dat"
    dat.write_text("""
                              E I G E N V A L U E    O U T P U T

 MODE NO      EIGENVALUE


       1      0.22400
       2      0.22517

          THE ANALYSIS HAS BEEN COMPLETED
""")
    r = AbaqusResult(tmp_path / "j.inp", 0, True, dat)
    assert r.buckling_factors() == pytest.approx([0.224, 0.22517])
    dat.write_text("""
                              E I G E N V A L U E    O U T P U T

 MODE NO      EIGENVALUE              FREQUENCY         GENERALIZED MASS   COMPOSITE MODAL DAMPING
                                (RAD/TIME)   (CYCLES/TIME)

       1   29.210        5.4046       0.86017       1234.5         0.0000
       2   39.004        6.2453       0.99398       2345.6         0.0000
""")
    assert r.eigenfrequencies() == pytest.approx([0.86017, 0.99398])
    bad = AbaqusResult(tmp_path / "j.inp", 1, False, None, ("THE NUMBER OF EIGENVALUES",))
    with pytest.raises(Exception, match="Abaqus failed"):
        bad.raise_on_failure()


@pytest.mark.solver
@pytest.mark.skipif(not RUNNER.available, reason="Abaqus not available")
@pytest.mark.parametrize("composite", [False, True])
def test_abaqus_buckling_matches_euler(tmp_path: Path, composite: bool) -> None:
    """Clamped strip under tip compression: P_cr = (2k - 1)^2 pi^2 EI / (4 L^2), EI = b / d11
    for the [0/90/90/0] laminate (CLT, narrow strip): the Abaqus deck's ply orientations."""
    m, props, axes, lc, ei, p = _strip_case(composite)
    deck = AbaqusDeckWriter(buckling=2).write(
        tmp_path / "buckle.inp", m, props, axes, [lc], modal=False)  # type: ignore[arg-type]
    factors = RUNNER.run(deck, timeout=1800).raise_on_failure().buckling_factors()
    euler = [(2 * k - 1) ** 2 * np.pi**2 * ei / (4 * L**2) / p for k in (1, 2)]
    assert factors == pytest.approx(euler, rel=0.02)


@pytest.mark.solver
@pytest.mark.skipif(not RUNNER.available, reason="Abaqus not available")
def test_abaqus_section_angles_match_explicit_ply_axes(tmp_path: Path) -> None:
    """A single 30-degree ply strip under an out-of-plane tip load bends and twists; the twist
    changes sign with the ply angle. The compact Abaqus deck (one orientation per element,
    ply angles on the layer lines) must give the displacements of the explicit deck (fibre
    axes given as vectors: no angle convention involved)."""
    m = strip(nz=20, nx=4)
    axes = MaterialAxisCalculator(None, FeatureTable()).compute(m)  # type: ignore[arg-type]
    n = m.n_elements
    props = ElementProperties(np.ones(n, np.int32), axes.theta_deg, np.full(n, T), np.zeros(n),
                              (ShellProperty(1, "s", (Ply("ud", T, 30.0),)),),
                              (MaterialCard(1, UD),))
    tip = np.nonzero(np.isclose(m.xyz[:, 2], L))[0]
    forces = np.zeros((tip.size, 3))
    forces[:, 1] = 1.0 / tip.size
    lc = CcxLoadCase("bend", nodal_forces=(tip, forces))
    compact = AbaqusDeckWriter().write(tmp_path / "compact.inp", m, props, axes,
                                                    [lc], modal=False)
    # explicit: the fibre axes written as the orientation, and no angle on the layer line
    c, sn = np.cos(np.pi / 6), np.sin(np.pi / 6)
    out = compact.read_text().splitlines()
    row = next(i for i, ln in enumerate(out) if ln.startswith("*DISTRIBUTION,")) + 1
    turned = 0
    while not out[row].startswith("*"):
        label, *numbers = out[row].split(",")
        a, b = np.array(numbers, float).reshape(2, 3)
        axis = [*(c * a + sn * b), *(c * b - sn * a)]
        out[row] = ",".join([label, *(f"{x:.15g}" for x in axis)])
        turned += 1
        row += 1
    assert turned >= n
    layer = next(i for i, ln in enumerate(out) if ln.startswith("*SHELL SECTION")) + 1
    assert out[layer].endswith(",30")
    out[layer] = out[layer].removesuffix("30") + "0"
    explicit = tmp_path / "explicit.inp"
    explicit.write_text("\n".join(out) + "\n")
    shapes = []
    for deck in (compact, explicit):
        labels, frames = RUNNER.run(deck, timeout=1800).raise_on_failure().mode_shapes()
        u = dict(zip(labels, frames[-1], strict=True))
        shapes.append(np.array([u[int(k) + 1] for k in tip]))
    twist = shapes[1][:, 1].max() - shapes[1][:, 1].min()
    assert twist > 1e-3 * np.abs(shapes[1][:, 1]).max()  # the load does twist the strip
    assert shapes[0] == pytest.approx(shapes[1], rel=1e-6, abs=1e-12)
