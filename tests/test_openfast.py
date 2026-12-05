"""OpenFAST support: input-file editing, IEC wind files, output reading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tidalshell.loads.wind import WindSite
from tidalshell.openfast.deck import InputFile
from tidalshell.openfast.wind import ecd, ews, steady

# the regression output r-test v5.0.0 ships with the deck (tracked in r-test; do not run the
# deck in place, which would overwrite it)
REF_OUTB = (Path(__file__).resolve().parents[1]
            / "tools/r-test/glue-codes/openfast/5MW_Land_DLL_WTurb/5MW_Land_DLL_WTurb.outb")

DECK = """------- TEST INPUT FILE -------
False         Echo        - Echo input data (flag)
         12.1   RotSpeed    - Initial or fixed rotor speed (rpm)
          0   BlPitch(1)  - Blade 1 initial pitch (degrees)
"blade.dat"    BldFile(1)  - Name of file containing properties for blade 1 (quoted string)
"missing.dat"    Other  - a reference that does not exist
              OutList     - The next line(s) contains a list of output parameters.
"OoPDefl1"                - Blade 1 out-of-plane deflection
"RootMyb1"
END of OutList section
"""


def _deck(tmp_path: Path) -> Path:
    src = tmp_path / "base"
    src.mkdir()
    (src / "blade.dat").write_text("blade\n")
    f = src / "ed.dat"
    f.write_text(DECK)
    return f


def test_input_file_set_get_and_outputs(tmp_path: Path) -> None:
    f = InputFile(_deck(tmp_path))
    assert f.get("RotSpeed") == "12.1" and f.get("BldFile(1)") == '"blade.dat"'
    f.set("RotSpeed", 0.0).set("BlPitch(1)", 90.0).set("Echo", True)
    f.add_outputs(["RootMyb1", "RootMyb2"])
    out = InputFile(f.write(tmp_path / "case" / "ed.dat"))
    assert out.get("RotSpeed") == "0" and out.get("BlPitch(1)") == "90"
    assert out.get("Echo") == "True"
    # an existing relative reference becomes absolute; a non-existing one is left alone
    assert Path(out.get("BldFile(1)").strip('"')) == (tmp_path / "base" / "blade.dat").resolve()
    assert out.get("Other") == '"missing.dat"'
    text = (tmp_path / "case" / "ed.dat").read_text()
    assert text.count('"RootMyb1"') == 1 and '"RootMyb2"\nEND' in text
    with pytest.raises(KeyError):
        out.get("NoSuchKey")


def test_ecd_and_ews_follow_the_iec_shapes() -> None:
    site = WindSite(90.0, 126.0)
    v, t0 = 11.4, 30.0
    w = ecd(site, v, t0, 60.0, sign=-1.0)
    at = lambda t: int(np.argmin(np.abs(w.time - t)))  # noqa: E731
    assert w.speed[at(t0)] == pytest.approx(v)
    assert w.speed[at(t0 + 10.0)] == pytest.approx(v + 15.0)
    assert w.direction_deg[at(t0 + 10.0)] == pytest.approx(-site.ecd_direction_deg(v))
    assert w.speed[at(t0 + 5.0)] == pytest.approx(v + 7.5)
    s = ews(site, v, t0, 60.0, sign=1.0)
    k = int(np.argmin(np.abs(s.time - (t0 + 6.0))))
    # peak transient shear 2 A per unit (z - z_hub) / D, relative to the speed column
    assert s.vertical_shear[k] * v == pytest.approx(site.ews_peak(v), rel=1e-9)
    assert np.all(s.horizontal_shear == 0.0) and s.vertical_shear[0] == 0.0
    st = steady(70.0, 0.11, 100.0, 15.0)
    assert np.all(st.direction_deg == 15.0) and st.alpha == 0.11


def test_uniform_wind_file_columns(tmp_path: Path) -> None:
    w = steady(70.0, 0.11, 100.0, -15.0).write(tmp_path / "w.wnd", "EWM")
    rows = [ln.split() for ln in w.read_text().splitlines() if not ln.startswith("!")]
    assert [len(r) for r in rows] == [8, 8]
    assert [float(x) for x in rows[1]] == [100.0, 70.0, -15.0, 0.0, 0.0, 0.11, 0.0, 0.0]


@pytest.mark.skipif(not REF_OUTB.exists(), reason="OpenFAST r-test reference not installed")
def test_read_outb_reference() -> None:
    from tidalshell.io.openfast import read_outb

    o = read_outb(REF_OUTB)
    assert o.names[0] == "Time" and len(o.names) == o.data.shape[1]
    dt = np.diff(o.time)
    assert dt == pytest.approx(np.full(dt.size, dt[0]))
    assert 4.5e3 < o["GenPwr"].mean() < 5.2e3  # kW, 12 m/s turbulent: near rated


DECK_5MW = (Path(__file__).resolve().parents[1]
            / "tools/r-test/glue-codes/openfast/5MW_Land_DLL_WTurb/5MW_Land_DLL_WTurb.fst")


@pytest.mark.skipif(not DECK_5MW.exists(), reason="OpenFAST r-test 5 MW deck not installed")
def test_turbsim_input_and_full_field_case(tmp_path: Path) -> None:
    from tidalshell.openfast.cases import CaseBuilder, FastCase, Operating, Parked
    from tidalshell.openfast.turbsim import FullField, TurbSimCase, TurbSimRunner

    tmpl = DECK_5MW.parents[1] / "5MW_Baseline/Wind/90m_12mps_twr.inp"
    inp = TurbSimRunner(tmpl).write(TurbSimCase("c", 19.0, 1234, "1ETM", "B", 640.0), tmp_path)
    f = InputFile(inp)
    assert f.get("URef") == "19" and f.get("RandSeed1") == "1234"
    assert f.get("IEC_WindType") == '"1ETM"' and f.get("UsableTime") == "640"
    assert f.get("WrADTWR") == "True"  # tower points: the deck computes tower aerodynamics
    bts = tmp_path / "c.bts"
    bts.write_bytes(b"")
    fst = CaseBuilder(DECK_5MW, blade_damping_pct=1.5).write(
        FastCase("t", Operating(12.1, 15.0), FullField(bts), 630.0, 30.0), tmp_path)
    ifw = InputFile(tmp_path / "t" / "InflowWind.dat")
    assert ifw.get("WindType") == "3"
    assert Path(ifw.get("FileName_BTS").strip('"')) == bts.resolve()
    assert InputFile(fst).get("TMax") == "630"
    blade = InputFile(tmp_path / "t" / "Blade1.dat")
    assert blade.get("BldFlDmp(1)") == "1.5" and blade.get("BldEdDmp(1)") == "1.5"
    # parked: pitch actuator neutral at the feathered pitch, no induction, brake-held rotor
    CaseBuilder(DECK_5MW).write(FastCase("p", Parked(), steady(70.0, 0.11, 100.0), 100.0),
                                tmp_path)
    sd = InputFile(tmp_path / "p" / "ServoDyn.dat")
    assert sd.get("PitNeut(1)") == "90" and sd.get("PCMode") == "0"
    assert InputFile(tmp_path / "p" / "AeroDyn.dat").get("Wake_Mod") == "0"
    assert InputFile(tmp_path / "p" / "ElastoDyn.dat").get("GenDOF") == "False"
