"""``tidalshell run`` calls the design loop once and writes results.json.

``build`` stays, and it still reports thrust and power, now from the bem package: the
internal BEM and XFOIL driver were removed when bem reached parity (owner, 2026-12-03).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tidalshell.aero.rotor import solve_rotor
from tidalshell.cli import main
from tidalshell.params import ModelParams

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_run_writes_results_for_one_named_load_case(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    modal = tmp_path / "modal.json"
    hub = tmp_path / "hub.json"
    polar = tmp_path / "polar.json"
    _write(modal, {
        "frequencies_hz": [3.5, 1.5],
        "mode_shapes": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        "mass": [1.0, 2.0],
    })
    _write(hub, {
        "hub_mass_kg": 800.0,
        "hub_inertia_kg_m2": 40.0,
        "shaft_stiffness_nm_per_rad": 1.0e6,
    })
    _write(polar, {"alpha_deg": [-10.0, 0.0, 10.0], "cl": [0.0, 0.1, 0.2],
                   "cd": [0.04, 0.04, 0.04], "cm": [0.02, 0.02, 0.02]})
    seen: dict[str, object] = {}

    def fake_run(params: object, load_case: str, operating_point: object, section_polar: object,
                 blade: object, hub_shaft: object, *, out_dir: object = None,
                 **kwargs: object) -> None:
        seen["params"] = getattr(params, "name", None)
        seen["load_case"] = load_case
        seen["speed"] = operating_point.inflow.speed_m_s  # type: ignore[attr-defined]
        seen["density"] = operating_point.inflow.density_kg_m3  # type: ignore[attr-defined]
        seen["omega"] = operating_point.rotor_speed_rad_s  # type: ignore[attr-defined]
        seen["pitch"] = operating_point.pitch_deg  # type: ignore[attr-defined]
        seen["blades"] = operating_point.n_blades  # type: ignore[attr-defined]
        seen["frequencies"] = blade.frequencies_hz.tolist()  # type: ignore[attr-defined]
        seen["hub_mass"] = hub_shaft.hub_mass_kg  # type: ignore[attr-defined]
        seen["kwargs"] = set(kwargs)
        cl, cd, cm = section_polar("plate", 0.0)  # type: ignore[operator]
        seen["polar"] = (cl, cd, cm)
        path = Path(str(out_dir))
        path.mkdir(parents=True, exist_ok=True)
        (path / "results.json").write_text(
            json.dumps({"load_case": load_case}), encoding="utf-8")

    monkeypatch.setattr("tidalshell.design_loop.run", fake_run)
    out = tmp_path / "out"
    code = main([
        "run", "--case", "operating", "-o", str(out),
        "--modal", str(modal), "--hub", str(hub), "--polar", str(polar),
        "--speed", "3", "--density", "1025", "--omega", "0.4", "--pitch", "2", "--blades", "3",
    ])
    assert code == 0
    assert seen["load_case"] == "operating"
    assert seen["params"] == "tidal_12m"
    assert seen["speed"] == 3.0
    assert seen["density"] == 1025.0
    assert seen["omega"] == 0.4
    assert seen["pitch"] == 2.0
    assert seen["blades"] == 3
    assert seen["frequencies"] == [3.5, 1.5]
    assert seen["hub_mass"] == 800.0
    assert "outer_shape" not in seen["kwargs"]
    assert seen["polar"] == pytest.approx((0.1, 0.04, 0.02))
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert saved["load_case"] == "operating"


def test_run_uses_the_parameter_operating_point_when_flags_are_omitted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    modal = tmp_path / "modal.json"
    hub = tmp_path / "hub.json"
    polar = tmp_path / "polar.json"
    _write(modal, {"frequencies_hz": [1.0], "mode_shapes": [[1.0], [0.0]], "mass": [1.0]})
    _write(hub, {"hub_mass_kg": 1.0, "hub_inertia_kg_m2": 1.0,
                 "shaft_stiffness_nm_per_rad": 1.0})
    _write(polar, {"alpha_deg": [0.0, 1.0], "cl": [0.0, 0.0], "cd": [0.0, 0.0],
                   "cm": [0.0, 0.0]})
    seen: dict[str, float] = {}

    def fake_run(*_args: object, **_kwargs: object) -> None:
        point = _args[2]
        seen["omega"] = point.rotor_speed_rad_s  # type: ignore[attr-defined]
        seen["speed"] = point.inflow.speed_m_s  # type: ignore[attr-defined]
        Path(str(_kwargs["out_dir"])).mkdir(parents=True, exist_ok=True)
        (Path(str(_kwargs["out_dir"])) / "results.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr("tidalshell.design_loop.run", fake_run)
    aero = ModelParams().aero
    blade = ModelParams().blade
    main(["run", "--case", "rated", "-o", str(tmp_path / "out"),
          "--modal", str(modal), "--hub", str(hub), "--polar", str(polar)])
    assert seen["speed"] == aero.velocity
    tip = blade.hub_radius + blade.span
    assert seen["omega"] == pytest.approx(aero.tsr * aero.velocity / tip)


def test_build_stays_and_its_bem_is_the_bem_package() -> None:
    text = (ROOT / "src" / "cli.py").read_text(encoding="utf-8")
    assert 'add_parser("build"' in text
    assert "def _hydro" in text
    assert "hydro.bem.thrust" in text
    assert not (ROOT / "src" / "aero" / "bem.py").exists()
    assert not (ROOT / "src" / "aero" / "xfoil.py").exists()
    rotor = (ROOT / "src" / "aero" / "rotor.py").read_text(encoding="utf-8")
    assert "aerodynamic_load_case(" in rotor and "rotor_loads(" in rotor
    assert solve_rotor.__module__ == "tidalshell.aero.rotor"
    with pytest.raises(SystemExit) as caught:
        main(["build", "--help"])
    assert caught.value.code == 0
