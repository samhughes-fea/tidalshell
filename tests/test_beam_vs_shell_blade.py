"""benchmarks/beam_vs_shell/blade: a 1d-fem blade beam against the recorded shell blade."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "benchmarks" / "beam_vs_shell" / "blade"


def test_recorded_shell_blade_is_present():
    ref = json.loads((HERE / "data" / "shell_reference.json").read_text(encoding="utf-8"))
    assert {"static", "modal", "nonlinear"} <= set(ref)


@pytest.mark.slow
def test_static_tip_response_against_the_shell(tmp_path):
    """Edge and Benscoter torsion within 3 % of the shell; flap softer on the tapered blade
    (the shell's inclined caps carry shear). Needs onedfem, the kernel and reference-blades."""
    pytest.importorskip("onedfem")
    pytest.importorskip("implicit_geometry_kernel")
    spec = importlib.util.spec_from_file_location("beam_vs_shell_blade_run", HERE / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    r = mod.main(n_elements=4, plot=False, work_dir=str(tmp_path), parts=("static",),
                 out_dir=str(tmp_path))
    ref = mod.reference()["static"]["tip"]
    st = r["static"]
    assert st[mod.TW]["edge"][0] == pytest.approx(ref["edge"][0], rel=0.03)
    assert st[mod.BENSCOTER]["torque"][5] == pytest.approx(ref["torque"][5], rel=0.03)
    assert 0.0 < st[mod.TW]["flap"][1] / ref["flap"][1] - 1.0 < 0.08
