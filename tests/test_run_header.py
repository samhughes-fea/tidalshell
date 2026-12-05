"""The run header keeps package SHAs and omits a path that has none."""

from __future__ import annotations

import json
from pathlib import Path

from tidalshell.model_options import DEFAULT_RUNGS, ROLE_DEFAULT, ROLE_VARIANT, ModelOptions
from tidalshell.results.matrix_run import MatrixRun
from tidalshell.results.run_header import collect_run_header, revision_of
from tidalshell.results.suite_manifest import load_suite_manifest


def test_header_keeps_a_checkout_and_an_install_record(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    git = package / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git / "refs" / "heads" / "main").write_text(
        "d0b9219c65d744ec70f38b2fd3161dc4618e26bd\n", encoding="utf-8")
    # A venv living inside another checkout must not report that outer HEAD.
    outer = tmp_path / "outer"
    (outer / ".git" / "refs" / "heads").mkdir(parents=True)
    (outer / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (outer / ".git" / "refs" / "heads" / "main").write_text(
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee\n", encoding="utf-8")
    site = outer / ".venv" / "lib" / "python" / "site-packages"
    installed = site / "bem"
    installed.mkdir(parents=True)
    locked = load_suite_manifest()
    info = site / "bem-0.1.0.dist-info"
    info.mkdir()
    (info / "direct_url.json").write_text(json.dumps({
        "vcs_info": {"commit_id": locked["bem"]},
    }), encoding="utf-8")
    bare = tmp_path / "loose"
    bare.mkdir()
    header = collect_run_header({
        "tidalshell": package / "src" / "mod.py",
        "bem": installed / "__init__.py",
        "missing": bare / "file.py",
    })
    assert header["revisions"] == {
        "tidalshell": "d0b9219c65d744ec70f38b2fd3161dc4618e26bd",
        "bem": locked["bem"],
    }
    assert "missing" not in header["revisions"]
    assert revision_of(bare) is None
    assert revision_of(installed / "__init__.py") == locked["bem"]
    assert isinstance(header["python"], str) and header["python"]
    assert "bem" not in header["suite_mismatch"]
    assert header["suite_mismatch"]["shell-fem"] == {
        "expected": locked["shell-fem"], "found": None,
    }
    assert header["model"] == ModelOptions().record()
    for stage, rung in DEFAULT_RUNGS.items():
        assert header["model"][stage]["selected"] == rung
        assert header["model"][stage]["role"] == ROLE_DEFAULT


def test_dump_roundtrips_the_header(tmp_path: Path) -> None:
    shape = {"z_m": [0.0, 9.0], "chord_m": [1.0, 0.4], "twist_deg": [0.0, 0.0],
             "aerofoil": ["root", "tip"]}
    run = MatrixRun(
        "rotor", "tidal", "dnv", "template.yaml", "rotor.yaml", 0.0, 0.0, 1025.0, 2, 1.0,
        shape, {}, (), (), ())
    run.run_header = {
        "python": "3.12.3",
        "cpu_count": 4,
        "revisions": {"shell-fem": "16d0aeec697c4090af9210bc3f75ade3a0ea0c47"},
        "suite_mismatch": {
            "shell-fem": {
                "expected": "3397814845ba7f514df043ebd2941720420d7d2f",
                "found": "16d0aeec697c4090af9210bc3f75ade3a0ea0c47",
            },
        },
    }
    path = run.dump(tmp_path / "run.json")
    loaded = MatrixRun.load(path)
    assert loaded.run_header == run.run_header
    assert loaded.to_dict()["run_header"]["revisions"]["shell-fem"].startswith("16d0aee")
    assert loaded.to_dict()["run_header"]["suite_mismatch"]["shell-fem"]["found"].startswith(
        "16d0aee")


def test_dump_roundtrips_the_recorded_model_block(tmp_path: Path) -> None:
    shape = {"z_m": [0.0, 9.0], "chord_m": [1.0, 0.4], "twist_deg": [0.0, 0.0],
             "aerofoil": ["root", "tip"]}
    run = MatrixRun(
        "rotor", "tidal", "dnv", "template.yaml", "rotor.yaml", 0.0, 0.0, 1025.0, 2, 1.0,
        shape, {}, (), (), ())
    run.run_header = collect_run_header({}, ModelOptions(beam_theory="timoshenko"))
    loaded = MatrixRun.load(run.dump(tmp_path / "run.json"))
    assert loaded.run_header is not None
    assert loaded.run_header["model"]["beam_theory"]["selected"] == "timoshenko"
    assert loaded.run_header["model"]["beam_theory"]["role"] == ROLE_VARIANT
    assert loaded.run_header["model"]["loss_model"]["role"] == ROLE_DEFAULT
    assert "suite_mismatch" in loaded.run_header
