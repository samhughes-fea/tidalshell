"""The suite lock file loads and reports mismatches without stopping a run."""

from __future__ import annotations

from tidalshell.results.suite_manifest import (
    attach_suite_mismatch,
    load_suite_manifest,
    suite_mismatch,
)


def test_manifest_has_full_shas() -> None:
    locked = load_suite_manifest()
    for name, sha in locked.items():
        assert len(sha) == 40, name
        assert all(character in "0123456789abcdef" for character in sha), name


def test_mismatch_records_wrong_and_missing() -> None:
    locked = {"bem": "a" * 40, "shell-fem": "b" * 40}
    found = {"bem": "c" * 40}
    assert suite_mismatch(found, locked) == {
        "bem": {"expected": "a" * 40, "found": "c" * 40},
        "shell-fem": {"expected": "b" * 40, "found": None},
    }


def test_attach_keeps_an_empty_mismatch_object() -> None:
    locked = {"bem": "a" * 40}
    header = attach_suite_mismatch(
        {"python": "3.12.3", "cpu_count": 1, "revisions": {"bem": "a" * 40}},
        expected=locked,
    )
    assert header["suite_mismatch"] == {}
