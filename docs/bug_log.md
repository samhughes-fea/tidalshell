# Bug log

Faults found in tidalshell itself, one row each, newest last. An entry is written when the
fault is found and never deleted. GitHub issues hold the discussion; a fault in another tool
of the suite is in that tool's log. The log starts in December 2026: faults fixed before
that are in [CHANGELOG.md](../CHANGELOG.md).

## Results

| ID | Status | Symptom | Evidence | Root cause | Fix | Verification | Issue, PR |
|---|---|---|---|---|---|---|---|
| RES-001 | Fixed | Results on the plate that closes the tip were labelled `skin`, so failure and strain energy by region counted it as skin. Labels only; no stress or load was wrong. | `region_of(partition="skin", layers=("skin",), surface="tip_closure")` returned `"skin"` | The kernel names the closure's partition `skin` and its surface `tip_closure`; the partition was tested first | `region_of` (`src/results/result_levels.py`) tests ribs and the tip closure first | `tests/test_result_levels.py::test_region_follows_kernel_partition_and_layers` | #120, #122 |
