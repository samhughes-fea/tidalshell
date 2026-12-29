# Bug log

Faults found in tidalshell itself, one row each, newest last. An entry is written when the
fault is found and never deleted. GitHub issues hold the discussion; a fault in another tool
of the suite is in that tool's log. The log starts in December 2026: faults fixed before
that are in [CHANGELOG.md](../CHANGELOG.md).

## Results

| ID | Status | Symptom | Evidence | Root cause | Fix | Verification | Issue, PR |
|---|---|---|---|---|---|---|---|
| RES-001 | Fixed | Results on the plate that closes the tip were labelled `skin`, so failure and strain energy by region counted it as skin. Labels only; no stress or load was wrong. | `region_of(partition="skin", layers=("skin",), surface="tip_closure")` returned `"skin"` | The kernel names the closure's partition `skin` and its surface `tip_closure`; the partition was tested first | `region_of` (`src/results/result_levels.py`) tests ribs and the tip closure first | `tests/test_result_levels.py::test_region_follows_kernel_partition_and_layers` | #120, #122 |
| RES-002 | Fixed | With `--mid-plane-nodes`, some web feet stayed on the skin's outer face when elements were small against the wall: two mesh sizes were two models, with different mass and stiffness. Reaches runs with that option only (since #117, off by default, not released). | A box with 40 mm thick skins and a web 0.2 m high: feet at the skins' middles with 4 elements over the web, on their outer faces with 10 or 25 | Only the foot moved, not the web's other nodes, so the element beside it lost most of its area and the rule against spoilt elements put the foot back | `_follow` (`benchmarks/beam_vs_shell/whole_blade/shell_reference.py`) spreads the feet's moves over the web's nodes | `tests/test_whole_blade_shell_reference.py::test_a_webs_nodes_follow_its_feet_on_any_mesh` | #138, #PRNO |
