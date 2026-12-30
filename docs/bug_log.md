# Bug log

Faults found in tidalshell itself, one row each, newest last. An entry is written when the
fault is found and never deleted. GitHub issues hold the discussion; a fault in another tool
of the suite is in that tool's log. The log starts in December 2026: faults fixed before
that are in [CHANGELOG.md](../CHANGELOG.md).

## Results

| ID | Status | Symptom | Evidence | Root cause | Fix | Verification | Issue, PR |
|---|---|---|---|---|---|---|---|
| RES-001 | Fixed | Results on the plate that closes the tip were labelled `skin`, so failure and strain energy by region counted it as skin. Labels only; no stress or load was wrong. | `region_of(partition="skin", layers=("skin",), surface="tip_closure")` returned `"skin"` | The kernel names the closure's partition `skin` and its surface `tip_closure`; the partition was tested first | `region_of` (`src/results/result_levels.py`) tests ribs and the tip closure first | `tests/test_result_levels.py::test_region_follows_kernel_partition_and_layers` | #120, #122 |
| RES-002 | Fixed | With `--mid-plane-nodes`, some web feet stayed on the skin's outer face when elements were small against the wall: two mesh sizes were two models, with different mass and stiffness. Reaches runs with that option only (since #117, off by default, not released). | A box with 40 mm thick skins and a web 0.2 m high: feet at the skins' middles with 4 elements over the web, on their outer faces with 10 or 25 | Only the foot moved, not the web's other nodes, so the element beside it lost most of its area and the rule against spoilt elements put the foot back | `_follow` (`benchmarks/beam_vs_shell/whole_blade/shell_reference.py`) spreads the feet's moves over the web's nodes | `tests/test_whole_blade_shell_reference.py::test_a_webs_nodes_follow_its_feet_on_any_mesh` | #138, #139 |

## Loads

| ID | Status | Symptom | Evidence | Root cause | Fix | Verification | Issue, PR |
|---|---|---|---|---|---|---|---|
| LDS-001 | Open | The design loop's lift and drag act at the wrong place along the chord, so the shell gets too little nose-up torque. Twist, and stresses in the walls that carry torsion, are wrong; bending hardly moves. Reaches `aerodynamic_load` and `distributed_forces`: the design loop, `ply_failure.py`, `design_cases.py`, `load_envelope.py` and the shells of `reference_rotors.py`, whose beams put the same forces on the beam's own axis. The whole-blade benchmark has its own loads. | `examples/tidal_12m.json`, 0.16 m elements, 400 kN flapwise: the nodes' mean lies 0.31 to 0.50 chord from the nose and 44 kN m is missing; with it the tip twist goes from -17 to -104 mrad, the tip deflection up 0.3 % | `distributed_forces` shares a force equally between a station's nodes, so it acts at their mean, which also moves with the mesh. bem's load case does not carry the position it refers to | Proposed in #151; moves results, so it waits for the owner's yes | None yet | #151 |
| LDS-002 | Open | A nose-up pitch moment turns the nose down. No effect while the polar has no `Cm`, which is the default. | A unit positive moment from bem gives a positive moment about z in the kernel's axes, nose down | The docstring takes bem's nose-up `Cm` for its positive pitch, which turns the nose the other way; `test_pitch_moment_is_a_couple_about_the_station` asserts it | Proposed in #151; moves results, so it waits for the owner's yes | None yet | #151 |
| LDS-003 | Open | The pitch moment pushes the skin in and out and so bends the section. No effect while the polar has no `Cm`. | On the 12 m example 74 to 87 % of the nodal forces, by size, is normal to the wall outboard of 2 m | The forces are at right angles to the line from the station's centre, not along the walls. shell-fem's `add_sectional_torque` has the same pattern (samhughes-fea/shell-fem#266) | Proposed in #151; moves results, so it waits for the owner's yes | None yet | #151 |
| LDS-004 | Open | Nodes between full stations each take a whole station's share of the load: right total, lumpy loads. Local stresses were not measured. | On the 12 m example 62 of 152 z values are not full sections; they take 43 of 400 kN, up to 3.8 kN on one node. Loading full stations only moves the tip twist by 5 mrad | Every distinct z of the mesh counts as a station | Proposed in #151; moves results, so it waits for the owner's yes | None yet | #151 |
