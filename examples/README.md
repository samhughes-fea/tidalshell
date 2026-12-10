# Examples

Short demonstrations of the code, one mechanism each, with figures. Each script runs on a
small synthetic body and writes PNGs (and a JSON of the numbers it shows) to
`runs/examples/<name>/` (git-ignored). Validation against reference blades runs
outside this repository, on private data (see [docs/setup.md](../docs/setup.md#private-data)).

The station-network demonstrations (trailing-edge regimes, wall fit, lofted station mesh,
curvature sizing, topology events, wing box, wall reference, section-network axes) were
removed with that geometry. The kernel owns the trailing edge. Bond and core stay
materials inside the section.

| script | demonstrates | runtime |
|---|---|---|
| `laminate_plies.py` | the wall laminate as ply footprints: unrolled thickness with the ply drops and the caps' stagger, each layup along the span, ply stacks and their CLT ABD | ~3 s (no mesh) |
| `laminate_sampling_gci.py` | mesh convergence by GCI and Richardson extrapolation on three meshes, and how it depends on where each element takes its laminate: the bay's root station (production), its mid-span, or spanwise-constant layups (control) | ~45 min (9 shell-fem solves; reuses finished ones) |
| `ply_failure.py` | the strength criteria (max stress, Tsai-Hill, Tsai-Wu, Hashin): FI = 1 envelopes, and FI through a stack under a prescribed strain and curvature | ~3 s (no solver) |

```bash
python examples/laminate_plies.py --z 4.0
python examples/ply_failure.py
python examples/laminate_sampling_gci.py --cases root mid const
```

`tidal_12m.json` is the default synthetic 12 m tidal blade as a parameter file
(`python -m tidalshell build examples/tidal_12m.json`).
