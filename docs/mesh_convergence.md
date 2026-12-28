# Mesh convergence of the integral parameters

Evidence for the T5 mesh-convergence gate on the partition mesher solved by shell-fem,
on the synthetic solver-report blade (`tests/conftest.py` `small_params`). Ported from the
archived repository's #59.

## Partition mesher, shell-fem: GCI of the integral parameters (2026-12-28)

Owner's direction (2026-12-04): no finer meshes than 0.040 m. Instead, judge the integral
parameters on three meshes by the grid convergence index and extrapolate them to h → 0
(Celik et al. 2008, J. Fluids Eng. 130, 078001; shell-fem's
`processing.diagnostics.grid_convergence_index`). h is the representative size
(A / N)^(1/2). The parameters are the first four frequencies, the mass, and the tip
rotation and deflection per unit tip moment in the tip chord frame (flap is about the
chord, edge about the normal). Each gets its observed order p with the Richardson
extrapolation and GCI_fine (Fs 1.25), and the same with p fixed at 2 (Fs 3).
`scripts/partition_convergence.py --target-h 0.08 --factors 2 1 0.5` writes the
series; `tests/test_partition_gci.py` recomputes the table from
`tests/data/partition_gci.json`.

The tip moment is spread over the skin and web walls at the tip, and the tip motion is the
rigid fit to the same walls. Both weight a node by the wall length it stands for. Until
2026-12-28 every node on the tip plane counted the same, the inner nodes of the tip closure
included, so the load and the rotation changed with the node spacing. On the meshes below
that definition gives a GCI (p = 2) of 12 % for the flapwise and 8 % for the edgewise
rotation; the weighted one gives 0.3 % for both.

Meshes (kernel 0.9.19): nominal h 0.16 / 0.08 / 0.04 m, 4,731 / 9,205 / 28,591 elements,
representative h 0.0899 / 0.0644 / 0.0366 m (r21 = 1.76, r32 = 1.39).

| Parameter | 0.040 m | p | φ_ext (p) | GCI_fine | φ_ext (p = 2) | GCI_fine (p = 2) |
|---|---:|---:|---:|---:|---:|---:|
| f1 (Hz) | 4.1461 | 2.57 | 4.1445 | 0.05 % | 4.1435 | 0.19 % |
| f2 (Hz) | 6.1134 | 2.73 | 6.1076 | 0.12 % | 6.1033 | 0.50 % |
| f3 (Hz) | 12.9267 | 3.14 | 12.9233 | 0.03 % | 12.9186 | 0.19 % |
| f4 (Hz) | 19.9709 | 3.01 | 19.9364 | 0.22 % | 19.8973 | 1.11 % |
| mass (kg) | 697.89 | 1.95 | 696.71 | 0.21 % | 696.76 | 0.48 % |
| tip rotation, flap (rad/MN m) | 7.267 | 4.46 | 7.268 | 0.02 % | 7.274 | 0.29 % |
| tip rotation, edge (rad/MN m) | 0.9028 | 1.19 | 0.9048 | 0.28 % | 0.9037 | 0.31 % |
| tip deflection, flap (m/MN m) | 10.761 | 5.69 (osc.) | 10.761 | 0.00 % | 10.763 | 0.07 % |
| tip deflection, edge (m/MN m) | 2.2858 | 0.40 | 2.3232 | 2.05 % | 2.2903 | 0.60 % |

What it says. With p fixed at 2 every quantity sits inside a 1.2 % band, and all but the
fourth frequency inside 0.6 %. The frequencies now fall steadily with an observed order of
2.6 to 3.1 and a GCI of at most 0.22 %. On the meshes of 2026-12-05 (6,570 / 19,294 /
51,001 elements) their order was 0.2 to 0.4 for modes 1 to 3 and the GCI 1.6 to 2.1 %,
while the 0.040 m values differed from today's by at most 0.03 %: the fine results hardly
moved, the coarser meshes did. The edgewise tip deflection changes by 0.3 to 0.4 % from
mesh to mesh without slowing down, so its observed order (0.40) and the extrapolation on it
are not to be trusted; use the p = 2 band.

## Laminate sampling and the frequencies' order (2026-12-28)

By default each bay takes its root station's laminate, so every ply drop lags by up to one
bay and that lag only shrinks like h. Same three meshes, two more cases
(`examples/laminate_sampling_gci.py`): `mid`, each skin and web element takes the laminate
at its bay's mid-span (`MeshParams.laminate_station = "mid"`); `const`, spanwise-constant
layups (skin 8 triax plies, caps 18 UD plies, root to tip), a different blade used as a
control because its laminate does not depend on h.

| Case | f1–f4 observed p | f1–f4 GCI_fine | f1–f4 GCI (p = 2) | mass p / GCI |
|---|---|---|---|---|
| root (production) | 2.57 / 2.73 / 3.14 / 3.01 | 0.05 / 0.12 / 0.03 / 0.22 % | 0.19 / 0.50 / 0.19 / 1.11 % | 1.95 / 0.21 % |
| mid | 0.21 / 3.93 / 3.46 / 3.02 (f1, f2 oscillate) | 1.81 / 0.04 / 0.02 / 0.19 % | 0.26 / 0.39 / 0.15 / 1.00 % | 1.39 / 0.06 % |
| const | 0.66 / 1.45 / 4.30 / 2.93 (f1, f3 oscillate) | 0.18 / 0.13 / 0.00 / 0.02 % | 0.09 / 0.19 / 0.03 / 0.10 % | 2.00 / 0.01 % |

Mid-span sampling no longer makes a clear difference to the frequencies: at p = 2 the two
cases are within 0.11 points of each other. (The 1.81 % of mode 1 comes from its order of
0.21, on changes that oscillate, and is not an error estimate.) It still cuts the GCI of the
mass, from 0.21 to 0.06 %. With constant layups every band at p = 2 is at most 0.19 %, which
suggests that most of what is left in mode 4 comes from the layups' change along the span.
The production default stays `root`.

On the meshes of 2026-12-05 the lag looked like the largest part of the mode 1 to 3 error
(GCI 1.6 to 2.1 % with `root`, 0.2 to 0.4 % with `mid`). The low orders there made the
`root` figures unreliable.

**Mesh stations at the ply drops (2026-12-05, on the meshes of that date; not repeated
since).** The kernel already makes every layer
extent end a mesh station (decision 0028, kernel #197, after tidalshell's pin), but
tidalshell hands the kernel its thicknesses as functions of z, so the kernel never sees
the drops. Forcing a station at every drop of the skin and cap layups (34 stations, a
test patch of the blade's `forced_stations`) with mid-bay sampling gives:

| Case | f1–f4 observed p | f1–f4 GCI_fine | mass p / GCI |
|---|---|---|---|
| drop stations, mid-bay sampling | 0.93 / 1.08 / 1.63 / 2.49 | 0.11 / 0.10 / 0.05 / 0.26 % | 0.76 / 0.04 % |

Modes 1–3 GCI fall 15–30× from the production values of that date and mode 4 converges at p = 2.5. Sampling must
be off the station: with drops as stations and root sampling, a drop rounded to 1e-9 m
below the ply's own end left the ply on the whole next bay, and the skin mass then fell
0.1–0.15 % per refinement.
