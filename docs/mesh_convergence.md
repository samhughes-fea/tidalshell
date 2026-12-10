# Mesh convergence of the integral parameters

Evidence for the T5 mesh-convergence gate on the partition mesher solved by shell-fem,
on the synthetic solver-report blade (`tests/conftest.py` `small_params`). Ported from the
archived repository's #59.

## Partition mesher, shell-fem: GCI of the integral parameters (2026-12-05)

Owner's direction (2026-12-04): no finer meshes than 0.040 m. Instead, judge the integral
parameters on three meshes by the grid convergence index and extrapolate them to h → 0
(Celik et al. 2008, J. Fluids Eng. 130, 078001; shell-fem's
`processing.diagnostics.grid_convergence_index`). h is the representative size
(A / N)^(1/2). The parameters are the first four frequencies, the mass, and the tip
rotation and deflection per unit tip moment in the tip chord frame (a rigid fit to the
tip nodes; flap is about the chord, edge about the normal). Each gets its observed order p
with the Richardson extrapolation and GCI_fine (Fs 1.25), and the same with p fixed at 2
(Fs 3). `scripts/partition_convergence.py --target-h 0.08 --factors 2 1 0.5` writes the
series; `tests/test_partition_gci.py` recomputes the table from
`tests/data/partition_gci.json`.

Meshes: nominal h 0.16 / 0.08 / 0.04 m, 6,570 / 19,294 / 51,001 elements, representative
h 0.0763 / 0.0445 / 0.0274 m (r21 = 1.63, r32 = 1.71). The 0.08 / 0.056 / 0.04 m triple of
the earlier T5 re-run was rejected for this: 0.056 m has only 1.38× the elements of 0.08 m
(r32 = 1.18, below Celik's 1.3) and its observed orders scatter from 0.3 to 6.8.

| Parameter | 0.040 m | p | φ_ext (p) | GCI_fine | φ_ext (p = 2) | GCI_fine (p = 2) |
|---|---:|---:|---:|---:|---:|---:|
| f1 (Hz) | 4.1456 | 0.32 | 4.0894 | 1.70 % | 4.1399 | 0.41 % |
| f2 (Hz) | 6.1123 | 0.36 | 6.0096 | 2.10 % | 6.1004 | 0.58 % |
| f3 (Hz) | 12.9264 | 0.24 | 12.7655 | 1.56 % | 12.9146 | 0.27 % |
| f4 (Hz) | 19.9643 | 1.33 | 19.7958 | 1.06 % | 19.8708 | 1.40 % |
| mass (kg) | 697.93 | 2.46 | 697.03 | 0.16 % | 696.67 | 0.55 % |
| tip rotation, flap (rad/MN m) | 7.914 | 4.78 | 7.917 | 0.04 % | 7.930 | 0.59 % |
| tip rotation, edge (rad/MN m) | 1.0465 | 2.69 | 1.0521 | 0.67 % | 1.0557 | 2.62 % |
| tip deflection, flap (m/MN m) | 10.766 | 2.65 (osc.) | 10.768 | 0.02 % | 10.769 | 0.08 % |
| tip deflection, edge (m/MN m) | 2.2888 | 1.86 | 2.2932 | 0.24 % | 2.2927 | 0.52 % |

What it says. The tip compliances and the mass converge at about the element's formal
order (observed p 1.9–4.8, flap deflection oscillating by 0.02 %), with GCI under 0.7 %
on the observed order. The frequencies do not: their observed orders are 0.2–0.4 for modes
1–3, far below 2, so the three meshes are not in their asymptotic range and the observed-
order extrapolation (1–2 % below the 0.040 m value, GCI 1.6–2.1 %) is not trustworthy.
A likely cause is that each bay takes its root station's laminate, so the mass and
stiffness distribution itself changes with the span spacing; that was not tested here.
With p fixed at 2 every quantity except the edgewise tip rotation sits inside a 2 % band
(f1–f4 0.3–1.4 %, mass 0.5 %); the edgewise tip rotation's band is 2.6 %.

## Laminate sampling and the frequencies' order (2026-12-05)

Test of the hypothesis that the low observed order of the frequencies (previous section) comes from
each bay taking its root station's laminate, so that every ply drop lags by up to one bay
and that lag only shrinks like h. Same three meshes, two more cases
(`examples/laminate_sampling_gci.py`): `mid`, each skin and web element takes the laminate
at its bay's mid-span (`MeshParams.laminate_station = "mid"`); `const`, spanwise-constant
layups (skin 8 triax plies, caps 18 UD plies, root to tip), a different blade used as a
control because its laminate does not depend on h.

| Case | f1–f4 observed p | f1–f4 GCI_fine | f1–f4 GCI (p = 2) | mass p / GCI |
|---|---|---|---|---|
| root (production) | 0.32 / 0.36 / 0.23 / 1.33 | 1.70 / 2.10 / 1.56 / 1.06 % | 0.41 / 0.58 / 0.27 / 1.40 % | 2.46 / 0.16 % |
| mid | 1.05 / 1.22 / 0.80 / 1.33 (f1, f2 oscillate) | 0.29 / 0.21 / 0.36 / 0.96 % | 0.28 / 0.25 / 0.25 / 1.28 % | 1.17 / 0.10 % |
| const | 0.93 / 3.13 / 0.41 / 0.55 | 0.15 / 0.00 / 0.28 / 0.23 % | 0.12 / 0.01 / 0.09 / 0.11 % | 1.38 / 0.03 % |

The laminate lag is the largest part of the mode 1–3 error: sampling at mid-span cuts
their GCI from 1.6–2.1 % to 0.2–0.4 %. It does not bring the order back to 2 (0.8–1.2).
Mode 4's error is almost unchanged by mid-span sampling (GCI 1.06 → 0.96 %, p 1.33 both),
so a second first-order source remains there. With constant layups the mesh-to-mesh
changes fall to 0.1 % or less, but the orders are still not 2, and the mass still moves
0.03 % with the mesh. Changes that small do not give a reliable order. (The series fixes
`field_resolution` and `chordal_tolerance`, but neither reaches the kernel partition
mesher, which is sized by h alone: re-running the root case with both scaled with h gave
the same frequencies to five digits.) The
production default stays `root`.

**Mesh stations at the ply drops (2026-12-05).** The kernel already makes every layer
extent end a mesh station (decision 0028, kernel #197, after tidalshell's pin), but
tidalshell hands the kernel its thicknesses as functions of z, so the kernel never sees
the drops. Forcing a station at every drop of the skin and cap layups (34 stations, a
test patch of the blade's `forced_stations`) with mid-bay sampling gives:

| Case | f1–f4 observed p | f1–f4 GCI_fine | mass p / GCI |
|---|---|---|---|
| drop stations, mid-bay sampling | 0.93 / 1.08 / 1.63 / 2.49 | 0.11 / 0.10 / 0.05 / 0.26 % | 0.76 / 0.04 % |

Modes 1–3 GCI fall 15–30× from production and mode 4 converges at p = 2.5. Sampling must
be off the station: with drops as stations and root sampling, a drop rounded to 1e-9 m
below the ply's own end left the ply on the whole next bay, and the skin mass then fell
0.1–0.15 % per refinement.
