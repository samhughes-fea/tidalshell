# Section-code benchmark references

The external cross-section codes that anisotropic-section-model is compared against,
with where to find each one's documentation and how to cite it. The adapters to these
codes belong to anisotropic-section-model, and tidalshell imports them for its section
studies ([solver adapters](solver_adapters.md#where-each-adapter-lives), G-0024).

This page links to the documents and does not hold copies of them. A manual whose terms
forbid redistribution stays out of git (AGENTS.md rules 15 and 18). If you have a local
copy, keep it in the git-ignored `tools/` folder next to the code it documents.

| Code | What it is | Licence | Documentation |
|---|---|---|---|
| OpenSG | Open-source multiscale constitutive modelling based on the mechanics of structure genome (beam, plate and 3D solid properties, with ply-level stress recovery). It is an open alternative to BECAS and VABS. | Apache-2.0 | [docs](https://wenbinyugroup.github.io/OpenSG/index.html), [source](https://github.com/wenbinyugroup/OpenSG), report SAND2025-15297 (below) |
| VABS | Variational asymptotic beam sectional analysis, from the same group as OpenSG | proprietary | [vabs-doc](https://github.com/wenbinyugroup/vabs-doc) (Sphinx sources; the most complete VABS documentation) |
| BECAS | Beam cross-section analysis for anisotropic, inhomogeneous sections (DTU) | licensed, signed DTU agreement | User's manual, Risø-R-1785(EN), cited below; readable only with a BECAS licence |

## OpenSG

OpenSG is a critical open benchmark for the section model (owner, 2026-12-15), because
anyone can run it, and so a comparison against it can be repeated by others.

* Documentation: <https://wenbinyugroup.github.io/OpenSG/index.html>. It covers
  [installation](https://wenbinyugroup.github.io/OpenSG/installation.html),
  [getting started](https://wenbinyugroup.github.io/OpenSG/getting_started.html),
  [tutorials](https://wenbinyugroup.github.io/OpenSG/tutorials/index.html),
  [theory](https://wenbinyugroup.github.io/OpenSG/theory/index.html) and the
  [reference](https://wenbinyugroup.github.io/OpenSG/reference/index.html) (YAML case
  keys, output files, Python functions).
* Source: <https://github.com/wenbinyugroup/OpenSG> (Apache-2.0). It installs with
  `pip install opensg` and runs a case with `opensg case.yaml`, from a finite-element
  mesh of the structure genome.
* Report: A. Bagla, E. Camarena and W. Yu, *OpenSG: A multiscale constitutive modeling
  approach for realistic thin-walled composite structures*, Sandia National
  Laboratories, SAND2025-15297, December 2025. It derives the beam models (shell
  cross-sections, tapered beams, panel buckling), verifies them against VABS/SwiftComp
  and direct numerical simulation, and works its examples on a wind turbine blade. The
  report describes the FEniCSx implementation; the current documentation describes the
  2.x release.

## VABS

The most complete VABS documentation is the Sphinx source in
<https://github.com/wenbinyugroup/vabs-doc>. It builds locally with
`uv run sphinx-build -M html source build`. anisotropic-section-model's
`benchmarks/vabs_becas` compares against published VABS numbers.

## BECAS

J. P. Blasques, *User's Manual for BECAS: A cross section analysis tool for anisotropic
and inhomogeneous beam sections of arbitrary geometry*, Risø DTU, Risø-R-1785(EN), 2012.
It is listed on DTU Orbit (orbit.dtu.dk). The manual's own terms let only holders of a
BECAS licence read it, so it is never committed, uploaded or quoted at length. Keep a
local copy with the BECAS installation in `tools/` ([setup](setup.md)). Results computed
with BECAS cite Blasques and Stolpe (2012).
