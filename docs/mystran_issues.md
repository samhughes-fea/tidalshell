# MYSTRAN 19.0.0 — defects found while validating tidalshell decks

Both are reproduced by `tests/test_solver.py` / `scripts`-style one-element decks and are
worked around in tidalshell. Ready to file at
https://github.com/MYSTRANsolver/MYSTRAN/issues.

## 1. PCOMP mass uses the previous ply's density

`Source/EMG/EMG1/SHELL_ABD_MATRICES.f90`, ply loop (`ply_do`):

```fortran
MASS_PER_UNIT_AREA = MASS_PER_UNIT_AREA + (RHO(1)*TPLY)   ! line ~331
...
CALL MATERIAL_PROPS_2D ( WRITE_WARN )                      ! sets RHO(1) for THIS ply (later)
```

`RHO(1)` is loaded for ply K only after ply K's mass has been accumulated, so ply K is
weighted with ply K-1's density (ply 1 with whatever was left from the previous element).
Effect on a 12 m blade with glass/foam/glass sandwich webs: total mass 857.3 kg instead of
681.3 kg (+26 %); an off-by-one model reproduces the solver's gravity reaction to 0.1 N.
Fix: move the mass accumulation after `CALL MATERIAL_PROPS_2D`.
Workaround used: zero ply densities, laminate mass carried as PCOMP `NSM`.

## 2. PLOAD4 with only P1 is read as zero when a LOAD combination card exists

`Source/LK1/L1D/PRESSURE_DATA_PROC.f90`:

```fortran
READ(JCARD(K+3),'(F16.0)') RPDAT1      ! K is left over from the k_do2 search over LSID
```

The first pressure is read from field `K+3`, where `K` is the position of the load set in
the subcase's load-set list. Without a LOAD card `K = 1` (field 4 = P1, correct); with one,
`K > 1` and a blank field is read, so P1 = 0 and the blank P2-P4 inherit zero. A one-element
plate gives reaction 0 instead of -100 N. Fix: read `JCARD(4)`.
Workaround used: PLOAD4 written with P1-P4 explicit, pressure set listed first in LOAD.

## Misleading messages (not defects)

* `INCLUDE` is merged by the pre-processor, but the INCLUDE line is then reported as
  "card name not found ... PRIOR ENTRY NOT PROCESSED".
* "MATERIAL ANGLE FOR QUAD4 ... IS NOT USED FOR PLATE ELEMENTS WITH PCOMP PROPERTIES"
  (EMG.f90) is stale: `ROT_COMP_ELEM_AXES` adds THETA (from side 1-2) to every ply angle,
  verified with UD strips at 0/30/90 deg against CLT.
