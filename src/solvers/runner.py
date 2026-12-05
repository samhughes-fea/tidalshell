"""Solver runners: run an exported deck and read the results back (OP2 via pyNastran).

A solver is described by two things:

* a :class:`SolverDialect` — what the exported deck must look like for that solver
  (self-contained bulk data, extra parameters);
* a :class:`SolverRunner` — how to invoke it and how to judge the run.

MYSTRAN (open source, ``tools/mystran``) and commercial MSC/Simcenter Nastran
(``NASTRAN_PATH``) are provided. MYSTRAN reads the same decks as Nastran. Two of its
messages are misleading (checked against its source and ``tests/test_solver.py``):

* ``INCLUDE`` files are merged by a pre-processor; the INCLUDE line is afterwards reported as
  an unknown card, which is harmless;
* "MATERIAL ANGLE ... IS NOT USED FOR PLATE ELEMENTS WITH PCOMP PROPERTIES" comes from a
  stale code path: the composite routine adds the CQUAD4 THETA (measured from side 1-2, as
  in Nastran) to every ply angle.

Two MYSTRAN defects are worked around (reproduced in ``tests/test_solver.py``):

* PCOMP mass uses the previous ply's density for each ply -> ``mass_as_nsm`` dialect;
* with a LOAD combination card, a PLOAD4 giving only P1 is read as zero pressure -> PLOAD4
  is always written with P1-P4 (see :class:`tidalshell.loads.cards.PressureLoad`).
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..core.errors import TidalShellError

_REPO_TOOLS = Path(__file__).resolve().parents[2] / "tools"


class SolverError(TidalShellError):
    """The solver could not be run or did not terminate normally."""


@dataclass(frozen=True)
class SolverDialect:
    """Deck requirements of one solver."""

    name: str
    inline_includes: bool = False
    extra_params: tuple[str, ...] = ()
    #: carry laminate mass as NSM with zero ply densities (MYSTRAN PCOMP mass defect)
    mass_as_nsm: bool = False


NASTRAN_DIALECT = SolverDialect("nastran")
MYSTRAN_DIALECT = SolverDialect("mystran", mass_as_nsm=True)


@dataclass(frozen=True)
class SolverResult:
    deck: Path
    returncode: int
    normal_termination: bool
    f06: Path | None
    op2: Path | None
    fatal: tuple[str, ...] = ()
    warnings: Counter[str] = field(default_factory=Counter)

    def raise_on_failure(self) -> SolverResult:
        if not self.normal_termination or self.fatal:
            detail = "; ".join(self.fatal[:5]) or f"return code {self.returncode}"
            raise SolverError(f"{self.deck.name}: solver failed ({detail})")
        return self

    def buckling_factors(self) -> list[float]:
        """Linear buckling load factors from the F06 table of a SOL 105 run (the multiples
        of the preload at which each mode buckles), in extraction order."""
        if self.f06 is None:
            raise SolverError(f"{self.deck.name}: no F06 output")
        out: list[float] = []
        in_table = False
        for line in self.f06.read_text(errors="replace").splitlines():
            if "buckling load factors" in line:
                in_table, out = True, []
                continue
            if in_table:
                parts = line.split()
                if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                    out.append(float(parts[2]))
                elif out and parts:
                    in_table = False
        return out

    def eigenfrequencies(self) -> list[float]:
        """Natural frequencies [Hz] from the F06 real-eigenvalue table."""
        if self.f06 is None:
            raise SolverError(f"{self.deck.name}: no F06 output")
        freqs: list[float] = []
        in_table = False
        for line in self.f06.read_text(errors="replace").splitlines():
            if "R E A L   E I G E N V A L U E S" in line:
                in_table, freqs = True, []
                continue
            if in_table:
                parts = line.split()
                if len(parts) >= 5 and parts[0].isdigit() and parts[1].isdigit():
                    freqs.append(float(parts[4]))
                elif freqs and not line.strip():
                    in_table = False
        return freqs

    def ply_stresses(self) -> dict[int, dict[tuple[int, int], tuple[float, float, float]]]:
        """MYSTRAN's layered-composite ply stresses from the F06 (they are not in the OP2):
        subcase -> (element id, ply number from 1) -> (sigma1, sigma2, tau12) in the ply
        axes. Used to cross-check :mod:`tidalshell.strength` recovery."""
        if self.f06 is None:
            raise SolverError(f"{self.deck.name}: no F06 output")
        out: dict[int, dict[tuple[int, int], tuple[float, float, float]]] = {}
        subcase, table, eid = 0, False, 0
        for line in self.f06.read_text(errors="replace").splitlines():
            if "OUTPUT FOR SUBCASE" in line:
                subcase, table = int(line.split()[-1]), False
                continue
            if " S T R " in line or " F O R C E " in line or " D I S P " in line:
                # a spaced-out table title: only the layered-composite stress table is read
                table = "S T R E S S E S   I N   L A Y E R E D" in line
                if table:
                    out.setdefault(subcase, {})
                continue
            if not table:
                continue
            parts = line.split()
            try:
                vals = [float(v) for v in parts]
            except ValueError:
                continue
            if len(vals) == 11 and vals[0].is_integer() and vals[1].is_integer():
                eid, ply, s = int(vals[0]), int(vals[1]), vals[2:5]
            elif len(vals) == 10 and vals[0].is_integer() and eid:
                ply, s = int(vals[0]), vals[1:4]
            else:
                continue
            out[subcase][(eid, ply)] = (s[0], s[1], s[2])
        return out

    def read_op2(self):  # type: ignore[no-untyped-def]
        """pyNastran OP2 model of the results."""
        from pyNastran.op2.op2 import read_op2

        if self.op2 is None:
            raise SolverError(f"{self.deck.name}: no OP2 output")
        return read_op2(str(self.op2), debug=None, mode="nx")


class SolverRunner(ABC):
    """Runs a deck written in this runner's dialect."""

    dialect: SolverDialect

    @property
    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def run(self, deck: Path, timeout: float = 3600.0) -> SolverResult: ...


def _find(env: str, bundled: Path, names: tuple[str, ...]) -> Path | None:
    if os.environ.get(env):
        return Path(os.environ[env])
    if bundled.exists():
        return bundled
    for n in names:
        w = shutil.which(n)
        if w:
            return Path(w)
    return None


def _messages(text: str, pattern: str) -> list[str]:
    return [re.sub(r"\s+", " ", ln.strip()) for ln in text.splitlines()
            if re.search(pattern, ln)]


class MystranRunner(SolverRunner):
    dialect = MYSTRAN_DIALECT

    def __init__(self, executable: str | Path | None = None) -> None:
        self.executable = Path(executable) if executable else _find(
            "MYSTRAN_PATH", _REPO_TOOLS / "mystran" / "mystran.exe", ("mystran",))

    @property
    def available(self) -> bool:
        return self.executable is not None and self.executable.exists()

    def run(self, deck: Path, timeout: float = 3600.0) -> SolverResult:
        if not self.available:
            raise SolverError("MYSTRAN executable not found (set MYSTRAN_PATH)")
        deck = Path(deck)
        # output to a file, not pipes: on a timeout the process tree is killed and nothing
        # waits on pipes a stuck solver still holds (a capture_output run blocked for hours)
        log = deck.with_suffix(".stdout")
        with log.open("w", encoding="latin-1") as fh:
            proc = subprocess.Popen([str(self.executable), deck.name], cwd=deck.parent,
                                    stdout=fh, stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                _kill_tree(proc)
                raise SolverError(f"MYSTRAN timed out after {timeout} s") from exc
        output = log.read_text(encoding="latin-1", errors="replace")
        stem = deck.with_suffix("")
        f06 = _first_existing(stem, (".F06", ".f06"))
        op2 = _first_existing(stem, (".OP2", ".op2"))
        err = _first_existing(stem, (".ERR", ".err"))
        err_text = err.read_text(errors="replace") if err else ""
        f06_text = f06.read_text(errors="replace") if f06 else ""
        fatal = tuple(_messages(err_text + "\n" + f06_text, r"FATAL|\*ERROR"))
        warnings = Counter(re.sub(r"\d+", "#", m)
                           for m in _messages(err_text, r"WARNING"))
        normal = "terminated normally" in output
        return SolverResult(deck, int(proc.returncode), normal, f06, op2, fatal, warnings)


class NastranRunner(SolverRunner):
    """MSC / Simcenter Nastran (licensed): ``NASTRAN_PATH`` points at the launcher."""

    dialect = NASTRAN_DIALECT

    def __init__(self, executable: str | Path | None = None, smp: int = 8) -> None:
        self.executable = Path(executable) if executable else _find(
            "NASTRAN_PATH", Path("__no_bundled_nastran__"), ("nastran", "nastran.exe"))
        self.smp = smp

    @property
    def available(self) -> bool:
        return self.executable is not None and self.executable.exists()

    def run(self, deck: Path, timeout: float = 3600.0) -> SolverResult:
        if not self.available:
            raise SolverError("Nastran executable not found (set NASTRAN_PATH)")
        deck = Path(deck)
        proc = subprocess.run([str(self.executable), deck.name, f"smp={self.smp}",
                               "scr=yes", "batch=no"], cwd=deck.parent, capture_output=True,
                              text=True, timeout=timeout, check=False)
        stem = deck.with_suffix("")
        f06 = _first_existing(stem, (".f06", ".F06"))
        op2 = _first_existing(stem, (".op2", ".OP2"))
        text = f06.read_text(errors="replace") if f06 else ""
        fatal = tuple(_messages(text, r"FATAL"))
        warnings = Counter(re.sub(r"\d+", "#", m) for m in _messages(text, r"WARNING"))
        normal = bool(f06) and not fatal
        return SolverResult(deck, proc.returncode, normal, f06, op2, fatal, warnings)


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill a solver and any children (Windows: taskkill /T), then reap it briefly."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=30)


def _first_existing(stem: Path, suffixes: tuple[str, ...]) -> Path | None:
    for s in suffixes:
        p = stem.with_suffix(s)
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------- CalculiX
@dataclass(frozen=True)
class CcxResult:
    deck: Path
    returncode: int
    normal_termination: bool
    dat: Path | None
    errors: tuple[str, ...] = ()

    def raise_on_failure(self) -> CcxResult:
        if not self.normal_termination or self.errors:
            detail = "; ".join(self.errors[:5]) or f"return code {self.returncode:#x}"
            raise SolverError(f"{self.deck.name}: CalculiX failed ({detail})")
        return self

    def _dat_lines(self) -> list[str]:
        if self.dat is None:
            raise SolverError(f"{self.deck.name}: no .dat output")
        return self.dat.read_text(errors="replace").splitlines()

    def reaction_totals(self) -> list[tuple[float, float, float]]:
        """Total root reaction force (RF) of every static step, in step order."""
        totals: list[tuple[float, float, float]] = []
        lines = self._dat_lines()
        for i, line in enumerate(lines):
            if "total force" in line.lower():
                for nxt in lines[i + 1:i + 4]:
                    parts = nxt.split()
                    if len(parts) == 3:
                        totals.append((float(parts[0]), float(parts[1]), float(parts[2])))
                        break
        return totals

    def total_mass(self) -> float:
        """Total element mass from ``*EL PRINT ... EMAS`` (TOTALS=ONLY)."""
        lines = self._dat_lines()
        for i, line in enumerate(lines):
            if "total mass" in line.lower():
                for nxt in lines[i + 1:i + 4]:
                    parts = nxt.split()
                    if parts:
                        return float(parts[0])
        raise SolverError(f"{self.deck.name}: no total mass in the .dat output")

    def displacements(self) -> list[dict[int, tuple[float, float, float]]]:
        """Printed nodal displacements per printed block (each static step, then each mode
        of a frequency step): {node id: (u1, u2, u3)}."""
        steps: list[dict[int, tuple[float, float, float]]] = []
        current: dict[int, tuple[float, float, float]] | None = None
        for line in self._dat_lines():
            if "displacements (vx,vy,vz)" in line.lower():
                current = {}
                steps.append(current)
                continue
            if current is not None:
                parts = line.split()
                if len(parts) == 4 and parts[0].isdigit():
                    current[int(parts[0])] = (float(parts[1]), float(parts[2]), float(parts[3]))
                elif current and not line.strip():
                    current = None
        return steps

    def buckling_factors(self) -> list[float]:
        """Buckling factors of a *BUCKLE step (multiples of the step's loads)."""
        out: list[float] = []
        in_table = False
        for line in self._dat_lines():
            if "B U C K L I N G   F A C T O R   O U T P U T" in line:
                in_table, out = True, []
                continue
            if in_table:
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit():
                    out.append(float(parts[1]))
                elif out and parts and not parts[0].isdigit():
                    in_table = False
        return out

    def eigenfrequencies(self) -> list[float]:
        """Frequencies [Hz] from the eigenvalue output table (column CYCLES/TIME)."""
        freqs: list[float] = []
        in_table = False
        for line in self._dat_lines():
            if "E I G E N V A L U E   O U T P U T" in line:
                in_table, freqs = True, []
                continue
            if in_table:
                parts = line.split()
                if len(parts) == 5 and parts[0].isdigit():
                    freqs.append(float(parts[3]))
                elif freqs and "P A R T I C I P" in line:
                    break
        return freqs


class CcxRunner:
    """CalculiX ``ccx`` from a conda environment (``tools/calculix`` or ``CCX_PATH``)."""

    def __init__(self, executable: str | Path | None = None, threads: int = 4) -> None:
        self.executable = Path(executable) if executable else _find(
            "CCX_PATH", _REPO_TOOLS / "calculix" / "Library" / "bin" / "ccx.exe", ("ccx",))
        self.threads = threads

    @property
    def available(self) -> bool:
        return self.executable is not None and self.executable.exists()

    def _env(self) -> dict[str, str]:
        assert self.executable is not None
        env = dict(os.environ, OMP_NUM_THREADS=str(self.threads),
                   CCX_NPROC_EQUATION_SOLVER=str(self.threads))
        lib = self.executable.parents[1]  # <env>/Library: activation adds these to PATH
        env["PATH"] = os.pathsep.join([str(lib / "bin"), str(lib / "mingw-w64" / "bin"),
                                       str(lib / "usr" / "bin"), env.get("PATH", "")])
        return env

    def run(self, deck: Path, timeout: float = 7200.0) -> CcxResult:
        if not self.available:
            raise SolverError("CalculiX executable not found (set CCX_PATH)")
        deck = Path(deck)
        try:
            proc = subprocess.run([str(self.executable), "-i", deck.stem], cwd=deck.parent,
                                  capture_output=True, text=True, timeout=timeout,
                                  env=self._env(), check=False)
        except subprocess.TimeoutExpired as exc:
            raise SolverError(f"CalculiX timed out after {timeout} s") from exc
        errors = tuple(_messages(proc.stdout + proc.stderr, r"\*ERROR"))
        dat = deck.with_suffix(".dat")
        normal = "Job finished" in proc.stdout
        return CcxResult(deck, proc.returncode, normal, dat if dat.exists() else None, errors)


# ----------------------------------------------------------------------------- Abaqus
#: Abaqus Python: every frame's nodal displacement U of the last step as .npy files
#: (labels, U per mode), so mode shapes are read without the Abaqus libraries
_ABQ_MODES = """\
import sys
import numpy as np
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
step = odb.steps.values()[-1]
out = sys.argv[2]
for k in range(1, len(step.frames)):
    vals = step.frames[k].fieldOutputs["U"].values
    lab = np.array([v.nodeLabel for v in vals], dtype=np.int64)
    u = np.array([v.data for v in vals], dtype=np.float64)
    np.save("%s_labels.npy" % out, lab)
    np.save("%s_mode%03d.npy" % (out, k), u)
odb.close()
"""


@dataclass(frozen=True)
class AbaqusResult:
    deck: Path
    returncode: int
    completed: bool
    dat: Path | None
    errors: tuple[str, ...] = ()
    runner: AbaqusRunner | None = None

    def raise_on_failure(self) -> AbaqusResult:
        if not self.completed or self.errors:
            detail = "; ".join(self.errors[:5]) or f"return code {self.returncode}"
            raise SolverError(f"{self.deck.name}: Abaqus failed ({detail})")
        return self

    def _eigen_rows(self, ncol: int) -> list[list[float]]:
        if self.dat is None:
            raise SolverError(f"{self.deck.name}: no .dat output")
        rows: list[list[float]] = []
        in_table = False
        for line in self.dat.read_text(errors="replace").splitlines():
            if "E I G E N V A L U E    O U T P U T" in line:
                in_table, rows = True, []
                continue
            if in_table:
                parts = line.split()
                if len(parts) >= ncol and parts[0].isdigit():
                    try:
                        rows.append([float(v) for v in parts[:ncol]])
                    except ValueError:
                        continue
                elif rows and parts and not parts[0].isdigit():
                    in_table = False
        return rows

    def buckling_factors(self) -> list[float]:
        """Eigenvalues of a *BUCKLE step: multiples of the step's ("live") loads."""
        return [r[1] for r in self._eigen_rows(2)]

    def eigenfrequencies(self) -> list[float]:
        """Frequencies [Hz] of a *FREQUENCY step (column CYCLES/TIME)."""
        return [r[3] for r in self._eigen_rows(4)]

    def mode_shapes(self) -> tuple[list[int], list[list[tuple[float, float, float]]]]:
        """Node labels and U of every mode of the last step, read from the ODB."""
        if self.runner is None:
            raise SolverError("mode shapes need the runner that produced the result")
        import numpy as np

        odb = self.deck.with_suffix(".odb")
        stem = self.deck.parent / f"{self.deck.stem}_U"
        script = self.deck.parent / "_tidalshell_modes.py"
        script.write_text(_ABQ_MODES, encoding="ascii")
        self.runner.call(["python", script.name, odb.name, stem.name], self.deck.parent, 3600.0)
        labels = np.load(f"{stem}_labels.npy").tolist()
        shapes = []
        for f in sorted(self.deck.parent.glob(f"{stem.name}_mode*.npy")):
            shapes.append([tuple(row) for row in np.load(f).tolist()])
        return labels, shapes


class AbaqusRunner:
    """Abaqus/Standard (``ABAQUS_CMD``, else ``abaqus`` on PATH or C:/SIMULIA/Commands).
    A licensed commercial solver: optional, used where the open solvers cannot run the
    problem (composite-shell buckling beyond CalculiX's SPOOLES limit)."""

    def __init__(self, executable: str | Path | None = None, cpus: int = 8,
                 memory: str = "70%") -> None:
        self.executable = Path(executable) if executable else _find(
            "ABAQUS_CMD", Path("C:/SIMULIA/Commands/abaqus.bat"), ("abaqus",))
        self.cpus = cpus
        self.memory = memory

    @property
    def available(self) -> bool:
        return self.executable is not None and self.executable.exists()

    def call(self, args: list[str], cwd: Path, timeout: float) -> int:
        """Run ``abaqus <args>`` in ``cwd``; output to <cwd>/abaqus_call.log."""
        if not self.available:
            raise SolverError("Abaqus not found (set ABAQUS_CMD)")
        assert self.executable is not None
        cmd = (["cmd", "/c", str(self.executable), *args] if os.name == "nt"
               else [str(self.executable), *args])
        with (cwd / "abaqus_call.log").open("wb") as log:
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                _kill_tree(proc)
                raise SolverError(f"Abaqus timed out after {timeout} s") from exc
        return proc.returncode

    def run(self, deck: Path, timeout: float = 6 * 3600.0) -> AbaqusResult:
        deck = Path(deck)
        code = self.call([f"job={deck.stem}", "interactive", f"cpus={self.cpus}",
                          f"memory={self.memory}", "ask_delete=OFF"], deck.parent, timeout)
        msg = deck.with_suffix(".msg")
        sta = deck.with_suffix(".sta")
        dat = deck.with_suffix(".dat")
        found: list[str] = []
        for f in (msg, dat):  # input-processor errors are written to the .dat only
            if f.exists():
                text = f.read_text(errors="replace")
                found += [m.strip() for m in re.findall(r"\*\*\*ERROR:([^\n]*)", text)]
        errors = tuple(dict.fromkeys(found))
        completed = sta.exists() and "COMPLETED SUCCESSFULLY" in sta.read_text(errors="replace")
        return AbaqusResult(deck, code, completed, dat if dat.exists() else None, errors, self)
