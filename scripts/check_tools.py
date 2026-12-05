"""Report which external tools and Python packages this machine has (see docs/setup.md).

    python scripts/check_tools.py

Exit code 0 when everything needed for the core pipeline is present; optional tools are
reported but do not fail the check.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def _exe(env: str, bundled: Path, names: tuple[str, ...] = ()) -> Path | None:
    if os.environ.get(env):
        p = Path(os.environ[env])
        return p if p.exists() else None
    if bundled.exists():
        return bundled
    for n in names:
        w = shutil.which(n)
        if w:
            return Path(w)
    return None


def _first(*paths: Path) -> Path | None:
    """The first of `paths` that exists (an archive or its unpacked folder)."""
    return next((p for p in paths if p.exists()), None)


def main() -> int:
    rows: list[tuple[str, bool, bool, str]] = []  # name, required, found, where/note

    def tool(name: str, required: bool, path: Path | None, note: str = "") -> None:
        rows.append((name, required, path is not None, str(path) if path else note))

    tool("XFOIL 6.99", True, _exe("XFOIL_PATH", TOOLS / "xfoil" / "xfoil.exe", ("xfoil",)),
         "XFOIL_PATH or tools/xfoil/xfoil.exe")
    tool("MYSTRAN 19", True, _exe("MYSTRAN_PATH", TOOLS / "mystran" / "mystran.exe",
                                  ("mystran",)), "MYSTRAN_PATH or tools/mystran/mystran.exe")
    tool("CalculiX 2.23", True,
         _exe("CCX_PATH", TOOLS / "calculix" / "Library" / "bin" / "ccx.exe", ("ccx",)),
         "CCX_PATH or tools/calculix (conda-forge env)")
    tool("OpenFAST v5.0.0", False,
         _exe("TIDALSHELL_OPENFAST", TOOLS / "openfast" / "OpenFAST.exe"),
         "TIDALSHELL_OPENFAST or tools/openfast/OpenFAST.exe")
    tool("TurbSim", False, _exe("TIDALSHELL_TURBSIM", TOOLS / "openfast" / "TurbSim.exe"),
         "TIDALSHELL_TURBSIM or tools/openfast/TurbSim.exe")
    deck = TOOLS / "r-test" / "glue-codes" / "openfast" / "5MW_Land_DLL_WTurb"
    tool("OpenFAST 5 MW deck (r-test v5.0.0)", False, deck if deck.exists() else None,
         "tools/r-test sparse clone")
    dll = TOOLS / "r-test" / "glue-codes" / "openfast" / "5MW_Baseline" / "ServoData" / "DISCON.dll"
    tool("5 MW controller DISCON.dll", False, dll if dll.exists() else None,
         "copy tools/openfast/DISCON.dll into 5MW_Baseline/ServoData/")
    tool("Abaqus/Standard (licensed; buckling)", False,
         _exe("ABAQUS_CMD", Path("C:/SIMULIA/Commands/abaqus.bat"), ("abaqus",)),
         "ABAQUS_CMD or C:/SIMULIA/Commands/abaqus.bat")
    venv = TOOLS / "wisdem-venv" / "Scripts" / "python.exe"
    tool("WISDEM 4.2.8 venv", False, venv if venv.exists() else None, "tools/wisdem-venv")
    becas = _first(TOOLS / "BECAS-BECASv3.3.zip", TOOLS / "becas")
    tool("BECAS 3.3 (licensed, never in git)", False, becas,
         "copy the licensed archive (or unpacked tools/becas/) by hand")
    matlab = shutil.which("matlab")
    tool("MATLAB (for BECAS)", False, Path(matlab) if matlab else None, "not on PATH")
    precomp = _first(TOOLS / "precomp_v10003-zip.zip", TOOLS / "precomp")
    tool("PreComp 1.00.03", False, precomp, "tools/precomp_v10003-zip.zip or tools/precomp/")

    for mod, required in (("numpy", True), ("scipy", True), ("numba", True), ("gmsh", True),
                          ("bem", True), ("rotor_dynamics", True),
                          ("pyNastran", True), ("matplotlib", True), ("yaml", True),
                          ("pytest", False), ("ruff", False), ("mypy", False)):
        try:
            m = importlib.import_module(mod)
            rows.append((f"python: {mod}", required, True, str(getattr(m, "__version__", ""))))
        except ImportError:
            rows.append((f"python: {mod}", required, False,
                         "pip install -e .[validation,windio,dev]"))

    try:
        import shell_fem
        rows.append(("python: shell_fem (production solver)", False, True,
                     str(getattr(shell_fem, "__version__", ""))))
    except ImportError:
        rows.append(("python: shell_fem (production solver)", False, False,
                     "pip install -e the shell-fem checkout; see docs/setup.md"))

    try:  # the geometry kernel (external/ submodule) and the GEOS library it loads
        from tidalshell.geometry import geos_ready, kernel_version

        version = kernel_version()
        geos_ready()
        rows.append(("implicit-geometry-kernel + GEOS", True, True, version))
    except (ImportError, OSError) as exc:
        rows.append(("implicit-geometry-kernel + GEOS", True, False,
                     f"{exc}; see docs/setup.md section 2"))

    width = max(len(r[0]) for r in rows)
    missing_required = False
    for name, required, found, where in rows:
        mark = "ok " if found else ("MISSING" if required else "-- ")
        missing_required |= required and not found
        print(f"  {mark:7s} {name:{width}s}  {where}")
    print(f"python {sys.version.split()[0]}; repo {ROOT}")
    print("core pipeline ready" if not missing_required else "required tools missing")
    return 1 if missing_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
