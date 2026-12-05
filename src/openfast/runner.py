"""Running ``OpenFAST.exe`` on a deck."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..io.openfast import FastOutput, read_output

DEFAULT_EXE = Path(__file__).resolve().parents[2] / "tools" / "openfast" / "OpenFAST.exe"


class OpenFastError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenFastRunner:
    exe: Path = Path(os.environ.get("TIDALSHELL_OPENFAST", str(DEFAULT_EXE)))

    @property
    def available(self) -> bool:
        return self.exe.exists()

    def run(self, fst: str | Path, timeout: float = 7200.0) -> FastOutput:
        fst = Path(fst).resolve()
        log = fst.with_suffix(".log")
        with log.open("w", encoding="latin-1") as fh:
            proc = subprocess.run([str(self.exe), fst.name], cwd=fst.parent, stdout=fh,
                                  stderr=subprocess.STDOUT, timeout=timeout, check=False)
        text = log.read_text(encoding="latin-1")
        if proc.returncode != 0 or "terminated normally" not in text:
            tail = "\n".join(text.splitlines()[-15:])
            raise OpenFastError(f"{fst.name}: OpenFAST failed (exit {proc.returncode}):\n{tail}")
        for suffix in (".outb", ".out"):
            out = fst.with_suffix(suffix)
            if out.exists():
                return read_output(out)
        raise OpenFastError(f"{fst.name}: no output file")
