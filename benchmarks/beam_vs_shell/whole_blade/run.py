"""Beams against a shell of whole windIO blades: one command, any blade, both beam options.

From the repository root (needs the ``suite`` extra)::

    python -m benchmarks.beam_vs_shell.whole_blade.run BLADE [BLADE ...] --out DIR \\
        [--junctions {off,on,both}] [--distortion {off,on,both}] [--shell-order {1,2,both}] \\
        [--curved-edges] [--mid-plane-nodes] [--shear-factor {5/6,laminate}]

``BLADE`` is a windIO file or a key of the blade catalogue (``PRIVATE_DATA_DIR``). ``--out``
must be outside this repository, which keeps no blade results. For each blade the command
solves a shell (``shell.py``) and the beams asked for (``beam.py``) under the same loads,
stores the raw results in ``DIR/<blade>/`` and prints the comparison:

- ``shell_<id>.npz`` and ``shell_<id>.vtu``: displacements of every node under each static case
  and in each mode, and each mesh station's rigid motion; ``shell_quadratic_<id>`` is the same
  mesh solved with quadratic elements (``--shell-order``, ``element_order`` in the settings);
  the options of ``shell_reference.py`` name the file too, and stand in the settings when on;
- ``beam_<options>_<id>.npz``: the same for the beam's nodes, with the element 6 x 6 matrices.

``<id>`` is a digest of everything the result depends on: the blade file, the settings, the commit
of each package that made it and the source of tidalshell's own part, which is this study and the
modules that read the blade (stored in the file, under ``settings``). A result that
exists is reused, so another option costs one more beam and no new shell; a new blade file,
setting or package makes a new file and leaves the old one. A package run from a checkout with
uncommitted changes is marked ``+changes``, and its results are always solved again.

Before a blade is solved, the command prints how its trailing edge is closed and, by cut, what the
outline asks for there beside the members the models have (``checks.py``). The check is stored with
each result, and the comparison refuses a shell and a beam closed in two ways.

Each file also stores the commit of tidalshell it was solved with (``tidalshell_commit``), and a
shell's its drilling factor. They are not part of ``<id>``: a commit that leaves the study's own
source alone solves nothing again.

A beam that a package refuses, or whose solve fails, is named with the reason; the rest are solved
and compared, and the command exits with 1.

``compare.py`` prints the comparison from the stored files alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..station_record import output_dir
from . import beam, checks, shell, shell_reference
from .blade import Blade
from .compare import report
from .shell_reference import SHEAR, ShellOptions

SWITCH = {"off": (False,), "on": (True,), "both": (False, True)}
SHELL_ORDERS = {"1": (1,), "2": (2,), "both": (1, 2)}
SHELL_PACKAGES = ("implicit-geometry-kernel", "laminate-constitutive-model", "plybook", "shell-fem")
BEAM_PACKAGES = ("implicit-geometry-kernel", "laminate-constitutive-model", "plybook",
                 "anisotropic-section-model", "1d-fem")
CHANGED = "+changes"


def revisions(packages: Sequence[str]) -> dict[str, str]:
    """The commit of each package, marked when its checkout has uncommitted changes."""
    from tidalshell.results.run_header import package_paths, revision_of

    paths = package_paths(Path(__file__))
    out = {}
    for name in packages:
        if name not in paths:
            raise ImportError(f"{name} is not installed (pip install -e .[suite])")
        path = paths[name]
        sha = revision_of(path) or "unknown"
        out[name] = sha + (CHANGED if sha == "unknown" or _changed(path) else "")
    return out


def source_digest(model: str) -> str:
    """A digest of tidalshell's own code behind a result of ``model`` (``"shell"`` or ``"beam"``):
    the modules that turn a windIO file into a blade with its layers, and that model of this
    study, so that a change to the beam leaves a stored shell as it is. The packages' code is in
    ``revisions``."""
    import tidalshell.geometry
    import tidalshell.io

    here = Path(__file__).parent
    own = ("blade", "shell", "shell_reference") if model == "shell" else ("blade", model)
    files = [here / f"{name}.py" for name in own]
    for package in (tidalshell.geometry, tidalshell.io):
        files += sorted(Path(str(package.__file__)).parent.glob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        source = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.name.encode() + b"\0" + source + b"\0")
    return digest.hexdigest()


def tidalshell_commit() -> str:
    """The commit of the checkout this study runs from, marked when it has uncommitted changes."""
    from tidalshell.results.run_header import revision_of

    root = Path(__file__).resolve().parents[3]
    sha = revision_of(root) or "unknown"
    return sha + (CHANGED if sha == "unknown" or _changed(root / "pyproject.toml") else "")


def _changed(path: Path) -> bool:
    if "site-packages" in path.resolve().parts:
        return False
    done = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "."],
                          cwd=path.resolve().parent, capture_output=True, text=True, check=False)
    return bool(done.stdout.strip())


def stored(folder: Path, stem: str, settings: Mapping[str, Any],
           solve: Callable[[Path], dict[str, np.ndarray]], fresh: bool = False) -> Path:
    """The result file of ``settings``, solved by ``solve(path)`` unless it is there already."""
    text = json.dumps(settings, sort_keys=True)
    path = folder / f"{stem}_{hashlib.sha256(text.encode()).hexdigest()[:10]}.npz"
    if path.is_file() and not fresh and CHANGED not in text:
        print(f"  {path.name}: stored already", flush=True)
        return path
    start = time.time()
    results = solve(path)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, settings=np.array(text),
                        tidalshell_commit=np.array(tidalshell_commit()), **results)
    partial.replace(path)
    print(f"  {path.name}: solved in {time.time() - start:.0f} s", flush=True)
    return path


def run_blade(blade: Blade, out: Path, options: Sequence[beam.BeamOptions],
              element_size: float = 1.0, modes: int = 10, fresh: bool = False,
              shells: Sequence[ShellOptions] = (ShellOptions(),),
              ) -> tuple[list[Path], list[Path], list[str]]:
    """Solve what ``out`` lacks for ``blade``: one file per shell in ``shells``, one file per beam,
    and the labels of the beams that a package refused."""
    folder = output_dir(out / blade.name)
    common = {"blade": blade.name, "windio_sha256": blade.digest,
              "modes": modes,
              # the BLAS kernels numpy was told to use: results differ in the last digits only
              "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE", "")}

    built: list[shell.ShellModel] = []  # one mesh serves every shell
    checked: list[dict[str, np.ndarray]] = []  # one check serves every model solved here

    def check() -> dict[str, np.ndarray]:
        if not checked:
            checked.append(checks.record(blade, built[0].shell if built else None))
            print(checks.text(checked[0]), flush=True)
        return checked[0]

    def solve_shell(path: Path, option: ShellOptions) -> dict[str, np.ndarray]:
        if not built:
            built.append(shell.build(blade, element_size))
        trailing_edge = check()
        model = shell_reference.refine(built[0], blade, option)
        results = {**shell.solve(model, modes, option.order), **trailing_edge}
        left = {name: results[name] for name in shell_reference.COUNTS if name in results}
        if left:
            print("  " + ", ".join(f"{name} {value:g}" for name, value in left.items()), flush=True)
        shell.write_vtu(model, results, path.with_suffix(".vtu"))
        return results

    made = [stored(folder, option.label,
                   {**common, "source": source_digest("shell"), "model": "shell",
                    "element_size": element_size, **option.record(),
                    "packages": revisions(SHELL_PACKAGES)},
                   lambda path, option=option: solve_shell(path, option), fresh)
            for option in shells]
    packages = revisions(BEAM_PACKAGES)
    beams, refused = [], []
    for o in options:
        settings = {**common, "source": source_digest("beam"), "model": "beam", **o.record(),
                    "packages": packages}
        try:
            beams.append(stored(folder, f"beam_{o.label}", settings,
                                lambda _path, o=o: {**check(), **beam.solve(blade, o, modes)},
                                fresh))
        except (NotImplementedError, ValueError, RuntimeError) as error:
            print(f"  beam {o.label}: not solved, {error}", flush=True)
            refused.append(o.label)
    return made, beams, refused


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.beam_vs_shell.whole_blade.run",
                                 description=(__doc__ or "").splitlines()[0])
    ap.add_argument("blade", nargs="+", help="windIO file, or key of the blade catalogue")
    ap.add_argument("--out", required=True, help="results directory, outside the repository")
    ap.add_argument("--junctions", choices=SWITCH, default="off",
                    help="walls end at the faces of the walls they meet, so overlaps count once")
    ap.add_argument("--distortion", choices=SWITCH, default="off",
                    help="the beam's sections distort where the blade changes shape")
    ap.add_argument("--elements", type=int, default=40, help="beam elements (default 40)")
    ap.add_argument("--element-size", type=float, default=1.0,
                    help="shell element size along the span, m (default 1)")
    ap.add_argument("--shell-order", choices=SHELL_ORDERS, default="1",
                    help="shell elements: linear (1, default), quadratic on the same mesh (2)")
    ap.add_argument("--curved-edges", action="store_true",
                    help="shell: mid-side nodes on the blade's surface (needs --shell-order 2)")
    ap.add_argument("--mid-plane-nodes", action="store_true",
                    help="shell: the skin's nodes on its laminates' mid-planes, not its outer face")
    ap.add_argument("--shear-factor", choices=SHEAR, default=SHEAR[0],
                    help="shell: transverse shear correction, 5/6 (default) or each laminate's own")
    ap.add_argument("--modes", type=int, default=10, help="modes of each model (default 10)")
    ap.add_argument("--fresh", action="store_true", help="solve again what is stored already")
    args = ap.parse_args(argv)
    if args.curved_edges and args.shell_order != "2":
        ap.error("--curved-edges needs --shell-order 2")
    out = output_dir(args.out)
    shells = [ShellOptions(order, args.curved_edges, args.mid_plane_nodes, args.shear_factor)
              for order in SHELL_ORDERS[args.shell_order]]
    options = [beam.BeamOptions(j, d, args.elements)
               for d in SWITCH[args.distortion] for j in SWITCH[args.junctions]]
    blades = [Blade.find(name) for name in args.blade]
    failed = False
    for blade in blades:
        print(blade.name, flush=True)
        made, beams, refused = run_blade(blade, out, options, args.element_size, args.modes,
                                         args.fresh, shells)
        for path in made:
            print(report(path, beams), flush=True)
        failed |= bool(refused)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
