"""Compare stored beams with a stored shell; nothing is solved. From the repository root::

    python -m benchmarks.beam_vs_shell.whole_blade.compare SHELL.npz BEAM.npz [BEAM.npz ...]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import checks
from .blade import CASES, RESPONSE

#: Span fractions the deflections are compared at. Nearer the root a blade hardly deflects, and the
#: distortion of its own section moves the fitted rigid motion as much as the deflection does.
SPANS = (0.2, 0.3, 0.5, 0.95)
#: Two modes with a lower assurance criterion than this are not taken for the same mode.
SAME_MODE = 0.5


def load(path: str | Path) -> dict[str, Any]:
    with np.load(path) as data:
        out: dict[str, Any] = {k: data[k] for k in data.files}
    out["settings"] = json.loads(str(out["settings"]))
    return out


def deflection_ratios(shell: Mapping[str, Any], beam: Mapping[str, Any], case: str,
                      spans: Sequence[float] = SPANS, unknown: bool = False) -> np.ndarray:
    """Beam over shell in the case's own direction at each span fraction.

    A twist is the section's mean turn (``turn_<case>`` of a beam, the fitted rigid motion of a
    shell); ``unknown`` takes the beam's twist unknown instead, which leaves out what its section
    modes turn the walls by.
    """
    at, k = np.asarray(spans) * beam["z"][-1], RESPONSE[case]

    def sample(model: Mapping[str, Any]) -> np.ndarray:
        values = model[f"motion_{case}"][:, k]
        if k == 5 and not unknown and f"turn_{case}" in model:  # not in beams before 2026-12-27
            values = model[f"turn_{case}"]
        return np.interp(at, model["z"], values)

    return sample(beam) / sample(shell)


def mode_pairs(shell: Mapping[str, Any], beam: Mapping[str, Any]) -> list[tuple[int, int, float]]:
    """``(shell mode, beam mode, MAC)`` of the modes with the same shape, by shell mode.

    The modal assurance criterion (MAC) of the reference axis's translations, weighted by
    length; each beam mode is used once, best matches first.
    """
    z = beam["z"]
    weight = np.gradient(z)[:, None]

    def shapes(model: Mapping[str, Any]) -> list[np.ndarray]:
        names = sorted(k for k in model if k.startswith("motion_mode_"))
        return [np.stack([np.interp(z, model["z"], model[n][:, i]) for i in range(3)], 1)
                for n in names]

    def mac(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(weight * a * b) ** 2
                     / (np.sum(weight * a * a) * np.sum(weight * b * b)))

    table = np.array([[mac(a, b) for b in shapes(beam)] for a in shapes(shell)])
    pairs = []
    while table.size and table.max() >= SAME_MODE:
        i, j = np.unravel_index(int(table.argmax()), table.shape)
        pairs.append((int(i), int(j), float(table[i, j])))
        table[i, :] = table[:, j] = 0.0
    return sorted(pairs)


def _mass_centre(result: Mapping[str, Any]) -> float:
    """Distance of the centre of mass from the root along the span."""
    return float(result["mass_centre_z"] - result["z"][0])


def label(beam: Mapping[str, Any]) -> str:
    on = [name for name in ("junctions", "distortion") if beam["settings"][name]]
    return "+".join(on) or "plain"


def report(shell_path: str | Path, beam_paths: Sequence[str | Path]) -> str:
    """The comparison as text: mass, deflections along the span and frequencies."""
    shell, beams = load(shell_path), [load(p) for p in beam_paths]
    for b, path in zip(beams, beam_paths, strict=True):
        if b["settings"]["windio_sha256"] != shell["settings"]["windio_sha256"]:
            raise ValueError(f"{path} is a beam of another blade file than {shell_path}")
        checks.require_same(checks.recorded(shell), checks.recorded(b))
    order = shell["settings"].get("element_order", 1)  # not in results before 2026-12-27
    options = "".join(f", {text}" for key, text in (
        ("curved_edges", "curved edges"), ("nodes", "nodes on the laminates' mid-planes"),
        ("shear_factor", "each laminate's own shear factor")) if key in shell["settings"])
    kind = "quadratic" if order == 2 else "linear"
    lines = [f"  against the shell with {kind} elements{options}",
             f"  mass, kg: shell {float(shell['mass']):.0f}" + "".join(
                 f", {label(b)} {float(b['mass']):.0f}" for b in beams)]
    if all("mass_centre_z" in r for r in (shell, *beams)):  # not in results before 2026-12-27
        lines.append(
            f"  centre of mass from the root, m: shell {_mass_centre(shell):.3f}"
            + "".join(f", {label(b)} {_mass_centre(b):.3f}" for b in beams))
    lines.append("  deflection (mZ: twist), beam over shell, at "
                 + ", ".join(f"{100 * s:g} %" for s in SPANS) + " of the span")
    for b in beams:
        for case in CASES:
            ratios = " ".join(f"{r:6.3f}" for r in deflection_ratios(shell, b, case))
            lines.append(f"    {label(b):22s} {case}  {ratios}")
            if RESPONSE[case] == 5 and b["settings"]["distortion"] and f"turn_{case}" in b:
                ratios = " ".join(
                    f"{r:6.3f}" for r in deflection_ratios(shell, b, case, unknown=True))
                lines.append(f"    {'  its twist unknown':22s} {case}  {ratios}")
    lines.append("  frequency, Hz: shell, then each beam's mode of the same shape (over shell)")
    pairs = [{i: j for i, j, _ in mode_pairs(shell, b)} for b in beams]
    lines.append(" " * 14 + "shell" + "".join(f"  {label(b):>22s}" for b in beams))
    for i, f in enumerate(shell["frequencies_hz"]):
        cells = ""
        for b, same in zip(beams, pairs, strict=True):
            j = same.get(i)
            g = None if j is None else float(b["frequencies_hz"][j])
            cells += "  " + ("-" if g is None else f"{g:.4f} ({g / f:.3f})").rjust(22)
        lines.append(f"    {i + 1:3d}  {f:10.4f}{cells}")
    # a beam mode with no shell mode of its shape is a finding, not a row to leave out
    for b, same in zip(beams, pairs, strict=True):
        alone = [f"{float(g):.4f}" for j, g in enumerate(b["frequencies_hz"])
                 if j not in same.values()]
        lines.append(f"  {label(b)}: modes with no shell mode of the same shape, Hz: "
                     + (", ".join(alone) or "none"))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.beam_vs_shell.whole_blade.compare",
                                 description=(__doc__ or "").splitlines()[0])
    ap.add_argument("shell", help="shell_<id>.npz of a blade")
    ap.add_argument("beam", nargs="+", help="beam_<options>_<id>.npz of the same blade")
    args = ap.parse_args(argv)
    print(report(args.shell, args.beam))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
