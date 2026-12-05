"""Performance report from collected stage reports.

The report sits beside the analysis reports. It prints the collected tree:
package, stage, depth, wall-clock seconds, CPU seconds, measures, and the
error text when a stage failed. Nested spans stay in the tree. Seconds are
the same unit as ``MatrixRun.timings``. This module does not time a stage
and does not fold a nested span into its parent.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..stage_log import RunHeader, StageReport


def write_performance_report(
    reports: Sequence[StageReport],
    path: str | Path,
    header: RunHeader | None = None,
) -> None:
    """Write ``reports`` to ``path``.

    Each row is one finished stage, including a nested one. ``header``, when
    given, is the run record: Python version, CPU count, and a git SHA for
    each checkout that has one. An absent value is left out. The writer reads
    the record it is given. It does not time anything.
    """
    lines = [
        "# Performance",
        "",
        "Wall-clock and CPU seconds for each finished stage, including nested spans. "
        "The unit is seconds, the same unit as the run timings.",
        "",
    ]
    lines.extend(_header_lines(header))
    lines.extend([
        "| Stage | Package | Depth | Seconds | CPU seconds | Measures | Error |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for item in reports:
        error = "" if item.error is None else " ".join(item.error.split()).replace("|", "/")
        indent = "  " * max(item.depth, 0)
        lines.append(
            f"| {indent}{item.stage} | {item.package} | {item.depth} | "
            f"{item.seconds:.6f} | {item.cpu_seconds:.6f} | {_measures(item)} | {error} |"
        )
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _measures(item: StageReport) -> str:
    parts: list[str] = []
    for key in sorted(item.measures):
        value = item.measures[key]
        rendered = f"{value:.6g}" if isinstance(value, float) else str(value)
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)


def _header_lines(header: RunHeader | None) -> list[str]:
    if header is None:
        return []
    rows: list[tuple[str, str]] = []
    if header.python:
        rows.append(("python", header.python))
    if header.cpu_count is not None:
        rows.append(("cpu_count", str(header.cpu_count)))
    for name in sorted(header.revisions):
        rows.append((name, header.revisions[name]))
    if not rows:
        return []
    lines = ["## Run", "", "| Item | Value |", "| --- | --- |"]
    lines.extend(f"| {key} | {value} |" for key, value in rows)
    lines.append("")
    return lines
