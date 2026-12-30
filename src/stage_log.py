"""Moved to :mod:`tidalshell.core.stage_log`.

This path stays for the scripts and saved files that name it.
"""

from .core import (
    LOGGER_NAME,
    STAGE,
    RunHeader,
    StageCollector,
    StagePrinter,
    StageReport,
    StageSlot,
    collecting,
    echoing,
    fold_reports,
    report_stage,
    run_header,
    stage,
)

__all__ = [
    "LOGGER_NAME",
    "STAGE",
    "RunHeader",
    "StageCollector",
    "StagePrinter",
    "StageReport",
    "StageSlot",
    "collecting",
    "echoing",
    "fold_reports",
    "report_stage",
    "run_header",
    "stage",
]
