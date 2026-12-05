"""Package-specific exceptions."""


class TidalShellError(Exception):
    """Base class for all package errors."""


class ExtractionError(TidalShellError):
    """A mid-surface curve or surface could not be extracted from a field."""


class TopologyError(TidalShellError):
    """Stations do not share a consistent curve-network topology."""


class ParameterError(TidalShellError):
    """Invalid or inconsistent model parameters."""


class ConvergenceError(TidalShellError):
    """An iterative solver failed to converge."""
