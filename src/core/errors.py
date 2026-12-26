"""Package-specific exceptions."""


class TidalShellError(Exception):
    """Base class for all package errors."""


class ParameterError(TidalShellError):
    """Invalid or inconsistent model parameters."""
