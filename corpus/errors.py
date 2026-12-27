"""Exception types for the Corpus scientific core.

Library code raises these instead of printing JSON and calling ``SystemExit``,
so the same functions can be used from the Electron CLI entry point, from
``pytest``, and from batch validation scripts.
"""


class CorpusError(Exception):
    """Base class for every recoverable Corpus error.

    ``code`` is stable and meant for programs. ``hint`` says what to do next and
    ``details`` carries JSON-ready data, such as the scale bar candidates.
    """

    code = "corpus_error"

    def __init__(self, message="", *, hint="", details=None):
        super().__init__(message)
        self.hint = hint
        self.details = details or {}

    def to_dict(self):
        """The error as the command line and the MCP server report it."""
        error = {"code": self.code, "message": str(self)}
        if self.hint:
            error["hint"] = self.hint
        if self.details:
            error["details"] = self.details
        return error


class ParameterError(CorpusError):
    """Raised when an analysis option is missing, malformed or contradictory."""

    code = "invalid_parameter"


class CalibrationError(CorpusError):
    """Raised when a pixel-to-nanometre scale cannot be established."""

    code = "calibration_error"


class CalibrationRequiredError(CalibrationError):
    """Raised when only a person can supply the missing physical scale."""

    code = "calibration_required"


class ImageReadError(CorpusError):
    """Raised when an image cannot be decoded by OpenCV or Pillow."""

    code = "image_unreadable"


class LimitExceededError(CorpusError):
    """Raised when a file or a request is larger than the configured limits."""

    code = "limit_exceeded"


class AccessDeniedError(CorpusError):
    """Raised when a path is outside the folders a server may use."""

    code = "access_denied"


class ModelError(CorpusError):
    """Raised when model weights are unknown, missing, altered or incompatible."""

    code = "model_unavailable"


class RunError(CorpusError):
    """Raised when a stored run does not exist or cannot be read."""

    code = "run_unavailable"


class ExportError(CorpusError):
    """Raised when a result cannot be written in the requested format."""

    code = "export_failed"


class AnalysisCancelledError(CorpusError):
    """Raised when the caller asked to stop."""

    code = "cancelled"


class ValidationInputError(CorpusError):
    """Raised when a reference/Corpus validation table is malformed."""

    code = "invalid_reference"
