"""Corpus scientific core.

This package holds the measurement logic that must be testable without
Electron, without a display, and without any machine-learning dependency:

- :mod:`corpus.calibration` -- scale-bar detection and nm/pixel resolution
- :mod:`corpus.segmentation` -- binarisation, watershed separation, backends
- :mod:`corpus.measurement` -- contour geometry and per-particle records
- :mod:`corpus.metrology` -- core-shell derivations and distribution summaries
- :mod:`corpus.review` -- confidence scoring, review status, overlays
- :mod:`corpus.io` -- image reading and legacy export files
- :mod:`corpus.validation` -- Corpus vs. reference agreement metrics
- :mod:`corpus.pipeline` -- the whole measurement of one image, shared by every interface

On top of it, for scripts and AI assistants:

- :mod:`corpus.api` -- typed functions; start here to use Corpus from Python
- :mod:`corpus.cli` -- the ``corpus`` command
- :mod:`corpus.mcp` -- the MCP server
- :mod:`corpus.models` -- official models: licence, download and verification

``measurement_modes.py`` at the repository root remains the CLI contract used
by the Electron main process and re-exports these names for compatibility.
"""

from corpus.errors import (
    CalibrationError,
    CorpusError,
    ImageReadError,
    ValidationInputError,
)

__all__ = [
    "CorpusError",
    "CalibrationError",
    "ImageReadError",
    "ValidationInputError",
    "__version__",
]

__version__ = "1.3.0"
