"""Typed options of an analysis, checked before any image is processed.

:class:`AnalysisOptions` is what the Python API, the ``corpus`` command and the MCP
server share. It differs from :class:`corpus.pipeline.MeasurementSettings`, which
mirrors the options of ``corpus-measure``, in two ways: every size limit says its
unit in its name, and contradictory or missing values are errors instead of being
corrected silently.
"""

import math
from dataclasses import asdict, dataclass, fields, replace

from corpus.calibration import parse_scale_line
from corpus.errors import CalibrationError, CalibrationRequiredError, ParameterError
from corpus.pipeline import LIMIT_DEFAULTS, MeasurementSettings
from corpus.segmentation import CONTRAST_STRATEGIES, DEFAULT_OPENING_FRACTION

__all__ = [
    "BACKENDS",
    "CALIBRATION_STATES",
    "MODES",
    "RESULT_SCHEMA",
    "RUN_SCHEMA",
    "SHAPE_PRESETS",
    "AnalysisOptions",
    "calibration_record",
]

#: Version of the per-image ``measurements.json`` inside a run. It holds every key that
#: ``corpus-measure`` writes, plus the ones added by the API.
RESULT_SCHEMA = "corpus.measurements/2"
#: Version of ``manifest.json`` and ``summary.json``.
RUN_SCHEMA = "corpus.run/1"

BACKENDS = ("classical", "ai", "hybrid")
SHAPE_PRESETS = ("generic", "spheres", "pellets", "decorated")
MODES = ("au", "sio2", "both")

CALIBRATION_STATES = {
    "none": "No physical scale. Sizes are in pixels.",
    "auto_detected": "Length of the bar found by Corpus. A person has to confirm it.",
    "provided": "Given explicitly by the caller, who did not say that a person checked it.",
    "verified": "Given explicitly and confirmed by a person, according to the caller.",
}

#: Pixel sizes (nm) that a micrograph can have, with a wide margin. Outside them a unit is wrong.
_NM_PER_PX_RANGE = (1e-5, 1e6)

_SCALE_HINT = (
    "Ask the researcher for the length printed next to the scale bar (nm) and, if possible, the two ends of the "
    "bar in pixels. Never guess it. To count or measure without a scale, ask for pixel units explicitly."
)


def _number(name, value, low=None, high=None, exclusive_low=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ParameterError(f"{name} must be a finite number, got {value!r}.")
    if low is not None and (value < low or (exclusive_low and value == low)):
        raise ParameterError(f"{name} must be {'greater than' if exclusive_low else 'at least'} {low}, got {value}.")
    if high is not None and value > high:
        raise ParameterError(f"{name} must be at most {high}, got {value}.")
    return value


def _range(name, value, low=0.0, high=None):
    """Check a ``(min, max)`` pair where either side may be ``None``."""
    if value is None:
        return (None, None)
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ParameterError(f"{name} must be a pair (minimum, maximum), got {value!r}.")
    first, last = value
    for side in (first, last):
        if side is not None:
            _number(name, side, low, high)
    if first is not None and last is not None and first >= last:
        raise ParameterError(f"{name}: the minimum ({first}) must be smaller than the maximum ({last}).")
    return (first, last)


def _choice(name, value, allowed):
    if value not in allowed:
        raise ParameterError(f"{name} must be one of {', '.join(map(str, allowed))}; got {value!r}.")


@dataclass(frozen=True)
class AnalysisOptions:
    """Options of one analysis.

    Calibration, one of:

    - ``scale_nm`` with ``scale_px`` or ``scale_line`` ``(x1, y1, x2, y2)``;
    - ``nm_per_px``;
    - ``scale_nm`` alone: Corpus looks for the bar and marks the result as unconfirmed;
    - ``pixel_units=True``: no calibration, sizes in pixels.

    ``calibration_confirmed`` records that a person checked an explicit calibration.
    ``core_radius_*`` and ``outer_radius_*`` are ``(minimum, maximum)`` pairs.
    """

    backend: str = "classical"
    model: str | None = None
    shape_preset: str = "generic"
    mode: str = "au"

    scale_nm: float | None = None
    scale_px: float | None = None
    scale_line: tuple | None = None
    nm_per_px: float | None = None
    calibration_confirmed: bool = False
    pixel_units: bool = False

    core_radius_nm: tuple | None = None
    outer_radius_nm: tuple | None = None
    core_radius_px: tuple | None = None
    outer_radius_px: tuple | None = None
    circularity: tuple | None = None
    elongation: tuple | None = None

    exclude_edges: bool = True
    include_holes: bool = False
    contrast_strategy: str = "dark_particles"
    gray_range: tuple | None = None
    watershed: str | bool = "auto"
    watershed_min_distance_factor: float = 0.55

    ai_confidence: float = 0.25
    mask_cleanup: bool = True
    cleanup_opening_fraction: float = DEFAULT_OPENING_FRACTION
    auto_image_size: bool = True
    device: str = ""

    numbered_overlay: bool = False

    @classmethod
    def from_dict(cls, values):
        """Build options from plain data, rejecting names that do not exist."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ParameterError(f"Unknown option: {', '.join(unknown)}.", details={"valid_options": sorted(known)})
        options = cls(**{key: tuple(value) if isinstance(value, list) else value for key, value in values.items()})
        options.validate()
        return options

    def updated(self, **changes):
        """A validated copy. A new calibration replaces the previous one instead of mixing with it."""
        if {"scale_nm", "scale_px", "scale_line", "nm_per_px"} & set(changes):
            changes = {
                "scale_nm": None, "scale_px": None, "scale_line": None, "nm_per_px": None,
                "calibration_confirmed": False, **changes,
            }
        options = replace(self, **changes)
        options.validate()
        return options

    def to_dict(self):
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @property
    def units(self):
        return "px" if self.pixel_units else "nm"

    @property
    def uses_model(self):
        return self.backend in ("ai", "hybrid")

    @property
    def has_explicit_scale(self):
        return self.nm_per_px is not None or (
            self.scale_nm is not None and (self.scale_px is not None or self.scale_line is not None)
        )

    @property
    def has_calibration(self):
        return self.pixel_units or self.nm_per_px is not None or self.scale_nm is not None

    def validate(self, *, require_calibration=False):
        """Raise :class:`ParameterError` or a calibration error for unusable options."""
        _choice("backend", self.backend, BACKENDS)
        _choice("shape_preset", self.shape_preset, SHAPE_PRESETS)
        _choice("mode", self.mode, MODES)
        _choice("contrast_strategy", self.contrast_strategy, CONTRAST_STRATEGIES)
        if self.watershed not in ("auto", True, False):
            raise ParameterError(f"watershed must be 'auto', True or False, got {self.watershed!r}.")
        for name in ("calibration_confirmed", "pixel_units", "exclude_edges", "include_holes", "mask_cleanup",
                     "auto_image_size", "numbered_overlay"):
            if not isinstance(getattr(self, name), bool):
                raise ParameterError(f"{name} must be true or false, got {getattr(self, name)!r}.")
        _number("watershed_min_distance_factor", self.watershed_min_distance_factor, 0, 1, exclusive_low=True)
        _number("ai_confidence", self.ai_confidence, 0, 1)
        _number("cleanup_opening_fraction", self.cleanup_opening_fraction, 0, 0.99)
        _range("circularity", self.circularity, 0, 1)
        _range("elongation", self.elongation, 1)
        if self.gray_range is not None:
            if self.contrast_strategy != "manual_gray_range":
                raise ParameterError("gray_range only applies with contrast_strategy='manual_gray_range'.")
            if None in _range("gray_range", self.gray_range, 0, 255):
                raise ParameterError("gray_range needs both limits.")
        elif self.contrast_strategy == "manual_gray_range":
            raise ParameterError("contrast_strategy='manual_gray_range' needs gray_range, for example (0, 120).")
        self._validate_calibration(require_calibration)
        self._validate_radii()

    def _validate_calibration(self, required):
        given = [name for name in ("scale_nm", "scale_px", "scale_line", "nm_per_px") if getattr(self, name) is not None]
        if self.pixel_units:
            if given:
                raise ParameterError(
                    f"pixel_units does not take a calibration, but {', '.join(given)} was given. Choose one of them."
                )
            if self.calibration_confirmed:
                raise ParameterError("calibration_confirmed has no meaning with pixel_units.")
            return
        if self.nm_per_px is not None:
            if len(given) > 1:
                raise ParameterError("Give either nm_per_px or the length of the scale bar, not both.")
            _number("nm_per_px", self.nm_per_px, 0, exclusive_low=True)
        if self.scale_px is not None and self.scale_line is not None:
            raise ParameterError("Give either scale_px or scale_line, not both.")
        if self.scale_nm is not None:
            _number("scale_nm", self.scale_nm, 0, exclusive_low=True)
        if self.scale_px is not None:
            _number("scale_px", self.scale_px, 0, exclusive_low=True)
        if self.scale_line is not None:
            if len(self.scale_line) != 4:
                raise ParameterError("scale_line must have four numbers: x1, y1, x2, y2.")
            for value in self.scale_line:
                _number("scale_line", value, 0)
            line_px = parse_scale_line(self._scale_line_text())["length"]
        if (self.scale_px is not None or self.scale_line is not None) and self.scale_nm is None:
            raise CalibrationRequiredError(
                "The length of the bar in pixels was given, but not the nanometres it represents (scale_nm).",
                hint=_SCALE_HINT,
            )
        if self.has_explicit_scale:
            nm_per_px = self.nm_per_px or self.scale_nm / (self.scale_px or line_px)
            low, high = _NM_PER_PX_RANGE
            if not low <= nm_per_px <= high:
                raise CalibrationError(
                    f"This scale gives {nm_per_px:.3g} nm per pixel, which no micrograph has.",
                    hint="Check the units: scale_nm is in nanometres, and scale_px and scale_line in pixels.",
                )
        if self.calibration_confirmed and not self.has_explicit_scale:
            raise CalibrationError(
                "Only an explicit calibration can be confirmed. An automatically detected bar cannot.",
                hint="Pass the confirmed length as scale_px or scale_line together with scale_nm.",
            )
        if required and not self.has_calibration:
            raise CalibrationRequiredError(
                "This image has no calibration, so sizes in nanometres cannot be reported.", hint=_SCALE_HINT
            )

    def _validate_radii(self):
        nm_limits = [name for name in ("core_radius_nm", "outer_radius_nm") if getattr(self, name) is not None]
        px_limits = [name for name in ("core_radius_px", "outer_radius_px") if getattr(self, name) is not None]
        for name in nm_limits + px_limits:
            _range(name, getattr(self, name))
        if self.pixel_units and nm_limits:
            raise ParameterError(
                f"{', '.join(nm_limits)} cannot be applied without a calibration. Use core_radius_px / outer_radius_px."
            )
        if not self.pixel_units and px_limits:
            raise ParameterError(f"{', '.join(px_limits)} only applies with pixel_units. Use the limits in nm.")
        if self.pixel_units and self.backend != "ai":
            # The default limits are nanometres: using them as pixels would be meaningless.
            for name, needed in (("core_radius_px", self.mode != "sio2"), ("outer_radius_px", self.mode != "au")):
                if needed and None in _range(name, getattr(self, name)):
                    raise ParameterError(
                        f"With pixel_units, the {self.backend} method needs {name} = (minimum, maximum) in pixels.",
                        hint="Estimate the radius of the particles on the image. The default limits are in nm.",
                    )

    def _scale_line_text(self):
        return ",".join(repr(float(value)) for value in self.scale_line)

    def unset_limits(self):
        """Names of the limits nobody chose, as :data:`corpus.pipeline.LIMIT_DEFAULTS` calls them."""
        return frozenset(name for name, value in self._limits().items() if value is None)

    def _limits(self):
        core = self.core_radius_px if self.pixel_units else self.core_radius_nm
        outer = self.outer_radius_px if self.pixel_units else self.outer_radius_nm
        pairs = {
            ("au_min_radius", "au_max_radius"): core,
            ("sio2_min_radius", "sio2_max_radius"): outer,
            ("min_circularity", "max_circularity"): self.circularity,
            ("min_elongation", "max_elongation"): self.elongation,
        }
        limits = {}
        for (low, high), value in pairs.items():
            limits[low], limits[high] = value if value is not None else (None, None)
        return limits

    def to_settings(self, model_path=""):
        """The same analysis in the vocabulary of :func:`corpus.pipeline.measure`."""
        self.validate(require_calibration=True)
        # The fingerprint hashes 5 and 5.0 differently. Given values become floats and defaults
        # stay as they are, which is what the corpus-measure options produce.
        limits = {
            name: LIMIT_DEFAULTS[name] if value is None else float(value) for name, value in self._limits().items()
        }
        low, high = (float(value) for value in self.gray_range) if self.gray_range else (0, 255)
        scale_nm, scale_px = self.scale_nm, self.scale_px
        if self.nm_per_px is not None:
            scale_nm, scale_px = self.nm_per_px, 1.0
        return MeasurementSettings(
            scale=float(scale_nm or 0.0),
            manual_scale_px=float(scale_px or 0.0),
            manual_scale_line=self._scale_line_text() if self.scale_line is not None else "",
            units=self.units,
            mode=self.mode,
            shape_preset=self.shape_preset,
            ui_mode="easy",
            contrast_strategy=self.contrast_strategy,
            manual_threshold_min=low,
            manual_threshold_max=high,
            include_holes=self.include_holes,
            review_view="numbered" if self.numbered_overlay else "overlay",
            exclude_edges=self.exclude_edges,
            watershed=self.watershed,
            watershed_min_distance_factor=float(self.watershed_min_distance_factor),
            unset_limits=self.unset_limits(),
            backend=self.backend,
            model=str(model_path or ""),
            ai_confidence=float(self.ai_confidence),
            cleanup_opening_fraction=float(self.cleanup_opening_fraction),
            no_mask_cleanup=not self.mask_cleanup,
            no_auto_image_size=not self.auto_image_size,
            **limits,
        )


def calibration_record(options, payload):
    """Where the scale came from and how far it can be trusted."""
    selected = payload["selected_scale"]
    if options.pixel_units:
        state, source = "none", "none"
    elif options.nm_per_px is not None:
        state, source = "provided", "nm_per_px"
    elif options.scale_line is not None:
        state, source = "provided", "scale_line"
    elif options.scale_px is not None:
        state, source = "provided", "scale_px"
    else:
        state, source = "auto_detected", "automatic_detection"
    if options.calibration_confirmed:
        state = "verified"
    return {
        "state": state,
        "meaning": CALIBRATION_STATES[state],
        "verified": state == "verified",
        "source": source,
        "nm_per_px": payload["nm_per_px"],
        "scale_nm": options.scale_nm,
        "scale_px": None if options.pixel_units or options.nm_per_px is not None else selected["width_px"],
        "detection_confidence": selected["confidence"] if state == "auto_detected" else None,
    }
