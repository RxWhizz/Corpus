"""Programmatic interface of Corpus.

::

    from corpus.api import analyze_image, analyze_batch

    result = analyze_image("sample.png", scale_nm=100, scale_px=212, shape_preset="spheres",
                           mode="both", core_radius_nm=(5, 40), outer_radius_nm=(30, 90),
                           output_dir="results")
    result.summary["particle_count"]
    result.measurements

Every function raises a subclass of :class:`corpus.errors.CorpusError`; none prints,
asks questions, exits or changes the working directory. The ``corpus`` command and the
MCP server are built on this module and measure nothing themselves.
"""

import importlib.util
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from corpus import __version__
from corpus.calibration import collect_scale_candidates
from corpus.errors import CalibrationError, CalibrationRequiredError, CorpusError, ParameterError, ValidationInputError
from corpus.io.artifacts import measurement_table
from corpus.io.images import IMAGE_EXTENSIONS, ImageLimits, load_image
from corpus.io.provenance import environment_info, file_sha256
from corpus.metrology.aggregate import QUANTITIES, aggregate_statistics
from corpus.metrology.counting import COUNTING_RULES, assign_count_roles, count_objects, select_objects
from corpus.models import download_model, list_models, resolve_model
from corpus.models.registry import ai_runtime_available
from corpus.pipeline import LIMIT_DEFAULTS, measure
from corpus.review.scoring import LOW_CONTRAST_STD
from corpus.runs import DEFAULT_FORMATS, FORMATS, Run, RunWriter, load_run, normalize_formats, summarize_records
from corpus.schemas import (
    BACKENDS,
    CALIBRATION_STATES,
    MODES,
    RESULT_SCHEMA,
    SHAPE_PRESETS,
    AnalysisOptions,
    calibration_record,
)
from corpus.segmentation import get_backend

__all__ = [
    "CHOICES", "AnalysisOptions", "AnalysisResult", "ImageLimits", "error_record", "analyze_batch", "analyze_image", "count_particles", "detect_scale_bar",
    "download_model", "export_results", "get_capabilities", "get_results", "get_statistics", "inspect_image",
    "list_models", "load_run", "validate_measurements",
]

log = logging.getLogger("corpus")

#: How far a detected bar may be from the given one before a warning, as a fraction.
_SCALE_TOLERANCE = 0.05
_RECOGNISED_CLASSES = {"au_core", "sio2_outer", "particle"}


@dataclass
class ImageAnalysis:
    """One measured image in memory: the full record and the annotated picture."""

    record: dict
    overlay: np.ndarray


@dataclass
class AnalysisResult:
    """Outcome of an analysis. ``run`` is empty when nothing was written to disk."""

    summary: dict
    image_records: list = field(repr=False)
    run: Run | None = None
    overlays: dict = field(default_factory=dict, repr=False)

    def records(self):
        return self.image_records

    @property
    def run_id(self):
        return self.summary["run_id"]

    @property
    def measurements(self):
        """Object rows of every image. Each one is also in ``records()`` under its image."""
        return [row for record in self.image_records for row in record["measurements"]]

    def artifacts(self):
        return self.run.artifacts() if self.run else []

    def to_dict(self):
        """The summary plus the list of files, JSON-ready."""
        folder = str(self.run.path) if self.run else None
        return {**self.summary, "run_dir": folder, "artifacts": self.artifacts()}


# --- models kept in memory ----------------------------------------------------

_model_cache = {}
_model_cache_lock = threading.Lock()


def _segmentation_backend(options, model):
    """A backend for ``options`` that reuses the network loaded by an earlier call.

    Only one network stays in memory. The key includes the checksum, so replacing the
    weights file always loads the new one.
    """
    with _model_cache_lock:
        backend = get_backend(
            options.backend,
            model_path=model.path,
            confidence_threshold=options.ai_confidence,
            apply_cleanup=options.mask_cleanup,
            opening_fraction=options.cleanup_opening_fraction,
            auto_imgsz=options.auto_image_size,
            device=options.device,
            model=_model_cache.get(model.sha256),
        )
        network = getattr(backend, "ai_backend", backend)
        if model.sha256 not in _model_cache:
            loaded = network._load_model()
            _model_cache.clear()
            _model_cache[model.sha256] = loaded
    return backend


# --- one image ----------------------------------------------------------------


def _bit_depth_warnings(header):
    found = []
    if header["pixel_type"].startswith(("I", "F")):
        found.append(
            f"The image has more than 8 bits per pixel ({header['pixel_type']}) and is measured as 8-bit. Check the "
            "annotated image: contrast may be lost."
        )
    if header["frames"] > 1:
        found.append(f"The file has {header['frames']} frames. Only the first one is measured.")
    return found


def _check_scale_against_image(options, record):
    """Compare an explicit bar length with the bars found in the image, without changing it."""
    given = record["calibration"]["scale_px"]
    lengths = [row["width_px"] for row in record["scale_candidates"]]
    if not options.has_explicit_scale or not given or not lengths:
        return []
    if any(abs(length - given) <= _SCALE_TOLERANCE * given for length in lengths):
        return []
    return [
        f"The given bar length ({given:g} px) differs from the bars found in the image "
        f"({', '.join(f'{length:g}' for length in lengths[:3])} px). Check the calibration."
    ]


def _scientific_warnings(options, record, header):
    """Caveats an assistant has to pass on together with the numbers."""
    found = list(record["warnings"])
    state = record["calibration"]["state"]
    if state == "none":
        found.append("No calibration: sizes are in pixels and say nothing about nanometres.")
    elif state == "auto_detected":
        found.append("The scale bar was detected automatically. A person must confirm its length before using the sizes.")
    elif state == "provided":
        found.append("Nobody confirmed the given calibration (calibration_confirmed is off).")
    found += _check_scale_against_image(options, record) + _bit_depth_warnings(header)

    fallback = record["provenance"]["fallback"]["used"]
    if options.uses_model and not fallback:
        found.append("Cores and outer contours are proposals of a model. Every one needs human review.")
        classes = {name.lower() for name in record["backend_metadata"].get("model_classes", [])}
        if classes and not classes & _RECOGNISED_CLASSES:
            found.append("The classes of this model are not cores or outer contours, so the result may be meaningless.")
        if not record["provenance"]["model"]["verified"]:
            found.append("The model is not one of the registered ones. Its performance is unknown to Corpus.")
    if fallback:
        found.append("The model found nothing, so the classical method was used instead.")
    if not options.pixel_units and (not options.uses_model or fallback):
        for name, needed, low, high in (
            ("core_radius_nm", options.mode != "sio2", "au_min_radius", "au_max_radius"),
            ("outer_radius_nm", options.mode != "au", "sio2_min_radius", "sio2_max_radius"),
        ):
            value = getattr(options, name)
            if needed and (value is None or None in value):
                found.append(
                    f"{name} was not set, so a generic limit was used ({LIMIT_DEFAULTS[low]}-{LIMIT_DEFAULTS[high]} nm "
                    "by default). It decides which particles are measured: set it for the sample."
                )
    counts = record["counts"]
    if not counts["particle_count"]:
        found.append("No particles were found with these options.")
    if counts["nested_cores_not_counted"] and options.shape_preset == "generic":
        found.append(
            "The generic preset does not pair cores with outer contours, so it gives no shell thickness. "
            "Use spheres or pellets for core-shell particles."
        )
    return found


def _effective_limits(settings, record):
    """Limits really applied, in the units of the run. ``None`` means that side was open."""
    skipped = set(record["limits_not_applied"])
    applied = {
        "units": settings.units,
        "core_radius": [None if name in skipped else getattr(settings, name) for name in ("au_min_radius", "au_max_radius")],
        "outer_radius": [
            None if name in skipped else getattr(settings, name) for name in ("sio2_min_radius", "sio2_max_radius")
        ],
    }
    for name in ("circularity", "elongation"):
        applied[name] = [
            None if f"{side}_{name}" in skipped else record["filter_settings"][f"{side}_{name}"] for side in ("min", "max")
        ]
    return applied


def _provenance(options, settings, record, model):
    metadata = record["backend_metadata"]
    fallback = bool(metadata.get("fallback_used"))
    return {
        "backend_requested": options.backend,
        "backend_used": metadata["fallback_backend"] if fallback else record["segmentation_backend"],
        "fallback": {"used": fallback, "reason": metadata.get("fallback_reason") if fallback else None},
        "model": model.to_record() if model else None,
        "inference": {
            "confidence_threshold": metadata.get("confidence_threshold"),
            "iou_threshold": metadata.get("iou_threshold"),
            "image_size_requested": metadata.get("imgsz_requested"),
            "image_size_used": metadata.get("imgsz"),
            "auto_image_size": metadata.get("auto_imgsz"),
            "mask_cleanup": metadata.get("apply_cleanup"),
            "cleanup_opening_fraction": metadata.get("opening_fraction"),
            "device_requested": metadata.get("device") or None,
            "device_used": metadata.get("device_used") or None,
        } if model else None,
        "effective_limits": _effective_limits(settings, record),
        "watershed": {
            "enabled": record["watershed"],
            "min_distance_factor": settings.watershed_min_distance_factor,
        } if model is None else None,
        "random_seed": None,
        "deterministic": model is None,
        "determinism_note": (
            "The classical method uses no random numbers: same fingerprint, same result." if model is None else
            "Inference uses no random numbers, but another device, driver or library version can change it slightly."
        ),
        "environment": environment_info(include_ai=model is not None),
    }


def _analyze_one(path, options, *, image_id="image_001", sample_id=None, limits=None, allow_custom_model=True):
    """Measure one image and complete the pipeline record with what the API guarantees."""
    path = Path(path).expanduser()
    options.validate()
    image, header = load_image(path, limits)
    if not options.has_calibration:
        candidates = collect_scale_candidates(image)
        try:
            options.validate(require_calibration=True)
        except CalibrationRequiredError as error:
            error.details = {"scale_bar_candidates": candidates[:5]}
            raise
    height, width = image.shape[:2]
    if options.scale_line is not None:
        x1, y1, x2, y2 = options.scale_line
        if max(x1, x2) > width or max(y1, y2) > height:
            raise CalibrationError(f"scale_line is outside the image, which is {width} x {height} pixels.")

    model = backend = None
    if options.uses_model:
        model = resolve_model(options.model, backend=options.backend, allow_custom=allow_custom_model)
        backend = _segmentation_backend(options, model)
    settings = options.to_settings(model.path if model else "")
    run = measure(image, path, settings, backend=backend)

    record = run.payload
    record["schema_version"] = RESULT_SCHEMA
    record["units"] = options.units
    record["image"] = {
        "id": image_id,
        "file_name": path.name,
        "sha256": record["run_fingerprint"]["image_sha256"],
        "width": width,
        "height": height,
        "format": header["format"],
        "pixel_type": header["pixel_type"],
        "sample_id": sample_id,
    }
    labels = {}
    for row in record["class_measurements"]:
        labels[row["class"]] = row["mask_label"] = labels.get(row["class"], 0) + 1
    assign_count_roles(record["measurements"], options.mode)
    record["counts"] = count_objects(record["measurements"])
    record["calibration"] = calibration_record(options, record)
    record["provenance"] = _provenance(options, settings, record, model)
    record["warnings"] = _scientific_warnings(options, record, header)
    if model:
        # Results may be shared, so they name the weights without the user's folders.
        name = Path(model.path).name
        record["backend_metadata"] = {**record["backend_metadata"], "model_path": name}
        record["analysis_settings"]["model"] = name
    return ImageAnalysis(record=record, overlay=run.overlay)


def _options(options, changes):
    if options is None:
        return AnalysisOptions.from_dict(changes)
    return options.updated(**changes) if changes else options


def analyze_image(image_path, *, output_dir=None, formats=None, sample_id=None, options=None, limits=None,
                  allow_custom_model=True, **changes):
    """Segment and measure one image.

    Analysis options are given by name (``backend="classical"``, ``scale_nm=100``...) or
    as an :class:`AnalysisOptions` in ``options``. With ``output_dir`` the results go to a
    new ``run_<id>`` folder; without it they stay in memory.
    """
    options = _options(options, changes)
    formats = normalize_formats(formats)
    analysis = _analyze_one(
        image_path, options, sample_id=sample_id, limits=limits, allow_custom_model=allow_custom_model
    )
    overlays = {analysis.record["image"]["id"]: analysis.overlay}
    if output_dir is None:
        return AnalysisResult(summarize_records([analysis.record]), [analysis.record], None, overlays)
    writer = RunWriter(output_dir, kind="single", options=options, formats=formats)
    writer.add(Path(image_path).expanduser().resolve(), analysis)
    run = writer.finish()
    return AnalysisResult(run.summary, writer.records, run, overlays)


def analyze_batch(*args, **kwargs):
    """Measure several images in one run. See :func:`corpus.batch.analyze_batch`."""
    from corpus.batch import analyze_batch as run_batch

    return run_batch(*args, **kwargs)


# --- before measuring ---------------------------------------------------------


def inspect_image(image_path, *, limits=None):
    """Format, size and grey levels of an image. Measures no particles."""
    path = Path(image_path).expanduser()
    image, header = load_image(path, limits)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    spread = float(np.std(gray))
    low, median, high = (float(value) for value in np.percentile(gray, [1, 50, 99]))
    found = _bit_depth_warnings(header)
    if spread < LOW_CONTRAST_STD:
        found.append("Low contrast: the classical method can miss particles, cores above all.")
    channels = image.reshape(-1, 3).astype(np.int16)
    if float(np.mean(np.ptp(channels, axis=1) > 20)) > 0.01:
        found.append("The image has colour. Check that it is a micrograph and not an annotated or coloured figure.")
    if min(image.shape[:2]) < 256:
        found.append("The image is small, so each pixel is a large share of a particle's diameter.")
    return {
        "ok": True,
        "file_name": path.name,
        "sha256": file_sha256(path),
        **header,
        "gray_levels": {
            "mean": float(gray.mean()), "sd": spread, "p01": low, "median": median, "p99": high,
            "note": "The classical method takes as particle whatever is darker than 80, unless told otherwise.",
        },
        "scale_bar_candidates": len(collect_scale_candidates(image)),
        "warnings": found,
        "next_step": "Settle the calibration: detect_scale_bar proposes the bar, the researcher gives its length in nm.",
    }


def detect_scale_bar(image_path, *, max_candidates=5, limits=None):
    """Propose scale bars, best first. Finds lengths in pixels and never the nanometres."""
    if not isinstance(max_candidates, int) or not 1 <= max_candidates <= 50:
        raise ParameterError("max_candidates must be between 1 and 50.")
    image, _ = load_image(Path(image_path).expanduser(), limits)
    candidates = [
        {
            "x": row["x"],
            "y": row["y"],
            "width_px": row["width_px"],
            "height_px": row["height_px"],
            "scale_line": [row["x"], row["y"], row["x"] + row["width_px"], row["y"]],
            "confidence": row["confidence"],
            "method": row["method"],
        }
        for row in collect_scale_candidates(image)
    ]
    return {
        "ok": True,
        "file_name": Path(image_path).name,
        "image_size": [image.shape[1], image.shape[0]],
        "candidates": candidates[:max_candidates],
        "candidates_found": len(candidates),
        "verified": False,
        "scale_nm": None,
        "warnings": ["These are proposals. Corpus does not read the text next to the bar."] + (
            [] if candidates else ["No white scale bar was found. Mark both ends by hand (scale_line) or give nm_per_px."]
        ),
        "next_step": (
            "Show the candidate to the researcher, ask for the length printed next to the bar, and analyse with "
            "scale_nm and scale_px. Set calibration_confirmed only if a person checked both."
        ),
    }


def get_capabilities():
    """What this installation can do, and what it must not be used for."""
    return {
        "ok": True,
        "name": "Corpus",
        "corpus_version": __version__,
        "purpose": "Segmentation, counting and metrology of nanoparticles in TEM images, core-shell ones above all.",
        "input_formats": list(IMAGE_EXTENSIONS),
        "output_formats": FORMATS,
        "backends": {
            "classical": "Image processing. Deterministic, works offline, needs size limits for the sample.",
            "ai": "Proposals of a YOLO segmentation model. Every one needs human review.",
            "hybrid": "The model first; the classical method if it finds nothing.",
        },
        "shape_presets": {
            "generic": "Isolated particles. Does not pair cores with outer contours.",
            "spheres": "Core-shell spheres.",
            "pellets": "Rods and other elongated core-shell particles.",
            "decorated": "Large carriers with small particles on them.",
        },
        "modes": {
            "au": "Dark cores or solid particles only",
            "sio2": "Outer contours only",
            "both": "Cores and outer contours, needed for shell thickness",
        },
        "calibration_states": CALIBRATION_STATES,
        "counting_rules": list(COUNTING_RULES),
        "quantities": QUANTITIES,
        "ai_runtime_available": ai_runtime_available(),
        "mcp_available": importlib.util.find_spec("mcp") is not None,
        "models": [{key: model[key] for key in ("id", "license", "installed")} for model in list_models()],
        "limitations": [
            "Agreement with blind measurements by experts on real TEM images has not been established.",
            "The published metrics of the model compare it with model-assisted labels, in pixels. They do not prove "
            "accuracy in nanometres or on other materials.",
            "The scale bar can be proposed, never read: its length in nanometres must come from the researcher.",
            "Low contrast can hide cores completely from the classical method.",
            "'ready' means that no automatic check failed. It is not a human review.",
            "Made for 2-D TEM images. Other modalities, dense aggregates and lattice-resolution images are not validated.",
        ],
        "citation": {
            "software": "https://doi.org/10.5281/zenodo.25651732",
            "model": "https://doi.org/10.5281/zenodo.25651702",
            "dataset": "https://doi.org/10.5281/zenodo.25651650",
        },
    }


# --- after measuring ----------------------------------------------------------


def _source(run, output_dir):
    return run if isinstance(run, AnalysisResult) else load_run(run, output_dir)


def _stored(run, output_dir):
    if isinstance(run, AnalysisResult):
        if run.run is None:
            raise ParameterError("This result is only in memory. Analyse with output_dir to be able to write files.")
        return run.run
    return load_run(run, output_dir)


def _select_records(source, image_id):
    records = source.records()
    if image_id is None:
        return records
    chosen = [record for record in records if record["image"]["id"] == image_id]
    if not chosen:
        raise ParameterError(
            f"There is no analysed image {image_id!r} in this run.",
            details={"images": [record["image"]["id"] for record in records][:50]},
        )
    return chosen


def count_particles(run, *, output_dir=None, image_id=None, structure="any", review="all", min_diameter=None,
                    max_diameter=None, min_confidence=None, exclude_flags=()):
    """Count particles of a finished analysis under explicit criteria. Measures nothing again."""
    if structure not in ("any", "paired", "core_only", "outer_only"):
        raise ParameterError("structure must be any, paired, core_only or outer_only.")
    if review not in ("all", "ready", "needs_review"):
        raise ParameterError("review must be all, ready or needs_review.")
    if min_diameter is not None and max_diameter is not None and min_diameter >= max_diameter:
        raise ParameterError("min_diameter must be smaller than max_diameter.")
    records = _select_records(_source(run, output_dir), image_id)
    criteria = {
        "structure": structure, "review": review, "min_diameter": min_diameter, "max_diameter": max_diameter,
        "min_confidence": min_confidence, "exclude_flags": tuple(exclude_flags),
    }
    images = []
    for record in records:
        chosen = select_objects(record["measurements"], **criteria)
        images.append({
            "image_id": record["image"]["id"],
            "file_name": record["image"]["file_name"],
            "sample_id": record["image"]["sample_id"],
            **count_objects(record["measurements"], chosen),
        })
    totals = {
        key: sum(image[key] for image in images)
        for key in (images[0] if images else {})
        if key not in ("image_id", "file_name", "sample_id")
    }
    return {
        "ok": True,
        "run_id": records[0].get("run_id") if records else None,
        "particle_count": totals.get("particle_count", 0),
        "ready_count": totals.get("ready_count", 0),
        "needs_review_count": totals.get("needs_review_count", 0),
        "count_status": "preliminary",
        "totals": totals,
        "by_image": images,
        "units": records[0]["units"] if records else None,
        "criteria": {**criteria, "exclude_flags": list(exclude_flags)},
        "rules": list(COUNTING_RULES),
        "warnings": sorted({message for record in records for message in record["warnings"]}),
    }


def get_statistics(run, *, output_dir=None, image_id=None, subset="all"):
    """Descriptive statistics of a finished analysis, pooled, by image and by sample."""
    if subset not in ("all", "ready"):
        raise ParameterError("subset must be 'all' or 'ready'.")
    records = _select_records(_source(run, output_dir), image_id)
    statistics = aggregate_statistics(records, subset)
    notes = []
    if statistics["images"] > 1:
        notes.append(
            "Particles of one image are not independent. Use between_images or between_samples for uncertainties."
        )
    if statistics["images"] > 1 and not statistics["samples"]:
        notes.append("No sample_id was given, so images of the same sample cannot be told apart.")
    return {
        "ok": True,
        "run_id": records[0].get("run_id") if records else None,
        **statistics,
        "quantities": {name: text for name, text in QUANTITIES.items() if name in statistics["pooled"]},
        "calibration_states": sorted({record["calibration"]["state"] for record in records}),
        "count_status": "preliminary",
        "notes": notes,
        "warnings": sorted({message for record in records for message in record["warnings"]}),
    }


def get_results(run, *, output_dir=None, image_id=None, offset=0, limit=50):
    """Summary, files and one page of measurements of a finished analysis."""
    if offset < 0 or not 0 <= limit <= 1000:
        raise ParameterError("offset must be 0 or more, and limit between 0 and 1000.")
    source = _source(run, output_dir)
    records = _select_records(source, image_id)
    rows, _ = measurement_table(records)
    page = [{key: value for key, value in row.items() if key not in ("run_id", "nm_per_px")} for row in rows]
    return {
        **source.summary,
        "run_dir": str(source.path) if isinstance(source, Run) else None,
        "measurements": page[offset:offset + limit],
        "page": {
            "offset": offset,
            "returned": len(page[offset:offset + limit]),
            "total": len(page),
            "next_offset": offset + limit if limit and offset + limit < len(page) else None,
        },
        "artifacts": source.artifacts(),
    }


def export_results(run, formats=("csv", "zip"), *, output_dir=None):
    """Write more formats from the stored results of a run and return the files."""
    source = _stored(run, output_dir)
    written = source.export(formats)
    return {"ok": True, "run_id": source.id, "run_dir": str(source.path), "artifacts": written, "warnings": []}


def validate_measurements(run, reference, *, output_dir=None, reference_name="manual", figures=True):
    """Compare a run with reference measurements and write a report inside the run.

    ``reference`` is a CSV with ``image_id`` (file name), ``center_x`` and ``center_y`` in
    pixels, and any of ``reference_diameter_nm``, ``reference_core_nm``,
    ``reference_outer_nm`` and ``reference_shell_nm``.
    """
    from corpus.validation.matching import load_reference, match_run
    from corpus.validation.plots import MATPLOTLIB_AVAILABLE, write_figures
    from corpus.validation.report import build_report, write_report

    source = _stored(run, output_dir)
    records = source.records()
    if not records or records[0]["units"] != "nm":
        raise ValidationInputError("Validation compares nanometres, and this run has no calibrated measurements.")
    # A skipped duplicate has the same content as an image that was measured, so it cannot be confused with it.
    unmeasured = [image for image in source.manifest["images"] if image["status"] not in ("completed", "skipped_duplicate")]
    rows, quantities, notes = match_run(load_reference(reference), records, unmeasured)
    report = build_report(rows, quantities, reference_name=reference_name)
    folder = source.path / "validation"
    names = write_figures(rows, quantities, folder) if figures and MATPLOTLIB_AVAILABLE else []
    write_report(report, folder, rows=rows, figure_names=names)
    source._refresh_artifacts()
    if any(record["calibration"]["state"] != "verified" for record in records):
        notes.append("The calibration was not confirmed by a person, and any error in it shows up as bias here.")
    return {
        "ok": True,
        "run_id": source.id,
        "reference": reference_name,
        "images": report["images"],
        "quantities": {
            name: {"counts": block["counts"], "metrics": block["metrics"], "targets": block["targets"]}
            for name, block in report["quantities"].items()
        },
        "targets_summary": report["targets_summary"],
        "warnings": notes,
        "artifacts": [entry for entry in source.artifacts() if entry["name"].startswith("validation/")],
    }


#: Public so that other interfaces validate against the same lists.
CHOICES = {"backend": BACKENDS, "shape_preset": SHAPE_PRESETS, "mode": MODES, "formats": tuple(FORMATS),
           "default_formats": DEFAULT_FORMATS}


def error_record(error):
    """A :class:`CorpusError` as the JSON every interface returns."""
    if not isinstance(error, CorpusError):
        log.error("Unexpected error", exc_info=error)
        return {"code": "internal_error", "message": f"Unexpected {type(error).__name__} while processing."}
    return error.to_dict()
