"""Corpus measurement CLI -- the contract used by the Electron main process.

This file is intentionally thin. The scientific logic lives in the ``corpus``
package so it can be imported and tested without Electron:

    corpus.pipeline     the whole measurement of one image, shared by every interface
    corpus.calibration  nm/pixel from a scale bar
    corpus.segmentation binarisation, watershed, backend contract
    corpus.measurement  contour geometry -> calibrated particle records
    corpus.metrology    core-shell derivations, distribution summaries
    corpus.review       confidence scoring, review status, overlays
    corpus.io           image decoding, exports, run provenance

What remains here is argument parsing, the output files with fixed names in the
current folder, and the JSON envelope. Names migrated into the package are
re-exported below so existing imports of this module keep working.

For new scripts prefer ``corpus.api`` or the ``corpus`` command, which keep each
run in its own folder.

Usage (also see ``python -m corpus.dev.smoke``):

    python measurement_modes.py --image IMG --scale 100 --shape-preset spheres
"""

import argparse
import json
import os
from pathlib import Path

import cv2

import corpus.pipeline as _pipeline
from corpus.calibration import collect_scale_candidates, nm_per_pixel
from corpus.calibration import parse_scale_line as _parse_scale_line
from corpus.calibration import resolve_scale as _resolve_scale
from corpus.calibration import scale_bar_confidence as scale_confidence
from corpus.errors import CalibrationError, CorpusError
from corpus.io import (
    DIAMETERS_TXT,
    MEASUREMENTS_JSON,
    OUTPUT_IMAGE,
    read_image,
    run_fingerprint,
    write_compat_files,
    write_measurements_json,
)
from corpus.measurement import (
    clamp_filter_settings,
    contour_measurements,
    flat_measurement,
    hough_circle_measurements,
    is_duplicate,
    nearest_measurement,
    overlap_ratio,
    parse_bool,
    resolve_watershed,
    touches_edge,
)
from corpus.metrology import (
    build_normality_report,
    normality_stats,
    object_row,
    summarize_class_measurements,
    summarize_decorated,
    summarize_objects,
)
from corpus.pipeline import (
    AU_CLASS,
    LIMIT_DEFAULTS,
    SIO2_CLASS,
    MeasurementSettings,
    anchored_pellet_outer,
    detect_au_contours,
    detect_sio2_generic,
    detect_sio2_watershed,
    run_decorated,
    run_generic,
    run_pellets,
    run_spheres,
)
from corpus.review import (
    INNER_COLOR,
    OUTER_COLOR,
    REVIEW_COLOR,
    build_warnings,
    draw_detection,
    draw_review_labels,
    draw_review_markers,
)
from corpus.segmentation import (
    DEFAULT_OPENING_FRACTION,
    get_backend,
    particle_binary,
    sio2_mask,
    watershed_split_contours,
)

#: Names this module has always exported. Several are now re-exports from the
#: `corpus` package; they stay listed here so code that imported them from
#: `measurement_modes` keeps working through the migration.
__all__ = [
    "main", "cli", "parse_args", "fail",
    # re-exported from corpus.pipeline
    "LIMIT_DEFAULTS", "MeasurementSettings",
    "detect_au_contours", "detect_sio2_watershed", "detect_sio2_generic",
    "anchored_pellet_outer", "run_spheres", "run_pellets", "run_generic", "run_decorated", "run_ai_segmentation",
    # constants
    "AU_CLASS", "SIO2_CLASS", "SEGMENTATION_BACKEND",
    "OUTPUT_IMAGE", "DIAMETERS_TXT", "MEASUREMENTS_JSON",
    "INNER_COLOR", "OUTER_COLOR", "REVIEW_COLOR",
    # re-exported from corpus.calibration
    "collect_scale_candidates", "nm_per_pixel", "scale_confidence",
    "parse_manual_scale_line", "resolve_scale",
    # re-exported from corpus.segmentation
    "particle_binary", "sio2_mask", "watershed_split_contours",
    # re-exported from corpus.measurement
    "clamp_filter_settings", "contour_measurements", "flat_measurement",
    "hough_circle_measurements", "is_duplicate", "nearest_measurement",
    "overlap_ratio", "parse_bool", "resolve_watershed", "touches_edge",
    # re-exported from corpus.metrology
    "build_normality_report", "normality_stats", "object_row",
    "summarize_class_measurements", "summarize_decorated", "summarize_objects",
    # re-exported from corpus.review
    "build_warnings", "draw_detection", "draw_review_labels", "draw_review_markers",
    # re-exported from corpus.io
    "read_image", "run_fingerprint", "write_compat_files", "write_measurements_json",
]

#: Backend that produced the masks in this build. See corpus.segmentation.backends.
SEGMENTATION_BACKEND = "classical"


def fail(message):
    print(json.dumps({"ok": False, "message": message}))
    raise SystemExit(1)


def parse_manual_scale_line(value):
    """CLI wrapper: report a bad manual scale line as JSON instead of a traceback."""
    try:
        return _parse_scale_line(value)
    except CalibrationError as error:
        fail(str(error))


def resolve_scale(image, scale_length, manual_scale_px, manual_scale_line=None):
    """CLI wrapper around :func:`corpus.calibration.resolve_scale`."""
    try:
        return _resolve_scale(image, scale_length, manual_scale_px, manual_scale_line)
    except CalibrationError as error:
        fail(str(error))


def resolve_limits(args, parser):
    """Fill in missing limits and record in ``args.unset_limits`` which ones nobody chose.

    The limits of each sample type are tuned for the classical method. Applied to a
    trained model they would discard correct proposals, so there only the limits
    chosen by the user count.
    """
    unset = {name.strip() for name in args.preset_limits.split(",") if name.strip()}
    unknown = unset - set(LIMIT_DEFAULTS)
    if unknown:
        parser.error(f"unknown limit in --preset-limits: {', '.join(sorted(unknown))}")
    for name, default in LIMIT_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
            unset.add(name)
    args.unset_limits = unset
    return args


def parse_args():
    parser = argparse.ArgumentParser(description="Measure Au/SiO2 particles without AI.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mode", choices=["au", "sio2", "both"], default="au")
    parser.add_argument("--shape-preset", choices=["generic", "spheres", "pellets", "decorated"], default="generic")
    parser.add_argument("--ui-mode", choices=["easy", "advanced"], default="easy")
    parser.add_argument("--contrast-strategy", choices=["dark_particles", "bright_shells", "manual_gray_range"], default="dark_particles")
    parser.add_argument("--manual-threshold-min", type=float, default=0)
    parser.add_argument("--manual-threshold-max", type=float, default=255)
    parser.add_argument("--min-circularity", type=float)
    parser.add_argument("--max-circularity", type=float)
    parser.add_argument("--min-elongation", type=float)
    parser.add_argument("--max-elongation", type=float)
    parser.add_argument("--include-holes", default="false")
    parser.add_argument("--review-view", choices=["overlay", "numbered"], default="overlay")
    parser.add_argument("--scale", required=True, type=float)
    parser.add_argument("--manual-scale-px", type=float, default=0)
    parser.add_argument("--manual-scale-line", default="")
    parser.add_argument("--exclude-edges", default="true")
    parser.add_argument("--watershed", default="auto")
    parser.add_argument("--watershed-min-distance-factor", type=float, default=0.55)
    parser.add_argument("--au-min-radius", type=float)
    parser.add_argument("--au-max-radius", type=float)
    parser.add_argument("--sio2-min-radius", type=float)
    parser.add_argument("--sio2-max-radius", type=float)
    parser.add_argument(
        "--preset-limits",
        default="",
        help="Comma-separated limits filled in by the interface, not by the user. They do not apply to AI proposals.",
    )
    parser.add_argument("--histogram-bin-width", type=float, default=5)
    parser.add_argument("--backend", choices=["classical", "ai", "hybrid"], default="classical")
    parser.add_argument("--model", default="")
    parser.add_argument("--ai-confidence", type=float, default=0.25)
    parser.add_argument("--cleanup-opening-fraction", type=float, default=DEFAULT_OPENING_FRACTION)
    parser.add_argument("--no-mask-cleanup", action="store_true")
    parser.add_argument(
        "--no-auto-image-size",
        action="store_true",
        help="Always run the AI model at full size, even when large particles would be cropped.",
    )
    return resolve_limits(parser.parse_args(), parser)


def run_ai_segmentation(*args, backend=None, **kwargs):
    """Same as :func:`corpus.pipeline.run_ai_segmentation`, kept here for existing callers."""
    return _pipeline.run_ai_segmentation(*args, backend=backend, backend_factory=get_backend, **kwargs)


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        fail(f"Image not found: {image_path}")

    image = read_image(image_path)
    if image is None:
        fail(f"Could not read image: {image_path}")

    try:
        run = _pipeline.measure(
            image, image_path, MeasurementSettings.from_args(args), ai_runner=run_ai_segmentation
        )
    except CalibrationError as error:
        fail(str(error))

    payload = run.payload
    payload["processed_image_path"] = os.path.abspath(OUTPUT_IMAGE)
    payload["measurements_path"] = os.path.abspath(MEASUREMENTS_JSON)

    cv2.imwrite(OUTPUT_IMAGE, run.overlay)
    preferred_class = AU_CLASS if args.mode != "sio2" else SIO2_CLASS
    write_compat_files(payload["nm_per_px"], payload["class_measurements"], preferred_class)
    write_measurements_json(payload)

    print(json.dumps(payload))


def cli():
    """Run the CLI, reporting Corpus errors as the JSON envelope callers expect."""
    try:
        main()
    except CorpusError as error:
        fail(str(error))


if __name__ == "__main__":
    cli()
