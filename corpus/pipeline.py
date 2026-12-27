"""The measurement pipeline: one image and its settings in, one record out.

This is the only implementation of the scientific processing. The desktop
application and ``corpus-measure`` reach it through ``measurement_modes.py``;
``corpus.api``, the ``corpus`` command and the MCP server call :func:`measure`.

Nothing here reads ``sys.argv``, prints, exits, changes the working directory or
writes a file.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from corpus import __version__ as CORPUS_VERSION
from corpus.calibration import collect_scale_candidates, parse_scale_line, resolve_scale
from corpus.errors import CorpusError
from corpus.io.provenance import run_fingerprint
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
    object_row,
    summarize_class_measurements,
    summarize_decorated,
    summarize_objects,
)
from corpus.review import (
    INNER_COLOR,
    OUTER_COLOR,
    build_warnings,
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

__all__ = [
    "AU_CLASS", "SIO2_CLASS", "LIMIT_DEFAULTS", "MeasurementSettings", "MeasurementRun", "measure",
    "detect_au_contours", "detect_sio2_watershed", "detect_sio2_generic", "anchored_pellet_outer",
    "run_spheres", "run_pellets", "run_generic", "run_decorated", "run_ai_segmentation",
]

AU_CLASS = "Au_decorations"
SIO2_CLASS = "SiO2_carrier"

#: Size (nm) and shape limits, with the value used when none is given.
LIMIT_DEFAULTS = {
    "au_min_radius": 1,
    "au_max_radius": 50,
    "sio2_min_radius": 20,
    "sio2_max_radius": 500,
    "min_circularity": 0,
    "max_circularity": 1,
    "min_elongation": 1,
    "max_elongation": 999,
}


@dataclass(frozen=True)
class MeasurementSettings:
    """Everything that defines a measurement, named as in the ``corpus-measure`` options.

    ``units`` is ``"nm"``, or ``"px"`` for an image without calibration. In pixels the
    scale fields are ignored and the radius limits are read as pixels, so the caller
    must never pass limits meant as nanometres.

    ``unset_limits`` names the limits nobody chose. See :func:`run_ai_segmentation`.
    """

    scale: float = 0.0
    manual_scale_px: float = 0.0
    manual_scale_line: str = ""
    units: str = "nm"
    mode: str = "au"
    shape_preset: str = "generic"
    ui_mode: str = "easy"
    contrast_strategy: str = "dark_particles"
    manual_threshold_min: float = 0
    manual_threshold_max: float = 255
    min_circularity: float = LIMIT_DEFAULTS["min_circularity"]
    max_circularity: float = LIMIT_DEFAULTS["max_circularity"]
    min_elongation: float = LIMIT_DEFAULTS["min_elongation"]
    max_elongation: float = LIMIT_DEFAULTS["max_elongation"]
    include_holes: object = False
    review_view: str = "overlay"
    exclude_edges: object = True
    watershed: object = "auto"
    watershed_min_distance_factor: float = 0.55
    au_min_radius: float = LIMIT_DEFAULTS["au_min_radius"]
    au_max_radius: float = LIMIT_DEFAULTS["au_max_radius"]
    sio2_min_radius: float = LIMIT_DEFAULTS["sio2_min_radius"]
    sio2_max_radius: float = LIMIT_DEFAULTS["sio2_max_radius"]
    unset_limits: frozenset = frozenset()
    histogram_bin_width: float = 5
    backend: str = "classical"
    model: str = ""
    ai_confidence: float = 0.25
    cleanup_opening_fraction: float = DEFAULT_OPENING_FRACTION
    no_mask_cleanup: bool = False
    no_auto_image_size: bool = False

    @classmethod
    def from_args(cls, args):
        """Settings from the ``corpus-measure`` argument namespace."""
        values = {name: getattr(args, name) for name in cls.__dataclass_fields__ if hasattr(args, name)}
        return cls(**values)


@dataclass
class MeasurementRun:
    """What :func:`measure` returns: the JSON-ready record and the annotated image."""

    payload: dict
    overlay: np.ndarray


def detect_au_contours(image, min_radius_px, max_radius_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filter_settings = filter_settings or {}
    binary = particle_binary(gray, filter_settings, 80)
    watershed_binary = binary.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    original_contours, _ = cv2.findContours(watershed_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    legacy_contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if watershed_enabled:
        contours = watershed_split_contours(watershed_binary, min_radius_px, max_radius_px, watershed_factor)
        if len(contours) > len(original_contours):
            return contour_measurements(
                contours,
                AU_CLASS,
                min_radius_px,
                max_radius_px,
                nm_per_px,
                INNER_COLOR,
                overlay,
                ignored_regions,
                exclude_edges,
                ["watershed_split"],
                "watershed",
                filter_settings
            )
    return contour_measurements(legacy_contours, AU_CLASS, min_radius_px, max_radius_px, nm_per_px, INNER_COLOR, overlay, ignored_regions, exclude_edges, filter_settings=filter_settings)


def detect_sio2_watershed(image, min_radius_px, max_radius_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_factor=0.55, filter_settings=None):
    filter_settings = filter_settings or {}
    binary = sio2_mask(image, filter_settings.get("include_holes", False))
    original_contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = watershed_split_contours(binary, min_radius_px, max_radius_px, watershed_factor)
    if len(contours) <= len(original_contours):
        return []
    return contour_measurements(
        contours,
        SIO2_CLASS,
        min_radius_px,
        max_radius_px,
        nm_per_px,
        OUTER_COLOR,
        overlay,
        ignored_regions,
        exclude_edges,
        ["watershed_split"],
        "watershed",
        filter_settings
    )


def run_spheres(image, mode, au_min_px, au_max_px, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inner = detect_au_contours(image, au_min_px, au_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings) if mode in ("au", "both") else []
    outer = hough_circle_measurements(gray, SIO2_CLASS, sio2_min_px, sio2_max_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges) if mode in ("sio2", "both") else []
    if watershed_enabled and mode in ("sio2", "both"):
        for row in detect_sio2_watershed(image, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_factor, filter_settings):
            if not is_duplicate(row, outer):
                outer.append(row)

    objects = []
    used_inner = set()
    index = 1
    for outer_measurement in outer:
        match, _ = nearest_measurement(
            (outer_measurement["center_x"], outer_measurement["center_y"]),
            [row for row in inner if id(row) not in used_inner],
            max(outer_measurement["radius_px"] * 0.8, 8)
        )
        if match:
            used_inner.add(id(match))
        objects.append(object_row(index, "spheres", match, outer_measurement))
        index += 1

    if mode == "au":
        for row in inner:
            objects.append(object_row(index, "spheres", row, None))
            index += 1
    elif mode == "both":
        for row in inner:
            if id(row) not in used_inner:
                objects.append(object_row(index, "spheres", row, None))
                index += 1

    return objects, inner + outer


def anchored_pellet_outer(gray, anchors, min_radius_px, max_radius_px, nm_per_px, overlay, ignored_regions, exclude_edges):
    measurements = []
    window_radius = max(12, int(round(max_radius_px * 0.86)))
    for anchor in anchors:
        center_x = int(round(anchor["center_x"]))
        center_y = int(round(anchor["center_y"]))
        x1 = max(0, center_x - window_radius)
        y1 = max(0, center_y - window_radius)
        x2 = min(gray.shape[1], center_x + window_radius)
        y2 = min(gray.shape[0], center_y + window_radius)
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        _, binary = cv2.threshold(patch, 175, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        label_count, labels, _, _ = cv2.connectedComponentsWithStats(binary)
        local_x = center_x - x1
        local_y = center_y - y1
        if not (0 <= local_x < labels.shape[1] and 0 <= local_y < labels.shape[0]):
            continue
        label = labels[local_y, local_x]
        if label == 0 or label_count <= label:
            continue

        mask = np.uint8(labels == label) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area <= 0:
            continue

        rect = cv2.minAreaRect(contour)
        (local_cx, local_cy), (width, height), angle = rect
        major_px = max(width, height)
        minor_px = min(width, height)
        if minor_px <= 0:
            continue
        radius_px = major_px / 2
        if not (min_radius_px <= radius_px <= max_radius_px * 1.15):
            continue

        global_cx = local_cx + x1
        global_cy = local_cy + y1
        bbox = (int(global_cx - major_px / 2), int(global_cy - major_px / 2), int(major_px), int(major_px))
        edge = touches_edge(bbox, gray.shape)
        if exclude_edges and edge:
            continue
        if any(overlap_ratio(bbox, region) > 0.2 for region in ignored_regions):
            continue

        box = cv2.boxPoints(rect)
        box[:, 0] += x1
        box[:, 1] += y1
        box = np.intp(box)
        cv2.drawContours(overlay, [box], -1, OUTER_COLOR, 2)
        measurements.append(flat_measurement(
            class_name=SIO2_CLASS,
            center_x=global_cx,
            center_y=global_cy,
            major_px=major_px,
            minor_px=minor_px,
            area_px=area,
            angle=angle,
            shape="elongated",
            confidence=0.7,
            nm_per_px=nm_per_px,
            flags=["edge"] if edge else [],
            contour=contour + np.array([[x1, y1]], dtype=contour.dtype),
        ))

    return measurements


def run_pellets(image, mode, au_min_px, au_max_px, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    inner = detect_au_contours(image, au_min_px, au_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings) if mode in ("au", "both") else []
    anchors = [row for row in inner if row.get("aspect_ratio", 1) >= 1.45] or inner
    outer = anchored_pellet_outer(gray, anchors, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges) if mode in ("sio2", "both") else []

    objects = []
    used_outer = set()
    index = 1
    for inner_measurement in inner:
        match, _ = nearest_measurement(
            (inner_measurement["center_x"], inner_measurement["center_y"]),
            [row for row in outer if id(row) not in used_outer],
            max(inner_measurement["radius_px"] * 1.4, 12)
        )
        if match:
            used_outer.add(id(match))
        objects.append(object_row(index, "pellets", inner_measurement, match))
        index += 1

    if mode == "sio2":
        for row in outer:
            objects.append(object_row(index, "pellets", None, row))
            index += 1
    elif mode == "both":
        for row in outer:
            if id(row) not in used_outer:
                objects.append(object_row(index, "pellets", None, row))
                index += 1

    return objects, inner + outer


def detect_sio2_generic(image, min_radius_px, max_radius_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    filter_settings = filter_settings or {}
    closed = sio2_mask(image, filter_settings.get("include_holes", False))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if watershed_enabled:
        split_contours = watershed_split_contours(closed, min_radius_px, max_radius_px, watershed_factor)
        if len(split_contours) > len(contours):
            measurements = contour_measurements(split_contours, SIO2_CLASS, min_radius_px, max_radius_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges, ["watershed_split"], "watershed", filter_settings)
        else:
            measurements = contour_measurements(contours, SIO2_CLASS, min_radius_px, max_radius_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges, filter_settings=filter_settings)
    else:
        measurements = contour_measurements(contours, SIO2_CLASS, min_radius_px, max_radius_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges, filter_settings=filter_settings)

    for row in hough_circle_measurements(gray, SIO2_CLASS, min_radius_px, max_radius_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges):
        if not is_duplicate(row, measurements):
            measurements.append(row)
    return measurements


def run_generic(image, mode, au_min_px, au_max_px, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    inner = detect_au_contours(image, au_min_px, au_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings) if mode in ("au", "both") else []
    outer = detect_sio2_generic(image, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings) if mode in ("sio2", "both") else []
    objects = []
    index = 1
    for row in inner:
        objects.append(object_row(index, "generic", row, None))
        index += 1
    for row in outer:
        objects.append(object_row(index, "generic", None, row))
        index += 1
    return objects, inner + outer


def run_decorated(image, mode, au_min_px, au_max_px, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled=False, watershed_factor=0.55, filter_settings=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    decorations = detect_au_contours(image, au_min_px, au_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings) if mode in ("au", "both") else []
    carriers = hough_circle_measurements(gray, SIO2_CLASS, sio2_min_px, sio2_max_px, nm_per_px, OUTER_COLOR, overlay, ignored_regions, exclude_edges) if mode in ("sio2", "both") else []
    if mode in ("sio2", "both"):
        for row in detect_sio2_generic(image, sio2_min_px, sio2_max_px, nm_per_px, overlay, ignored_regions, exclude_edges, watershed_enabled, watershed_factor, filter_settings):
            if not is_duplicate(row, carriers, factor=0.8):
                carriers.append(row)

    objects = []
    assigned_decorations = set()
    index = 1
    for carrier in carriers:
        radius_px = max(carrier.get("radius_px", 0), 1)
        inside = []
        for decoration in decorations:
            dx = decoration["center_x"] - carrier["center_x"]
            dy = decoration["center_y"] - carrier["center_y"]
            if math.hypot(dx, dy) <= radius_px * 1.05:
                inside.append(decoration)
                assigned_decorations.add(id(decoration))

        row = object_row(index, "decorated", None, carrier)
        row["pair_status"] = "decorated_carrier"
        row["decoration_count"] = len(inside)
        projected_area = math.pi * max(carrier.get("major_axis", 0) / 2, 1e-6) * max(carrier.get("minor_axis", 0) / 2, 1e-6)
        row["decoration_density_per_1000_nm2"] = (len(inside) / projected_area) * 1000 if projected_area > 0 else 0
        row["mean_decoration_diameter"] = sum(item["diameter"] for item in inside) / len(inside) if inside else 0
        row["flags"] = sorted({flag for flag in row["flags"] if flag != "unpaired_inner"})
        if inside:
            row["review_status"] = "ready" if row["confidence_score"] >= 0.7 else "needs_review"
        else:
            row["review_status"] = "needs_review"
            row["flags"] = sorted(set(row["flags"] + ["no_decorations_detected"]))
        objects.append(row)
        index += 1

    if mode in ("au", "both"):
        for decoration in decorations:
            if mode == "au" or id(decoration) not in assigned_decorations:
                objects.append(object_row(index, "decorated", decoration, None, ["unassigned_decoration"]))
                index += 1

    return objects, decorations + carriers


def run_ai_segmentation(
    image,
    mode,
    shape_preset,
    au_min_px,
    au_max_px,
    sio2_min_px,
    sio2_max_px,
    nm_per_px,
    overlay,
    ignored_regions,
    exclude_edges,
    filter_settings=None,
    backend_name="ai",
    model_path="",
    ai_confidence=0.25,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
    backend=None,
    auto_imgsz=False,
    unset_limits=(),
    backend_factory=get_backend,
):
    """Run AI or hybrid instance segmentation through the Corpus measurement contract.

    Limits named in ``unset_limits`` were not chosen by the user and do not apply to
    proposals of the model. They still apply when hybrid falls back to the classical method.
    """
    filter_settings = dict(filter_settings or {})
    if backend is None:
        backend = backend_factory(
            backend_name,
            model_path=model_path,
            confidence_threshold=ai_confidence,
            apply_cleanup=apply_cleanup,
            opening_fraction=opening_fraction,
            auto_imgsz=auto_imgsz,
        )
    result = backend.predict(image)
    from_model = not result.metadata.get("fallback_used", False)
    if from_model:
        au_min_px = 0 if "au_min_radius" in unset_limits else au_min_px
        au_max_px = math.inf if "au_max_radius" in unset_limits else au_max_px
        sio2_min_px = 0 if "sio2_min_radius" in unset_limits else sio2_min_px
        sio2_max_px = math.inf if "sio2_max_radius" in unset_limits else sio2_max_px
        for name in ("min_circularity", "max_circularity", "min_elongation", "max_elongation"):
            if name in unset_limits:
                filter_settings[name] = 0 if name.startswith("min") else math.inf

    inner_contours = []
    outer_contours = []
    classes = result.classes or ["particle"] * len(result.contours)
    for contour, label in zip(result.contours, classes, strict=True):
        if label == "Au_core":
            inner_contours.append(contour)
        elif label == "SiO2_outer":
            outer_contours.append(contour)
        else:
            if mode == "sio2":
                outer_contours.append(contour)
            else:
                inner_contours.append(contour)

    inner = (
        contour_measurements(
            inner_contours,
            AU_CLASS,
            au_min_px,
            au_max_px,
            nm_per_px,
            INNER_COLOR,
            overlay,
            ignored_regions,
            exclude_edges,
            measurement_flags=["ai_proposal"],
            separation_method=result.method,
            filter_settings=filter_settings,
            image_shape=image.shape,
            backend=result.backend,
            keep_irregular=from_model,
        )
        if mode in ("au", "both") and inner_contours
        else []
    )
    outer = (
        contour_measurements(
            outer_contours,
            SIO2_CLASS,
            sio2_min_px,
            sio2_max_px,
            nm_per_px,
            OUTER_COLOR,
            overlay,
            ignored_regions,
            exclude_edges,
            measurement_flags=["ai_proposal"],
            separation_method=result.method,
            filter_settings=filter_settings,
            image_shape=image.shape,
            backend=result.backend,
            keep_irregular=from_model,
        )
        if mode in ("sio2", "both") and outer_contours
        else []
    )

    objects = []
    used_inner = set()
    index = 1
    for outer_measurement in outer:
        match, _ = nearest_measurement(
            (outer_measurement["center_x"], outer_measurement["center_y"]),
            [row for row in inner if id(row) not in used_inner],
            max(outer_measurement["radius_px"] * 0.9, 10),
        )
        if match:
            used_inner.add(id(match))
        row = object_row(index, shape_preset, match, outer_measurement, extra_flags=["ai_proposal"])
        if result.review_required:
            row["review_status"] = "needs_review"
        row["separation_method"] = result.method
        row["backend"] = result.backend
        objects.append(row)
        index += 1

    if mode == "au":
        for inner_measurement in inner:
            row = object_row(index, shape_preset, inner_measurement, None, extra_flags=["ai_proposal"])
            if result.review_required:
                row["review_status"] = "needs_review"
            row["separation_method"] = result.method
            row["backend"] = result.backend
            objects.append(row)
            index += 1
    elif mode == "both":
        for inner_measurement in inner:
            if id(inner_measurement) not in used_inner:
                row = object_row(index, shape_preset, inner_measurement, None, extra_flags=["ai_proposal"])
                if result.review_required:
                    row["review_status"] = "needs_review"
                row["separation_method"] = result.method
                row["backend"] = result.backend
                objects.append(row)
                index += 1

    return objects, inner + outer, result


_CLASSICAL_RUNNERS = {
    "spheres": run_spheres,
    "pellets": run_pellets,
    "decorated": run_decorated,
    "generic": run_generic,
}


def _calibrate(image, settings):
    """``(nm_per_px, selected_scale, candidates, ignored_regions)`` for the chosen units."""
    if settings.units == "px":
        # One "unit" is one pixel. The record says so and leaves nm_per_px empty.
        selected = {"x": "", "y": "", "width_px": None, "height_px": "", "method": "none", "confidence": 0.0}
        return 1.0, selected, collect_scale_candidates(image), []
    if settings.units != "nm":
        raise CorpusError(f"units must be 'nm' or 'px', got {settings.units!r}.")
    return resolve_scale(
        image, settings.scale, settings.manual_scale_px, parse_scale_line(settings.manual_scale_line)
    )


def _decorated_in_pixels(objects, summary):
    """Rename the surface density, whose name states its unit."""
    for row in objects:
        if "decoration_density_per_1000_nm2" in row:
            row["decoration_density_per_1000_px2"] = row.pop("decoration_density_per_1000_nm2")
    if summary:
        summary["mean_decoration_density_per_1000_px2"] = summary.pop("mean_decoration_density_per_1000_nm2")
    return summary


def measure(image, image_path, settings, *, backend=None, ai_runner=None):
    """Measure one decoded BGR ``image`` and return a :class:`MeasurementRun`.

    ``image_path`` is only read to compute the checksum in the fingerprint.
    ``backend`` is an already loaded segmentation backend, so that a batch loads the
    model once. ``processed_image_path`` and ``measurements_path`` are left empty in
    the record for the caller to fill in, because this function writes nothing.
    """
    in_pixels = settings.units == "px"
    filter_settings = clamp_filter_settings(vars(settings))
    exclude_edges = parse_bool(settings.exclude_edges)
    watershed_enabled = resolve_watershed(settings.watershed, settings.shape_preset)
    nm_per_px, selected_scale, scale_candidates, ignored_regions = _calibrate(image, settings)
    overlay = image.copy()

    limits_px = [
        value / nm_per_px
        for value in (settings.au_min_radius, settings.au_max_radius, settings.sio2_min_radius, settings.sio2_max_radius)
    ]

    active_backend = "classical"
    review_required = False
    model_version = ""
    backend_metadata = {}
    limits_not_applied = []
    separation_method = "watershed" if watershed_enabled else "contour/hough"
    uses_model = settings.backend in ("ai", "hybrid")

    if uses_model:
        extra = {} if backend is None else {"backend": backend}
        objects, class_measurements, seg_result = (ai_runner or run_ai_segmentation)(
            image,
            settings.mode,
            settings.shape_preset,
            *limits_px,
            nm_per_px,
            overlay,
            ignored_regions,
            exclude_edges,
            filter_settings=filter_settings,
            backend_name=settings.backend,
            model_path=settings.model,
            ai_confidence=settings.ai_confidence,
            apply_cleanup=not settings.no_mask_cleanup,
            opening_fraction=settings.cleanup_opening_fraction,
            auto_imgsz=not settings.no_auto_image_size,
            unset_limits=settings.unset_limits,
            **extra,
        )
        active_backend = seg_result.backend
        review_required = seg_result.review_required
        model_version = seg_result.model_version
        backend_metadata = seg_result.metadata
        separation_method = seg_result.method
        if not backend_metadata.get("fallback_used", False):
            limits_not_applied = sorted(settings.unset_limits)
    else:
        runner = _CLASSICAL_RUNNERS.get(settings.shape_preset, run_generic)
        objects, class_measurements = runner(
            image, settings.mode, *limits_px, nm_per_px, overlay, ignored_regions, exclude_edges,
            watershed_enabled, settings.watershed_min_distance_factor, filter_settings,
        )

    draw_review_markers(overlay, objects)
    if filter_settings["review_view"] == "numbered":
        draw_review_labels(overlay, objects)

    fingerprint_settings = {
        "mode": settings.mode,
        "shape_preset": settings.shape_preset,
        "scale_nm": settings.scale,
        "manual_scale_px": settings.manual_scale_px,
        "manual_scale_line": settings.manual_scale_line,
        "exclude_edges": exclude_edges,
        "watershed": watershed_enabled,
        "watershed_min_distance_factor": settings.watershed_min_distance_factor,
        "au_min_radius": settings.au_min_radius,
        "au_max_radius": settings.au_max_radius,
        "sio2_min_radius": settings.sio2_min_radius,
        "sio2_max_radius": settings.sio2_max_radius,
        **filter_settings,
        "units": settings.units,
        "backend": active_backend,
    }
    if uses_model:
        fingerprint_settings.update({
            "model": model_version or settings.model,
            "model_sha256": backend_metadata.get("model_sha256", ""),
            "ai_confidence": settings.ai_confidence,
            "iou_threshold": backend_metadata.get("iou_threshold"),
            "imgsz_requested": backend_metadata.get("imgsz_requested"),
            "auto_image_size": not settings.no_auto_image_size,
            "mask_cleanup": not settings.no_mask_cleanup,
            "cleanup_opening_fraction": settings.cleanup_opening_fraction,
            "device": backend_metadata.get("device", ""),
            "limits_not_applied": limits_not_applied,
        })

    warnings = build_warnings(image, objects, selected_scale)
    decorated = summarize_decorated(objects)
    if in_pixels:
        decorated = _decorated_in_pixels(objects, decorated)

    payload = {
        "ok": True,
        "mode": settings.mode,
        "shape_preset": settings.shape_preset,
        "exclude_edges": exclude_edges,
        "watershed": watershed_enabled,
        "separation_method": separation_method,
        "analysis_settings": {
            "ui_mode": settings.ui_mode,
            "measurement_mode": settings.mode,
            "shape_preset": settings.shape_preset,
            "scale_nm": settings.scale,
            "histogram_bin_width": settings.histogram_bin_width,
            "review_view": settings.review_view,
            "backend": active_backend,
            "model": settings.model,
            "ai_confidence": settings.ai_confidence,
            "mask_cleanup": not settings.no_mask_cleanup,
            "cleanup_opening_fraction": settings.cleanup_opening_fraction,
            "auto_image_size": not settings.no_auto_image_size,
        },
        "filter_settings": filter_settings,
        "limits_not_applied": limits_not_applied,
        "corpus_version": CORPUS_VERSION,
        "segmentation_backend": active_backend,
        "review_required": review_required,
        "model_version": model_version,
        "backend_metadata": backend_metadata,
        "run_fingerprint": run_fingerprint(image_path, fingerprint_settings, CORPUS_VERSION),
        "processed_image_path": None,
        "measurements_path": None,
        "nm_per_px": None if in_pixels else nm_per_px,
        "scale_bar_px": selected_scale["width_px"],
        "selected_scale": selected_scale,
        "scale_candidates": scale_candidates,
        "histogram_bin_width": settings.histogram_bin_width,
        "measurements": objects,
        "class_measurements": class_measurements,
        "summary": summarize_class_measurements(class_measurements),
        "object_summary": summarize_objects(objects),
        "normality_report": build_normality_report(objects, class_measurements),
        "manual_edits": [],
        "decorated_particle_metrics": decorated,
        "warnings": warnings,
    }
    return MeasurementRun(payload=payload, overlay=overlay)
