"""Segmentation: contrast strategies, watershed separation, backend contract."""

from corpus.segmentation.backends import (
    ClassicalBackend,
    HybridBackend,
    ManualBackend,
    SegmentationBackend,
    SegmentationResult,
    YOLOSegBackend,
    available_backends,
    contour_bbox_clip_fraction,
    get_backend,
    reduced_imgsz,
)
from corpus.segmentation.binarize import (
    CONTRAST_STRATEGIES,
    particle_binary,
    sio2_mask,
    to_gray,
)
from corpus.segmentation.cleanup import DEFAULT_OPENING_FRACTION, clean_instance_mask, fill_holes, largest_component
from corpus.segmentation.watershed import watershed_split_contours

__all__ = [
    "CONTRAST_STRATEGIES",
    "ClassicalBackend",
    "DEFAULT_OPENING_FRACTION",
    "HybridBackend",
    "ManualBackend",
    "SegmentationBackend",
    "SegmentationResult",
    "YOLOSegBackend",
    "available_backends",
    "clean_instance_mask",
    "contour_bbox_clip_fraction",
    "fill_holes",
    "get_backend",
    "largest_component",
    "particle_binary",
    "reduced_imgsz",
    "sio2_mask",
    "to_gray",
    "watershed_split_contours",
]
