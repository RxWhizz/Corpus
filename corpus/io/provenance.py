"""Run provenance: checksums and a fingerprint for reproducibility.

Two runs that share a ``run_fingerprint`` were given the same image bytes and
the same settings. With the classical method they must produce the same
measurements, which turns "Corpus is reproducible" from a claim into something a
test can assert. With a model the fingerprint gives traceability, not
determinism: a GPU, another driver or another PyTorch version can change the
result slightly, which is why :func:`environment_info` is recorded next to it.
"""

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

__all__ = [
    "FINGERPRINT_SCHEMA",
    "environment_info",
    "file_sha256",
    "run_fingerprint",
    "settings_fingerprint",
]

#: Settings that actually change the numbers. Presentation-only options such as
#: ``review_view`` are deliberately excluded so a display change is not
#: mistaken for a different measurement.
FINGERPRINT_KEYS = (
    "mode",
    "shape_preset",
    "scale_nm",
    "manual_scale_px",
    "manual_scale_line",
    "exclude_edges",
    "watershed",
    "watershed_min_distance_factor",
    "au_min_radius",
    "au_max_radius",
    "sio2_min_radius",
    "sio2_max_radius",
    "contrast_strategy",
    "manual_threshold_min",
    "manual_threshold_max",
    "min_circularity",
    "max_circularity",
    "min_elongation",
    "max_elongation",
    "include_holes",
)

#: Version of the list below. Classical runs in nanometres keep the original list,
#: without a version, so their fingerprints still match the ones of Corpus 1.0 and 1.1.
FINGERPRINT_SCHEMA = 2

#: Added since 1.2 to runs that use a model or that are measured in pixels. Earlier
#: versions left them out, so two AI runs with different thresholds shared a fingerprint.
#: The device is included as requested; the one actually used is in the run record.
EXTENDED_FINGERPRINT_KEYS = (
    "units",
    "backend",
    "model",
    "model_sha256",
    "ai_confidence",
    "iou_threshold",
    "imgsz_requested",
    "auto_image_size",
    "mask_cleanup",
    "cleanup_opening_fraction",
    "device",
    "limits_not_applied",
)


def _needs_extended_keys(settings):
    return settings.get("backend") in ("ai", "hybrid") or settings.get("units") == "px"


def file_sha256(path, chunk_size=1 << 20):
    """SHA-256 of a file, streamed so large micrographs stay cheap."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def settings_fingerprint(settings):
    """SHA-256 over the measurement-relevant settings only."""
    canonical = {key: settings.get(key) for key in FINGERPRINT_KEYS if key in settings}
    if _needs_extended_keys(settings):
        canonical.update({key: settings.get(key) for key in EXTENDED_FINGERPRINT_KEYS if key in settings})
        canonical["fingerprint_schema"] = FINGERPRINT_SCHEMA
        if canonical.get("model_sha256"):
            # The same weights under another file name are the same model.
            canonical.pop("model", None)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_fingerprint(image_path, settings, corpus_version):
    """Combined image + settings + version identity for one measurement run."""
    fingerprint = {
        "corpus_version": corpus_version,
        "image_sha256": file_sha256(image_path),
        "settings_sha256": settings_fingerprint(settings),
    }
    if _needs_extended_keys(settings):
        fingerprint["settings_schema"] = FINGERPRINT_SCHEMA
    return fingerprint


def environment_info(include_ai=False):
    """Versions that can influence a result. Reads package metadata, imports nothing."""
    names = ["numpy", "opencv-python", "opencv-python-headless", "pillow"]
    if include_ai:
        names += ["torch", "torchvision", "ultralytics"]
    packages = {}
    for name in names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }
