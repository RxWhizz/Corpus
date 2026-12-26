"""Image reading that tolerates the formats microscopes actually emit."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from corpus.errors import ImageReadError, LimitExceededError

__all__ = ["IMAGE_EXTENSIONS", "ImageLimits", "image_header", "load_image", "read_image", "read_image_or_raise"]

#: Formats accepted by the API. The older entry points read whatever OpenCV or Pillow can.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass(frozen=True)
class ImageLimits:
    """Largest image accepted. The pixel count is read from the header, before decoding."""

    max_file_bytes: int = 500 * 1024 * 1024
    max_pixels: int = 100_000_000


def read_image(image_path):
    """BGR image, or ``None`` when neither OpenCV nor Pillow can decode it.

    OpenCV is tried first; Pillow covers the 16-bit and palletised TIFFs that
    ``cv2.imread`` returns ``None`` for.
    """
    image = cv2.imread(str(image_path))
    if image is not None:
        return image

    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        pil_image = Image.open(image_path).convert("RGB")
    except Exception:
        return None

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def read_image_or_raise(image_path):
    """Like :func:`read_image` but raises :class:`ImageReadError`."""
    image = read_image(image_path)
    if image is None:
        raise ImageReadError(f"Could not read image: {image_path}")
    return image


def image_header(path, limits=None):
    """Format, size and pixel type of an image file, checked against ``limits`` without decoding it."""
    from PIL import Image

    limits = limits or ImageLimits()
    path = Path(path)
    if not path.is_file():
        raise ImageReadError(f"Image not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ImageReadError(f"Unsupported image type {path.suffix!r}. Use one of: {', '.join(IMAGE_EXTENSIONS)}.")
    size = path.stat().st_size
    if size > limits.max_file_bytes:
        raise LimitExceededError(f"{path.name} has {size} bytes; the limit is {limits.max_file_bytes}.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                width, height = image.size
                header = {
                    "format": image.format,
                    "width": width,
                    "height": height,
                    "pixel_type": image.mode,
                    "frames": int(getattr(image, "n_frames", 1)),
                    "file_bytes": size,
                }
    except Image.DecompressionBombError as error:
        raise LimitExceededError(f"{path.name} is too large to be decoded safely.") from error
    except Exception as error:
        raise ImageReadError(f"{path.name} is not a readable image.") from error
    if width * height > limits.max_pixels:
        raise LimitExceededError(f"{path.name} has {width * height} pixels; the limit is {limits.max_pixels}.")
    return header


def load_image(path, limits=None):
    """``(BGR image, header)`` of a file within ``limits``."""
    header = image_header(path, limits)
    return read_image_or_raise(path), header
