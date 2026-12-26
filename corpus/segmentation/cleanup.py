"""Clean-up of instance masks proposed by a model, before measuring them.

A segmentation network can return, for one particle, the particle itself plus
loose fragments on a neighbour or a thin bridge towards it. Both inflate the
area, and therefore the equivalent diameter. The functions here keep the main
body of each mask and never invent area outside it, apart from filling holes.
"""

import cv2
import numpy as np

__all__ = ["DEFAULT_OPENING_FRACTION", "largest_component", "fill_holes", "clean_instance_mask"]

#: Chosen on the validation images of ``union_v10``. At 0.3 the opening starts
#: to erase the thinnest nanorod cores.
DEFAULT_OPENING_FRACTION = 0.2


def _as_uint8(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D array.")
    return (mask > 0).astype(np.uint8)


def largest_component(mask):
    """Keep only the largest connected region of ``mask`` (boolean result)."""
    binary = _as_uint8(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    if count <= 1:
        return binary.astype(bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def fill_holes(mask):
    """Fill the regions of background fully enclosed by ``mask``."""
    binary = _as_uint8(mask)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def clean_instance_mask(mask, opening_fraction=DEFAULT_OPENING_FRACTION):
    """Main body of one instance mask, without holes, fragments or thin bridges.

    ``opening_fraction`` is the diameter of the opening disc relative to the
    equivalent diameter of the main region; ``0`` disables the opening. The
    image border is replicated so particles cut by it are not eroded there.
    An opening that would erase the particle is discarded.
    """
    if not 0 <= opening_fraction < 1:
        raise ValueError("opening_fraction must be in [0, 1).")
    main = fill_holes(largest_component(mask))
    area = int(main.sum())
    if not area or not opening_fraction:
        return main
    radius = int(round(opening_fraction * np.sqrt(4 * area / np.pi) / 2))
    if radius < 1:
        return main
    rows, cols = np.flatnonzero(main.any(axis=1)), np.flatnonzero(main.any(axis=0))
    window = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    crop = main[window].astype(np.uint8)
    pad = 2 * radius + 1
    sides = [
        (pad, cv2.BORDER_REPLICATE if at_edge else cv2.BORDER_CONSTANT)
        for at_edge in (rows[0] == 0, rows[-1] == main.shape[0] - 1, cols[0] == 0, cols[-1] == main.shape[1] - 1)
    ]
    padded = crop
    for index, (width, border) in enumerate(sides):
        widths = [width if side == index else 0 for side in range(4)]
        padded = cv2.copyMakeBorder(padded, *widths, border, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    opened = opened[pad:-pad, pad:-pad]
    if not opened.any():
        return main
    result = np.zeros_like(main)
    result[window] = largest_component(opened)
    return result
