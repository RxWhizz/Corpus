"""Shared data for the tests of the API, the ``corpus`` command and the MCP server."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "Examples" / "demo_dataset"
IMAGES = DEMO / "images"
SPHERES = IMAGES / "demo_001_core_shell_spheres.png"

#: Options for demo_001, whose printed bar is 100 nm long and 100 px wide.
SPHERES_OPTIONS = {
    "scale_nm": 100, "scale_px": 100, "shape_preset": "spheres", "mode": "both",
    "core_radius_nm": (5, 40), "outer_radius_nm": (30, 90),
}


class FakeYOLO:
    """Stands in for ``ultralytics.YOLO``: one core inside one outer contour, and counts its calls."""

    names = {0: "Au_core", 1: "SiO2_outer"}
    device = "cpu"

    def __init__(self, empty=False):
        self.empty = empty
        self.calls = 0

    def predict(self, image, **_kwargs):
        self.calls += 1
        height, width = image.shape[:2]
        masks = []
        for radius in () if self.empty else (30, 60):
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(mask, (width // 2, height // 2), radius, 1, -1)
            masks.append(mask)

        class Boxes:
            cls = np.array([0, 1])
            conf = np.array([0.9, 0.8])
            xyxy = np.array([[width // 2 - r, height // 2 - r, width // 2 + r, height // 2 + r] for r in (30, 60)])

        class Masks:
            data = np.array(masks)

        class Result:
            boxes = Boxes()

        Result.masks = Masks() if masks else None
        Result.names = self.names
        return [Result()]
