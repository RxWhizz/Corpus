"""Preset size and shape limits must not discard what a trained model proposes."""

import cv2
import numpy as np
import pytest

import measurement_modes
from corpus.measurement.particles import contour_measurements
from corpus.segmentation import SegmentationResult

ALL_LIMITS = set(measurement_modes.LIMIT_DEFAULTS)
# The limits of the rods preset, in nm. A 40 nm core with a 72 nm shell falls outside them.
RODS = ["--au-min-radius", "25", "--au-max-radius", "35", "--sio2-min-radius", "40", "--sio2-max-radius", "45",
        "--min-elongation", "1.4", "--max-elongation", "8"]


def _ellipse(center, axes):
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)


class _FixedBackend:
    def __init__(self, contours, classes, fallback=False):
        self.result = SegmentationResult(
            contours=contours, classes=classes, backend="hybrid" if fallback else "ai", method="fixed",
            review_required=True, metadata={"fallback_used": fallback},
        )

    def predict(self, _image):
        return self.result


def _run(unset_limits, fallback=False, au=(25, 35), sio2=(40, 45), contours=None, classes=None):
    image = np.full((240, 240, 3), 220, dtype=np.uint8)
    contours = contours or [_ellipse((120, 120), (20, 7)), _ellipse((120, 120), (36, 30))]
    objects, _, _ = measurement_modes.run_ai_segmentation(
        image, "both", "pellets", *au, *sio2, 1.0, image.copy(), [], True,
        filter_settings={"min_circularity": 0.15, "max_circularity": 1, "min_elongation": 1.4, "max_elongation": 8},
        backend=_FixedBackend(contours, classes or ["Au_core", "SiO2_outer"], fallback), unset_limits=unset_limits,
    )
    return objects


def test_preset_limits_do_not_discard_ai_proposals():
    objects = _run(ALL_LIMITS)
    assert [row["pair_status"] for row in objects] == ["paired"]


def test_limits_chosen_by_the_user_still_apply():
    assert _run(set()) == []
    core_only = _run(ALL_LIMITS - {"sio2_min_radius"})
    assert len(core_only) == 1
    assert core_only[0]["pair_status"] != "paired"


def test_hybrid_fallback_keeps_the_preset_limits():
    assert _run(ALL_LIMITS, fallback=True) == []


def _notched_square():
    # Neither round nor elongated for the classical method.
    points = [(80, 80), (160, 80), (160, 100), (100, 100), (100, 118), (160, 118), (160, 140), (80, 140)]
    return np.array(points, dtype=np.int32).reshape(-1, 1, 2)


def test_irregular_ai_proposal_is_kept_and_flagged():
    objects = _run(ALL_LIMITS, contours=[_notched_square()], classes=["SiO2_outer"])
    assert len(objects) == 1
    assert "irregular_shape" in objects[0]["flags"]


def test_classical_detection_still_drops_irregular_contours():
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    args = ([_notched_square()], "SiO2_carrier", 1, 500, 1.0, (0, 0, 255), image, [], True)
    assert contour_measurements(*args) == []
    assert len(contour_measurements(*args, keep_irregular=True)) == 1


def _parse(monkeypatch, *flags):
    monkeypatch.setattr("sys.argv", ["app", "--image", "a.png", "--scale", "50", *flags])
    return measurement_modes.parse_args()


def test_limits_left_out_of_the_command_line_count_as_unset(monkeypatch):
    args = _parse(monkeypatch, "--au-max-radius", "30")
    assert args.au_max_radius == 30
    assert (args.au_min_radius, args.sio2_max_radius, args.max_elongation) == (1, 500, 999)
    assert args.unset_limits == ALL_LIMITS - {"au_max_radius"}


def test_interface_marks_the_limits_that_come_from_the_preset(monkeypatch):
    explicit = {"au_min_radius", "au_max_radius", "sio2_min_radius", "sio2_max_radius", "min_elongation", "max_elongation"}
    assert _parse(monkeypatch, *RODS).unset_limits == ALL_LIMITS - explicit
    args = _parse(monkeypatch, *RODS, "--preset-limits", "au_min_radius, sio2_max_radius")
    assert {"au_min_radius", "sio2_max_radius"} <= args.unset_limits
    assert args.au_min_radius == 25  # the value is kept: hybrid may fall back to the classical method


def test_unknown_preset_limit_is_rejected(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, "--preset-limits", "radius")
    assert "unknown limit" in capsys.readouterr().err


def test_main_forwards_the_unset_limits(monkeypatch, tmp_path):
    seen = {}

    def fake_run(*_args, **kwargs):
        seen.update(kwargs)
        raise SystemExit("stop")

    image = tmp_path / "tem.png"
    cv2.imwrite(str(image), np.full((64, 64, 3), 220, dtype=np.uint8))
    monkeypatch.setattr(measurement_modes, "run_ai_segmentation", fake_run)
    monkeypatch.setattr("sys.argv", ["app", "--image", str(image), "--scale", "50", "--manual-scale-px", "50",
                                     "--backend", "ai", "--sio2-min-radius", "5"])
    with pytest.raises(SystemExit, match="stop"):
        measurement_modes.main()
    assert seen["unset_limits"] == ALL_LIMITS - {"sio2_min_radius"}
