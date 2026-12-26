"""Tests for YOLOSegBackend, HybridBackend, bbox-clip diagnostics, and CLI integration."""

import types

import cv2
import numpy as np
import pytest

import measurement_modes
from corpus.errors import CorpusError
from corpus.segmentation import (
    HybridBackend,
    SegmentationResult,
    YOLOSegBackend,
    available_backends,
    contour_bbox_clip_fraction,
    get_backend,
    reduced_imgsz,
)


def _disc_mask(shape, center, radius):
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.circle(canvas, center, radius, 1, cv2.FILLED)
    return canvas.astype(np.float32)


class _FakeYOLO:
    def __init__(self, masks, cls_ids, confs, boxes, names=None):
        self._masks = masks
        self._cls_ids = cls_ids
        self._confs = confs
        self._boxes = boxes
        self.names = names or {0: "Au_core", 1: "SiO2_outer"}
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append(kwargs)
        if not self._masks:
            return [types.SimpleNamespace(masks=None, boxes=None, names=self.names)]
        masks_obj = types.SimpleNamespace(data=np.stack(self._masks, axis=0))
        boxes_obj = types.SimpleNamespace(
            cls=np.asarray(self._cls_ids, dtype=np.float32),
            conf=np.asarray(self._confs, dtype=np.float32),
            xyxy=np.asarray(self._boxes, dtype=np.float32),
        )
        return [types.SimpleNamespace(masks=masks_obj, boxes=boxes_obj, names=self.names)]


def test_ai_and_hybrid_backends_are_registered():
    names = available_backends()
    assert "ai" in names
    assert "hybrid" in names
    assert isinstance(get_backend("ai"), YOLOSegBackend)
    assert isinstance(get_backend("hybrid"), HybridBackend)


def test_yolo_backend_requires_model_path_on_predict():
    image = np.full((128, 128, 3), 220, dtype=np.uint8)
    with pytest.raises(CorpusError, match="model_path"):
        YOLOSegBackend().predict(image)


def test_yolo_backend_applies_mask_cleanup_and_records_provenance():
    image = np.full((200, 200, 3), 220, dtype=np.uint8)
    core = _disc_mask((200, 200), (100, 100), 18)
    outer = _disc_mask((200, 200), (100, 100), 40)
    # Add a detached loose fragment on a neighbour to verify clean_instance_mask drops it.
    outer_with_fragment = np.maximum(outer, _disc_mask((200, 200), (175, 175), 6))

    fake = _FakeYOLO(
        masks=[core, outer_with_fragment],
        cls_ids=[0, 1],
        confs=[0.95, 0.91],
        boxes=[[82, 82, 118, 118], [60, 60, 181, 181]],
    )
    backend = YOLOSegBackend(model=fake, apply_cleanup=True, opening_fraction=0.2)
    result = backend.predict(image)

    assert isinstance(result, SegmentationResult)
    assert result.backend == "ai"
    assert result.method == "yolo_seg+cleanup"
    assert result.review_required is True
    assert result.review_status == "needs_review"
    assert result.classes == ["Au_core", "SiO2_outer"]
    assert len(result.contours) == 2
    assert result.metadata["apply_cleanup"] is True
    assert result.metadata["masks_modified_by_cleanup"] >= 1
    assert fake.calls[0]["retina_masks"] is True

    # Cleaned outer contour should stay near the main 40-px radius particle, not include the fragment.
    outer_area = cv2.contourArea(result.contours[1])
    assert outer_area == pytest.approx(np.pi * 40**2, rel=0.08)


def test_bbox_clip_fraction_detects_box_cropped_masks():
    # A square aligned with its own interior bbox has ~100% clipped vertices.
    square = np.zeros((200, 200), dtype=np.uint8)
    square[50:110, 50:110] = 255
    contours, _ = cv2.findContours(square, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    clipped = contour_bbox_clip_fraction(contours[0], [50, 50, 109, 109], square.shape)
    assert clipped > 0.9

    # A circle inside a generous bbox has very low clip fraction.
    circle = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(circle, (100, 100), 30, 255, cv2.FILLED)
    contours, _ = cv2.findContours(circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    unclipped = contour_bbox_clip_fraction(contours[0], [50, 50, 150, 150], circle.shape)
    assert unclipped < 0.05


def test_hybrid_backend_falls_back_to_classical_when_ai_returns_empty(single_particle):
    empty_model = _FakeYOLO(masks=[], cls_ids=[], confs=[], boxes=[])
    hybrid = HybridBackend(model=empty_model)
    result = hybrid.predict(single_particle["image"])

    assert result.backend == "hybrid"
    assert result.review_required is True
    assert result.review_status == "needs_review"
    assert result.metadata["fallback_used"] is True
    assert len(result.contours) == 1


def test_run_ai_segmentation_pairs_core_and_shell_with_review_required():
    image = np.full((240, 240, 3), 220, dtype=np.uint8)
    overlay = image.copy()
    core = _disc_mask((240, 240), (120, 120), 20)
    outer = _disc_mask((240, 240), (120, 120), 40)
    fake = _FakeYOLO(
        masks=[core, outer],
        cls_ids=[0, 1],
        confs=[0.96, 0.93],
        boxes=[[95, 95, 145, 145], [75, 75, 165, 165]],
    )
    backend = YOLOSegBackend(model=fake, apply_cleanup=True)
    objects, flat, result = measurement_modes.run_ai_segmentation(
        image=image,
        mode="both",
        shape_preset="spheres",
        au_min_px=5,
        au_max_px=60,
        sio2_min_px=15,
        sio2_max_px=90,
        nm_per_px=0.5,
        overlay=overlay,
        ignored_regions=[],
        exclude_edges=True,
        backend=backend,
    )

    assert result.review_required is True
    assert len(objects) == 1
    assert len(flat) == 2
    obj = objects[0]
    assert obj["pair_status"] == "paired"
    assert obj["review_status"] == "needs_review"
    assert obj["backend"] == "ai"
    assert "ai_proposal" in obj["flags"]
    assert obj["inner_major_axis"] == pytest.approx(20.0, rel=0.1)
    assert obj["outer_major_axis"] == pytest.approx(40.0, rel=0.1)
    assert obj["shell_thickness_estimate"] == pytest.approx(10.0, rel=0.15)


class _SizedYOLO(_FakeYOLO):
    """Returns a cropped outline at full size and the whole particle when the image is reduced."""

    def __init__(self, radius, full_size_only=False):
        super().__init__([], [], [], [])
        self.radius = radius
        self.full_size_only = full_size_only

    def predict(self, image, **kwargs):
        full = kwargs["imgsz"] == 1024
        outer = _disc_mask(image.shape[:2], (400, 400), self.radius)
        if full:
            outer[400 + int(self.radius * 0.8) :] = 0
        self._masks = [] if self.full_size_only and not full else [_disc_mask(image.shape[:2], (400, 400), 40), outer]
        self._cls_ids, self._confs, self._boxes = [0, 1], [0.9, 0.9], [[360, 360, 440, 440], [0, 0, 800, 800]]
        return super().predict(image, **kwargs)


@pytest.mark.parametrize(
    ("diameter", "expected"),
    [(None, 1024), (100, 1024), (400, 1024), (401, 832), (600, 640), (900, 416), (1024, 320), (5000, 320)],
)
def test_reduced_imgsz_only_shrinks_images_with_large_particles(diameter, expected):
    assert reduced_imgsz(diameter, (1024, 700)) == expected


def test_auto_size_measures_a_large_particle_whole():
    image = np.full((800, 800, 3), 220, dtype=np.uint8)
    fake = _SizedYOLO(radius=300)
    result = YOLOSegBackend(model=fake, auto_imgsz=True).predict(image)
    assert [call["imgsz"] for call in fake.calls] == [1024, 512]
    assert result.metadata["imgsz"] == 512
    assert result.metadata["auto_imgsz"] is True
    assert cv2.contourArea(result.contours[1]) == pytest.approx(np.pi * 300**2, rel=0.02)


def test_auto_size_leaves_small_particles_at_full_size():
    fake = _SizedYOLO(radius=60)
    result = YOLOSegBackend(model=fake, auto_imgsz=True).predict(np.zeros((800, 800, 3), dtype=np.uint8))
    assert [call["imgsz"] for call in fake.calls] == [1024]
    assert result.metadata["imgsz"] == 1024


def test_auto_size_is_opt_in_for_the_backend():
    fake = _SizedYOLO(radius=300)
    result = YOLOSegBackend(model=fake).predict(np.zeros((800, 800, 3), dtype=np.uint8))
    assert len(fake.calls) == 1
    assert result.metadata["auto_imgsz"] is False


def test_auto_size_keeps_the_first_pass_when_the_reduced_one_finds_nothing():
    fake = _SizedYOLO(radius=300, full_size_only=True)
    result = YOLOSegBackend(model=fake, auto_imgsz=True).predict(np.zeros((800, 800, 3), dtype=np.uint8))
    assert len(fake.calls) == 2
    assert len(result.contours) == 2
    assert result.metadata["imgsz"] == 1024


def test_hybrid_backend_forwards_auto_size():
    fake = _SizedYOLO(radius=300)
    result = HybridBackend(model=fake, auto_imgsz=True).predict(np.zeros((800, 800, 3), dtype=np.uint8))
    assert result.metadata["imgsz"] == 512


@pytest.mark.parametrize(("flags", "expected"), [([], True), (["--no-auto-image-size"], False)])
def test_app_uses_auto_size_unless_it_is_turned_off(monkeypatch, tmp_path, flags, expected):
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit("stop")

    image = tmp_path / "tem.png"
    cv2.imwrite(str(image), np.full((64, 64, 3), 220, dtype=np.uint8))
    monkeypatch.setattr(measurement_modes, "run_ai_segmentation", fake_run)
    monkeypatch.setattr("sys.argv", ["app", "--image", str(image), "--scale", "50", "--manual-scale-px", "50", "--backend", "ai", *flags])
    with pytest.raises(SystemExit, match="stop"):
        measurement_modes.main()
    assert seen["auto_imgsz"] is expected


@pytest.mark.parametrize("backend_class", [YOLOSegBackend, HybridBackend])
def test_repeated_detections_use_the_validated_overlap(backend_class):
    fake = _SizedYOLO(radius=300)
    result = backend_class(model=fake, auto_imgsz=True).predict(np.zeros((800, 800, 3), dtype=np.uint8))
    assert [call["iou"] for call in fake.calls] == [0.65, 0.65]
    assert result.metadata["iou_threshold"] == 0.65


def test_app_leaves_the_overlap_to_the_backend(monkeypatch):
    seen = {}

    def fake_get_backend(_name, **kwargs):
        seen.update(kwargs)
        raise SystemExit("stop")

    monkeypatch.setattr(measurement_modes, "get_backend", fake_get_backend)
    with pytest.raises(SystemExit, match="stop"):
        measurement_modes.run_ai_segmentation(np.zeros((8, 8, 3), np.uint8), *[None] * 10)
    assert "iou_threshold" not in seen
