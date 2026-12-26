"""The segmentation backend contract (Workstream I1).

Corpus ships deterministic non-ML backends (:class:`ClassicalBackend`,
:class:`ManualBackend`) alongside optional ML backends
(:class:`YOLOSegBackend`, :class:`HybridBackend`) that import ``ultralytics``
lazily only when ``predict`` is invoked. Everything downstream consumes
:class:`SegmentationResult`, so swapping backends never breaks the measurement
contract.

The hybrid rule is enforced by data, not by convention -- every result carries
the ``backend`` that produced it, ``review_status``, and a ``review_required``
flag, so a measurement can always be traced back to how its mask was obtained::

    AI proposes -> Corpus displays -> researcher reviews -> accepted measurement
"""

import contextlib
import os
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from corpus.errors import ModelError
from corpus.io.provenance import file_sha256
from corpus.segmentation.binarize import particle_binary, sio2_mask, to_gray
from corpus.segmentation.cleanup import DEFAULT_OPENING_FRACTION, clean_instance_mask
from corpus.segmentation.watershed import watershed_split_contours

__all__ = [
    "SegmentationResult",
    "SegmentationBackend",
    "ClassicalBackend",
    "ManualBackend",
    "YOLOSegBackend",
    "HybridBackend",
    "available_backends",
    "get_backend",
    "contour_bbox_clip_fraction",
    "reduced_imgsz",
]

#: Chosen on the validation images of ``union_v10`` (docs/entrenamiento-v10.md):
#: largest median outer diameter, in model-input pixels, that is still outlined well.
AUTO_IMGSZ_LIMIT_PX = 400
AUTO_IMGSZ_STEPS = (832, 640, 512, 416, 320)
#: Two detections of the same class overlapping more than this count as one particle.
#: Also chosen on the validation images of ``union_v10``.
DEFAULT_OVERLAP_IOU = 0.65


#: Ultralytics runs a model through state shared by the whole object, and Corpus swaps
#: ``sys.stdout`` around each call, so inference runs one image at a time per process.
_INFERENCE_LOCK = threading.Lock()


def _model_identity(model_path):
    """``(short version, full SHA-256)`` of a weights file; no hash if it does not exist."""
    if not model_path:
        return "", ""
    path = Path(model_path)
    if path.is_file():
        digest = file_sha256(path)
        return f"{path.name}:{digest[:8]}", digest
    return path.name, ""


def _class_names(names):
    return [str(name) for name in (names.values() if isinstance(names, dict) else names or [])]


def _canonical_class_name(raw_name):
    text = str(raw_name or "").strip()
    lowered = text.lower().replace("-", "_").replace(" ", "_")
    if lowered in {"au_core", "au", "core", "gold_core", "au_decorations"}:
        return "Au_core"
    if lowered in {"sio2_outer", "sio2", "outer", "shell", "silica_outer", "sio2_carrier"}:
        return "SiO2_outer"
    if lowered in {"particle", "nanoparticle"}:
        return "particle"
    return text or "particle"


def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def contour_bbox_clip_fraction(contour, box, image_shape, tolerance_px=1.5):
    """Fraction of contour vertices that sit flush against the predicted bbox.

    Points touching the outer frame of the image itself are excluded so
    border-cut particles are not misclassified as bbox-cropped masks.
    """
    if contour is None or box is None or len(box) < 4:
        return 0.0
    points = np.asarray(contour, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return 0.0
    height, width = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]

    on_frame = (
        (points[:, 0] <= tolerance_px)
        | (points[:, 0] >= width - 1 - tolerance_px)
        | (points[:, 1] <= tolerance_px)
        | (points[:, 1] >= height - 1 - tolerance_px)
    )
    interior = points[~on_frame]
    if len(interior) == 0:
        return 0.0

    near_left = (x1 > tolerance_px) & (np.abs(interior[:, 0] - x1) <= tolerance_px)
    near_right = (x2 < width - 1 - tolerance_px) & (np.abs(interior[:, 0] - x2) <= tolerance_px)
    near_top = (y1 > tolerance_px) & (np.abs(interior[:, 1] - y1) <= tolerance_px)
    near_bottom = (y2 < height - 1 - tolerance_px) & (np.abs(interior[:, 1] - y2) <= tolerance_px)
    clipped = near_left | near_right | near_top | near_bottom
    return float(clipped.mean())


def reduced_imgsz(diameter_px, image_shape, imgsz=1024):
    """Model input size for an image whose particles have this median outer diameter.

    Large particles get cropped by their own predicted box, which flattens their
    outline. Shrinking the image avoids it, but doing so always loses small
    particles, so ``imgsz`` is kept unless the diameter exceeds
    :data:`AUTO_IMGSZ_LIMIT_PX` once the image is scaled to it.
    """
    longest = max(image_shape[:2])
    if not diameter_px or diameter_px * imgsz / longest <= AUTO_IMGSZ_LIMIT_PX:
        return imgsz
    steps = [step for step in AUTO_IMGSZ_STEPS if step < imgsz]
    return next((step for step in steps if diameter_px * step / longest <= AUTO_IMGSZ_LIMIT_PX), min(steps, default=imgsz))


def _mask_to_largest_contour(mask):
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


@dataclass
class SegmentationResult:
    """Masks proposed by a backend, plus the provenance of that proposal.

    Attributes
    ----------
    contours:
        OpenCV contours in pixel coordinates.
    backend:
        Identifier of the producing backend, recorded on every measurement.
    method:
        How contours were separated (``"contour"``, ``"watershed"``,
        ``"yolo_seg+cleanup"``, ...).
    review_required:
        ``True`` whenever a human must confirm before the numbers are trusted.
        Any non-classical backend should leave this ``True``.
    scores:
        Optional per-contour confidence, aligned with ``contours``.
    metadata:
        Free-form backend detail (model name, weights checksum, thresholds).
    classes:
        Optional per-contour semantic class (e.g. ``"Au_core"``,
        ``"SiO2_outer"``), aligned with ``contours``.
    boxes:
        Optional per-contour ``[x1, y1, x2, y2]`` boxes, aligned with ``contours``.
    review_status:
        ``"needs_review"`` when ``review_required`` is ``True``, else ``"ready"``.
    model_version:
        Weights identifier / checksum prefix when produced by an ML model.
    """

    contours: list = field(default_factory=list)
    backend: str = "unknown"
    method: str = "contour"
    review_required: bool = True
    scores: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    classes: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    review_status: str = ""
    model_version: str = ""

    def __post_init__(self):
        if self.scores and len(self.scores) != len(self.contours):
            raise ValueError("SegmentationResult.scores must align with contours.")
        if self.classes and len(self.classes) != len(self.contours):
            raise ValueError("SegmentationResult.classes must align with contours.")
        if self.boxes and len(self.boxes) != len(self.contours):
            raise ValueError("SegmentationResult.boxes must align with contours.")
        if not self.review_status:
            self.review_status = "needs_review" if self.review_required else "ready"

    def as_provenance(self):
        """Dict merged into ``measurements.json`` for traceability."""
        return {
            "backend": self.backend,
            "separation_method": self.method,
            "review_required": self.review_required,
            "review_status": self.review_status,
            "model_version": self.model_version,
            "backend_metadata": dict(self.metadata),
        }


class SegmentationBackend(ABC):
    """Stable interface every segmentation source must implement."""

    #: Short identifier recorded on each measurement.
    name = "abstract"

    #: Set to ``True`` by backends that import a machine-learning runtime.
    requires_ml = False

    @abstractmethod
    def predict(self, image, **options):
        """Return a :class:`SegmentationResult` for a BGR ``image``."""

    def describe(self):
        """Human-readable capability summary for the UI and for reports."""
        return {"name": self.name, "requires_ml": self.requires_ml, "class": type(self).__name__}


class ClassicalBackend(SegmentationBackend):
    """Threshold + morphology + optional watershed. No ML dependencies.

    This is the v1.0 default and the reference every future backend is
    compared against in the validation harness.
    """

    name = "classical"
    requires_ml = False

    def __init__(self, target="particles", default_threshold=80):
        if target not in ("particles", "carriers"):
            raise ValueError("target must be 'particles' or 'carriers'.")
        self.target = target
        self.default_threshold = default_threshold

    def predict(self, image, settings=None, watershed=False, watershed_factor=0.55,
                min_radius_px=1, max_radius_px=10_000, **_options):
        settings = settings or {}
        if self.target == "carriers":
            binary = sio2_mask(image, settings.get("include_holes", False))
        else:
            binary = particle_binary(to_gray(image), settings, self.default_threshold)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        method = "contour"
        if watershed:
            split = watershed_split_contours(binary, min_radius_px, max_radius_px, watershed_factor)
            if len(split) > len(contours):
                contours = split
                method = "watershed"

        contour_list = list(contours)
        default_class = "SiO2_outer" if self.target == "carriers" else "Au_core"
        return SegmentationResult(
            contours=contour_list,
            classes=[default_class] * len(contour_list),
            backend=self.name,
            method=method,
            # Classical output is deterministic and inspectable, so it is not
            # gated on review the way a model proposal is.
            review_required=False,
            metadata={
                "target": self.target,
                "contrast_strategy": settings.get("contrast_strategy", "dark_particles"),
                "watershed": watershed,
            },
        )


class ManualBackend(SegmentationBackend):
    """Contours supplied by a human (imported annotation or GUI drawing)."""

    name = "manual"
    requires_ml = False

    def predict(self, image, contours=None, classes=None, **_options):
        contour_list = list(contours or [])
        return SegmentationResult(
            contours=contour_list,
            classes=list(classes) if classes else [],
            backend=self.name,
            method="manual",
            review_required=False,
            metadata={"source": "human_annotation"},
        )


class YOLOSegBackend(SegmentationBackend):
    """Ultralytics YOLO-seg instance segmentation with optional mask cleanup.

    Ultralytics is imported lazily on the first ``predict`` call so Corpus
    starts and runs classical metrology on machines without PyTorch/Ultralytics.
    """

    name = "ai"
    requires_ml = True

    def __init__(
        self,
        model_path="",
        confidence_threshold=0.25,
        iou_threshold=DEFAULT_OVERLAP_IOU,
        imgsz=1024,
        device="",
        apply_cleanup=True,
        opening_fraction=DEFAULT_OPENING_FRACTION,
        model=None,
        auto_imgsz=False,
    ):
        self.auto_imgsz = bool(auto_imgsz)
        self.model_path = str(model_path or "")
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = str(device or "")
        self.apply_cleanup = bool(apply_cleanup)
        self.opening_fraction = float(opening_fraction)
        self._model = model
        self._model_version, self._model_sha256 = _model_identity(self.model_path)
        if not self.model_path and model is not None:
            self._model_version = "injected_model"

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path:
            raise ModelError("YOLOSegBackend requires a model_path (.pt weights).")
        weights = Path(self.model_path)
        if not weights.exists():
            raise ModelError(f"YOLO-seg model weights not found: {weights}")
        if not os.environ.get("YOLO_CONFIG_DIR"):
            default_cfg = Path.home() / ".config" / "Ultralytics"
            if not (default_cfg.exists() and os.access(default_cfg, os.W_OK)):
                os.environ["YOLO_CONFIG_DIR"] = str(Path(tempfile.gettempdir()) / "corpus_ultralytics")
        # Avoid Intel MKL 2026.2 AVX2 nocopy sgemm segfaults on Broadwell/Xeon CPUs
        # and prevent 40+ thread OpenMP spin-wait contention during CPU inference.
        os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("MKL_NUM_THREADS", "4")
        # Measuring needs no network: no update checks, no usage reports, no packages
        # installed behind the user's back.
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        with contextlib.redirect_stdout(sys.stderr):
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ModelError(
                    "AI segmentation requires 'ultralytics' (pip install ultralytics)."
                ) from error
            try:
                loaded = YOLO(str(weights))
            except Exception as error:
                raise ModelError(f"Could not load the model {weights.name}: {error}") from error
            if getattr(loaded, "task", "segment") != "segment":
                raise ModelError(f"{weights.name} is a {loaded.task} model; Corpus needs a segmentation one.")
            self._model = loaded
        if not self._model_sha256:  # the file appeared after this object was created
            self._model_version, self._model_sha256 = _model_identity(weights)
        return self._model

    def predict(self, image, **options):
        if image is None or getattr(image, "ndim", 0) < 2:
            raise ValueError("image must be a valid 2-D or 3-D array.")
        with _INFERENCE_LOCK:
            return self._predict(self._load_model(), image, options)

    def _predict(self, model, image, options):
        conf = float(options.get("confidence_threshold", self.confidence_threshold))
        iou = float(options.get("iou_threshold", self.iou_threshold))
        imgsz = int(options.get("imgsz", self.imgsz))
        device = options.get("device", self.device)
        apply_cleanup = bool(options.get("apply_cleanup", self.apply_cleanup))
        opening_fraction = float(options.get("opening_fraction", self.opening_fraction))
        auto_imgsz = bool(options.get("auto_imgsz", self.auto_imgsz))

        predict_kwargs = {
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "retina_masks": True,
            "verbose": False,
        }
        if device:
            predict_kwargs["device"] = device

        found = self._segment(model, image, predict_kwargs, apply_cleanup, opening_fraction)
        used_imgsz = imgsz
        if auto_imgsz:
            smaller = reduced_imgsz(found["outer_diameter_px"], image.shape, imgsz)
            if smaller != imgsz:
                again = self._segment(model, image, {**predict_kwargs, "imgsz": smaller}, apply_cleanup, opening_fraction)
                if again["contours"]:
                    found, used_imgsz = again, smaller

        clip_fractions = found["clip_fractions"]
        mean_clip = float(np.mean(clip_fractions)) if clip_fractions else 0.0
        method = "yolo_seg+cleanup" if apply_cleanup else "yolo_seg"
        return SegmentationResult(
            contours=found["contours"],
            scores=found["scores"],
            classes=found["classes"],
            boxes=found["boxes"],
            backend=self.name,
            method=method,
            review_required=True,
            model_version=self._model_version,
            metadata={
                "model_path": self.model_path,
                "model_sha256": self._model_sha256,
                "confidence_threshold": conf,
                "iou_threshold": iou,
                "imgsz": used_imgsz,
                "imgsz_requested": imgsz,
                "model_classes": _class_names(getattr(model, "names", None)),
                "device": str(device or ""),
                "device_used": str(getattr(model, "device", "") or ""),
                "auto_imgsz": auto_imgsz,
                "apply_cleanup": apply_cleanup,
                "opening_fraction": opening_fraction if apply_cleanup else 0.0,
                "masks_modified_by_cleanup": found["fragments_cleaned"],
                "mean_bbox_clip_fraction": round(mean_clip, 4),
            },
        )

    @staticmethod
    def _segment(model, image, predict_kwargs, apply_cleanup, opening_fraction):
        """One pass of the model: cleaned contours, plus the median diameter of whole particles."""
        with contextlib.redirect_stdout(sys.stderr):
            raw_results = model.predict(image, **predict_kwargs)
        result_obj = raw_results[0] if raw_results else None
        height, width = image.shape[:2]

        contours = []
        scores = []
        classes = []
        boxes_out = []
        clip_fractions = []
        fragments_cleaned = 0
        outer_diameters = []

        if result_obj is not None and getattr(result_obj, "masks", None) is not None:
            masks_data = _to_numpy(result_obj.masks.data)
            boxes_obj = getattr(result_obj, "boxes", None)
            cls_ids = _to_numpy(boxes_obj.cls) if boxes_obj is not None and getattr(boxes_obj, "cls", None) is not None else None
            confs = _to_numpy(boxes_obj.conf) if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None else None
            xyxy = _to_numpy(boxes_obj.xyxy) if boxes_obj is not None and getattr(boxes_obj, "xyxy", None) is not None else None
            names = getattr(result_obj, "names", None) or getattr(model, "names", None) or {}

            if masks_data is not None:
                for index, raw_mask in enumerate(masks_data):
                    mask_bool = raw_mask > 0.5
                    if mask_bool.shape != (height, width):
                        mask_bool = (
                            cv2.resize(mask_bool.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
                        )
                    if not mask_bool.any():
                        continue
                    if apply_cleanup:
                        cleaned = clean_instance_mask(mask_bool, opening_fraction=opening_fraction)
                        if cleaned.sum() != mask_bool.sum():
                            fragments_cleaned += 1
                        mask_bool = cleaned
                    contour = _mask_to_largest_contour(mask_bool)
                    if contour is None or cv2.contourArea(contour) <= 0:
                        continue

                    class_id = int(cls_ids[index]) if cls_ids is not None and index < len(cls_ids) else 0
                    if isinstance(names, dict):
                        raw_label = names.get(class_id, str(class_id))
                    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                        raw_label = names[class_id]
                    else:
                        raw_label = str(class_id)

                    score = float(confs[index]) if confs is not None and index < len(confs) else 1.0
                    if xyxy is not None and index < len(xyxy):
                        box = [float(v) for v in xyxy[index][:4]]
                    else:
                        bx, by, bw, bh = cv2.boundingRect(contour)
                        box = [float(bx), float(by), float(bx + bw), float(by + bh)]

                    label = _canonical_class_name(raw_label)
                    cut = mask_bool[0].any() or mask_bool[-1].any() or mask_bool[:, 0].any() or mask_bool[:, -1].any()
                    if label == "SiO2_outer" and not cut:
                        outer_diameters.append(2 * np.sqrt(mask_bool.sum() / np.pi))
                    contours.append(contour)
                    scores.append(score)
                    classes.append(label)
                    boxes_out.append(box)
                    clip_fractions.append(contour_bbox_clip_fraction(contour, box, image.shape))

        return {
            "contours": contours,
            "scores": scores,
            "classes": classes,
            "boxes": boxes_out,
            "clip_fractions": clip_fractions,
            "fragments_cleaned": fragments_cleaned,
            "outer_diameter_px": float(np.median(outer_diameters)) if outer_diameters else None,
        }


class HybridBackend(SegmentationBackend):
    """YOLO-seg primary proposals with classical OpenCV fallback.

    AI proposals are tried first; if the model returns no usable detections,
    classical segmentation supplies fallback proposals. Results are always
    flagged ``review_required=True`` so human review stays mandatory.
    """

    name = "hybrid"
    requires_ml = True

    def __init__(
        self,
        model_path="",
        confidence_threshold=0.25,
        iou_threshold=DEFAULT_OVERLAP_IOU,
        imgsz=1024,
        device="",
        apply_cleanup=True,
        opening_fraction=DEFAULT_OPENING_FRACTION,
        fallback_target="particles",
        model=None,
        auto_imgsz=False,
    ):
        self.ai_backend = YOLOSegBackend(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            device=device,
            apply_cleanup=apply_cleanup,
            opening_fraction=opening_fraction,
            model=model,
            auto_imgsz=auto_imgsz,
        )
        self.classical_backend = ClassicalBackend(target=fallback_target)
        self.fallback_target = fallback_target

    def predict(self, image, **options):
        ai_result = self.ai_backend.predict(image, **options)
        if ai_result.contours:
            return SegmentationResult(
                contours=ai_result.contours,
                scores=ai_result.scores,
                classes=ai_result.classes,
                boxes=ai_result.boxes,
                backend=self.name,
                method=f"hybrid:{ai_result.method}",
                review_required=True,
                model_version=ai_result.model_version,
                metadata={**ai_result.metadata, "fallback_used": False},
            )

        classical_result = self.classical_backend.predict(image, **options)
        return SegmentationResult(
            contours=classical_result.contours,
            scores=[0.5] * len(classical_result.contours),
            classes=classical_result.classes,
            backend=self.name,
            method=f"hybrid_fallback:{classical_result.method}",
            review_required=True,
            model_version=ai_result.model_version,
            metadata={
                **ai_result.metadata,
                "fallback_used": True,
                "fallback_reason": "The model proposed no particles.",
                "fallback_backend": classical_result.backend,
                "fallback_method": classical_result.method,
            },
        )


#: Backends available in this build.
_REGISTRY = {
    ClassicalBackend.name: ClassicalBackend,
    ManualBackend.name: ManualBackend,
    YOLOSegBackend.name: YOLOSegBackend,
    HybridBackend.name: HybridBackend,
}


def available_backends():
    """Names of registered backends."""
    return sorted(_REGISTRY)


def get_backend(name, **kwargs):
    """Instantiate a registered backend by name."""
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown segmentation backend {name!r}. Available: {available_backends()}") from None
    return factory(**kwargs)
