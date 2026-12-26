import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from common_training import CLASS_NAMES, category_mapping, load_json, resolve_image_path, write_json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.segmentation import (  # noqa: E402
    DEFAULT_OPENING_FRACTION,
    ClassicalBackend,
    ManualBackend,
    SegmentationResult,
    contour_bbox_clip_fraction,
    get_backend,
)

DEFAULT_OUT = Path("reports") / "segmentation_benchmark"


def _polygon_to_contour(polygon):
    points = np.asarray(list(zip(polygon[0::2], polygon[1::2])), dtype=np.int32)
    if len(points) < 3:
        return None
    return points.reshape(-1, 1, 2)


def reference_instances(coco):
    """Return ``{image_id: [{"contour": ..., "class": ...}, ...]}``."""
    mapping, unknown = category_mapping(coco.get("categories", []))
    if unknown:
        raise SystemExit(f"Unsupported benchmark categories: {unknown}")
    grouped = defaultdict(list)
    for annotation in coco.get("annotations", []):
        cat_id = annotation.get("category_id")
        if cat_id not in mapping:
            continue
        class_name = CLASS_NAMES[mapping[cat_id]]
        for polygon in annotation.get("segmentation") or []:
            contour = _polygon_to_contour(polygon)
            if contour is not None:
                grouped[annotation.get("image_id")].append({"contour": contour, "class": class_name})
    return grouped


def reference_contours(coco):
    """Backward-compatible helper returning flat contour lists per image."""
    instances = reference_instances(coco)
    return {image_id: [item["contour"] for item in items] for image_id, items in instances.items()}


def _load_splits_csv(path):
    if not path:
        return {}
    mapping = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            src = str(row.get("source_id") or "").strip()
            split = str(row.get("split") or "").strip()
            if src and split:
                mapping[src] = split
    return mapping


def _image_layer(image):
    meta = image.get("metadata") or {}
    return str(image.get("dataset_layer") or meta.get("dataset_layer") or "unknown").strip()


def _image_source_id(image):
    meta = image.get("metadata") or {}
    return str(image.get("source_id") or meta.get("source_id") or "").strip()


def mask_from_contours(shape, contours):
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if contours:
        cv2.drawContours(mask, contours, -1, 255, thickness=-1)
    return mask


def mask_metrics(reference, predicted):
    ref = reference > 0
    pred = predicted > 0
    intersection = int(np.logical_and(ref, pred).sum())
    union = int(np.logical_or(ref, pred).sum())
    ref_count = int(ref.sum())
    pred_count = int(pred.sum())
    iou = 1.0 if union == 0 else intersection / union
    denom = ref_count + pred_count
    dice = 1.0 if denom == 0 else (2 * intersection) / denom
    return {"iou": iou, "dice": dice, "intersection_px": intersection, "union_px": union}


def _contour_mask(shape, contour):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, thickness=-1)
    return mask.astype(bool)


def _equiv_diameter_px(area_px):
    return 2.0 * math.sqrt(area_px / math.pi) if area_px > 0 else 0.0


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0.0, 0.0
    return float(xs.mean()), float(ys.mean())


def _touches_frame(mask):
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


def _contour_crop_info(shape, contour):
    """Rasterize a contour strictly within its tight bounding box for fast exact IoU."""
    height, width = shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    shifted = contour.copy()
    shifted[:, :, 0] -= x1
    shifted[:, :, 1] -= y1
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.drawContours(mask, [shifted], -1, 1, thickness=-1)
    mask_bool = mask.astype(bool)
    area = int(mask_bool.sum())
    if area <= 0:
        return None
    ys, xs = np.nonzero(mask_bool)
    touches = bool(
        (y1 == 0 and mask_bool[0, :].any())
        or (y2 == height and mask_bool[-1, :].any())
        or (x1 == 0 and mask_bool[:, 0].any())
        or (x2 == width and mask_bool[:, -1].any())
    )
    return {
        "bbox": (x1, y1, x2, y2),
        "mask": mask_bool,
        "area": area,
        "diameter": _equiv_diameter_px(area),
        "touches_border": touches,
        "centroid": (float(xs.mean() + x1), float(ys.mean() + y1)),
    }


def match_instances_by_iou(shape, ref_contours, pred_contours, iou_threshold=0.5):
    """Greedy 1-to-1 IoU matching between reference and predicted instances."""
    ref_infos = [_contour_crop_info(shape, c) for c in ref_contours]
    pred_infos = [_contour_crop_info(shape, c) for c in pred_contours]
    candidates = []
    for r_idx, r_info in enumerate(ref_infos):
        if r_info is None:
            continue
        rx1, ry1, rx2, ry2 = r_info["bbox"]
        r_area = r_info["area"]
        r_mask = r_info["mask"]
        for p_idx, p_info in enumerate(pred_infos):
            if p_info is None:
                continue
            px1, py1, px2, py2 = p_info["bbox"]
            ix1 = max(rx1, px1)
            iy1 = max(ry1, py1)
            ix2 = min(rx2, px2)
            iy2 = min(ry2, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            r_sub = r_mask[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1]
            p_sub = p_info["mask"][iy1 - py1 : iy2 - py1, ix1 - px1 : ix2 - px1]
            inter = int((r_sub & p_sub).sum())
            if not inter:
                continue
            iou = inter / (r_area + p_info["area"] - inter)
            if iou >= iou_threshold:
                candidates.append((iou, r_idx, p_idx))
    candidates.sort(key=lambda item: item[0], reverse=True)
    used_ref, used_pred, matches = set(), set(), []
    for iou, r_idx, p_idx in candidates:
        if r_idx in used_ref or p_idx in used_pred:
            continue
        used_ref.add(r_idx)
        used_pred.add(p_idx)
        r_info, p_info = ref_infos[r_idx], pred_infos[p_idx]
        r_diam = r_info["diameter"]
        p_diam = p_info["diameter"]
        rel_err = (p_diam - r_diam) / r_diam if r_diam > 0 else 0.0
        matches.append(
            {
                "ref_index": r_idx,
                "pred_index": p_idx,
                "iou": iou,
                "ref_diameter_px": r_diam,
                "pred_diameter_px": p_diam,
                "signed_rel_error": rel_err,
                "abs_rel_error": abs(rel_err),
                "touches_border": r_info["touches_border"] or p_info["touches_border"],
                "ref_centroid": r_info["centroid"],
            }
        )
    return matches


def _pair_shell_errors(core_matches, outer_matches):
    """Pair matched cores and outers to compute relative error in t_shell."""
    shell_signed = []
    shell_abs = []
    used_cores = set()
    for outer in outer_matches:
        if outer["touches_border"]:
            continue
        ox, oy = outer["ref_centroid"]
        best_idx = None
        best_dist = None
        for idx, core in enumerate(core_matches):
            if idx in used_cores or core["touches_border"]:
                continue
            cx, cy = core["ref_centroid"]
            dist = math.hypot(cx - ox, cy - oy)
            if dist <= outer["ref_diameter_px"] * 0.5 and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_idx = idx
        if best_idx is None:
            continue
        used_cores.add(best_idx)
        core = core_matches[best_idx]
        ref_t = (outer["ref_diameter_px"] - core["ref_diameter_px"]) / 2.0
        pred_t = max(0.0, (outer["pred_diameter_px"] - core["pred_diameter_px"]) / 2.0)
        if ref_t > 0:
            rel = (pred_t - ref_t) / ref_t
            shell_signed.append(rel)
            shell_abs.append(abs(rel))
    return shell_signed, shell_abs


class _DualClassicalBackend:
    """Runs classical OpenCV segmentation for both ``Au_core`` and ``SiO2_outer``."""

    def __init__(self):
        self.core_backend = ClassicalBackend(target="particles")
        self.outer_backend = ClassicalBackend(target="carriers")

    def predict(self, image, **options):
        core_res = self.core_backend.predict(image, **options)
        outer_res = self.outer_backend.predict(image, **options)
        contours = list(core_res.contours) + list(outer_res.contours)
        classes = ["Au_core"] * len(core_res.contours) + ["SiO2_outer"] * len(outer_res.contours)
        return SegmentationResult(
            contours=contours,
            classes=classes,
            backend="classical",
            method=f"dual:{core_res.method}+{outer_res.method}",
            review_required=False,
            metadata={"targets": ["particles", "carriers"]},
        )


class _PrecomputedCocoBackend:
    """Adapter evaluating external model predictions exported as COCO polygons."""

    def __init__(self, name, predictions_path, confidence_threshold=0.25):
        self.name = name
        self.predictions_path = str(predictions_path)
        self.confidence_threshold = float(confidence_threshold)
        payload = load_json(predictions_path)
        self._by_image_id = defaultdict(list)
        self._by_file_name = defaultdict(list)

        if isinstance(payload, list):
            annotations = payload
            cat_map = {0: 0, 1: 1, 2: 1}
            id_to_name = {}
        else:
            categories = payload.get("categories") or [
                {"id": 0, "name": "Au_core"},
                {"id": 1, "name": "SiO2_outer"},
            ]
            cat_map, unknown = category_mapping(categories)
            if unknown:
                raise SystemExit(f"Unsupported categories in {predictions_path}: {unknown}")
            annotations = payload.get("annotations", [])
            id_to_name = {
                img.get("id"): Path(str(img.get("file_name", ""))).name
                for img in payload.get("images", [])
            }

        for ann in annotations:
            score = float(ann.get("score", 1.0))
            if score < self.confidence_threshold:
                continue
            cat_id = ann.get("category_id")
            if cat_id not in cat_map:
                continue
            cls_name = CLASS_NAMES[cat_map[cat_id]]
            bbox = ann.get("bbox")
            box_xyxy = None
            if bbox and len(bbox) == 4:
                bx, by, bw, bh = [float(v) for v in bbox]
                box_xyxy = [bx, by, bx + bw, by + bh]
            for polygon in ann.get("segmentation") or []:
                contour = _polygon_to_contour(polygon)
                if contour is None:
                    continue
                if box_xyxy is None:
                    rx, ry, rw, rh = cv2.boundingRect(contour)
                    box = [float(rx), float(ry), float(rx + rw), float(ry + rh)]
                else:
                    box = box_xyxy
                item = {"contour": contour, "class": cls_name, "score": score, "box": box}
                img_id = ann.get("image_id")
                if img_id is not None:
                    self._by_image_id[img_id].append(item)
                    fname = id_to_name.get(img_id)
                    if fname:
                        self._by_file_name[fname].append(item)
                raw_fname = ann.get("file_name")
                if raw_fname:
                    self._by_file_name[Path(str(raw_fname)).name].append(item)

    def predict(self, _image, image_id=None, file_name="", **_options):
        items = self._by_image_id.get(image_id)
        if not items and file_name:
            items = self._by_file_name.get(Path(str(file_name)).name, [])
        items = items or []
        return SegmentationResult(
            contours=[item["contour"] for item in items],
            classes=[item["class"] for item in items],
            scores=[item["score"] for item in items],
            boxes=[item["box"] for item in items],
            backend=self.name,
            method="external_coco_predictions",
            review_required=True,
            model_version=Path(self.predictions_path).name,
            metadata={"predictions_path": self.predictions_path},
        )


def make_backend(
    name,
    model_path="",
    confidence_threshold=0.25,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
    auto_imgsz=False,
):
    if name == "classical":
        return _DualClassicalBackend()
    if name == "manual":
        return ManualBackend()
    if name in {"ai", "hybrid"}:
        if not model_path:
            raise SystemExit(f"--model is required for backend {name!r}.")
        return get_backend(
            name,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            apply_cleanup=apply_cleanup,
            opening_fraction=opening_fraction,
            auto_imgsz=auto_imgsz,
        )
    raise SystemExit(f"Unknown benchmark backend: {name}")


def _percentiles(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "p90": None}
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _new_stats_bucket():
    return {
        "ref": 0,
        "pred": 0,
        "matched": 0,
        "ious": [],
        "signed_rel": [],
        "abs_rel": [],
        "image_biases": [],
        "image_abs_errs": [],
    }


def _f1_score(matched, ref_n, pred_n):
    denom = ref_n + pred_n
    return round((2.0 * matched) / denom, 4) if denom else None


def _summarize_bucket_group(class_buckets, shell_bucket, clip_values, image_abs_errs):
    out = {}
    total_ref = 0
    total_pred = 0
    total_matched = 0
    per_class = {}
    for cls_name in CLASS_NAMES:
        bucket = class_buckets.get(cls_name)
        if not bucket:
            continue
        ref_n, pred_n, match_n = bucket["ref"], bucket["pred"], bucket["matched"]
        total_ref += ref_n
        total_pred += pred_n
        total_matched += match_n
        per_class[cls_name] = {
            "reference": ref_n,
            "predicted": pred_n,
            "matched": match_n,
            "precision": round(match_n / pred_n, 4) if pred_n else None,
            "recall": round(match_n / ref_n, 4) if ref_n else None,
            "f1": _f1_score(match_n, ref_n, pred_n),
            "mean_iou": round(float(np.mean(bucket["ious"])), 4) if bucket["ious"] else None,
            "diameter_bias_pct": round(float(np.mean(bucket["signed_rel"])) * 100.0, 2) if bucket["signed_rel"] else None,
            "diameter_abs_err_pct": {
                key: (round(val * 100.0, 2) if isinstance(val, float) else val)
                for key, val in _percentiles(bucket["abs_rel"]).items()
            },
            "mean_image_abs_err_pct": (
                round(float(np.mean(bucket["image_abs_errs"])) * 100.0, 2) if bucket["image_abs_errs"] else None
            ),
            "per_image_bias_pct_range": (
                [round(min(bucket["image_biases"]) * 100.0, 2), round(max(bucket["image_biases"]) * 100.0, 2)]
                if bucket["image_biases"]
                else []
            ),
        }
    out["overall_detection"] = {
        "reference": total_ref,
        "predicted": total_pred,
        "matched": total_matched,
        "precision": round(total_matched / total_pred, 4) if total_pred else None,
        "recall": round(total_matched / total_ref, 4) if total_ref else None,
        "f1": _f1_score(total_matched, total_ref, total_pred),
        "mean_image_abs_err_pct": (
            round(float(np.mean(image_abs_errs)) * 100.0, 2) if image_abs_errs else None
        ),
    }
    out["per_class"] = per_class
    if shell_bucket and shell_bucket["abs_rel"]:
        out["t_shell_error_pct"] = {
            "bias_pct": round(float(np.mean(shell_bucket["signed_rel"])) * 100.0, 2),
            **{
                key: (round(val * 100.0, 2) if isinstance(val, float) else val)
                for key, val in _percentiles(shell_bucket["abs_rel"]).items()
            },
        }
    if clip_values:
        out["mean_bbox_clip_fraction"] = round(float(np.mean(clip_values)), 4)
    return out


def _parse_prediction_specs(specs):
    parsed = {}
    for spec in specs or ():
        if "=" in spec:
            label, path = spec.split("=", 1)
            label = label.strip()
            path = path.strip()
        else:
            path = spec.strip()
            label = Path(path).stem
        if not label or not path:
            raise SystemExit(f"Invalid --predictions-coco spec: {spec!r}. Expected NAME=PATH.")
        parsed[label] = path
    return parsed


def benchmark(
    coco_path,
    out_dir=DEFAULT_OUT,
    backend_names=("classical", "manual"),
    model_path="",
    max_images=0,
    confidence_threshold=0.25,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
    auto_imgsz=False,
    iou_threshold=0.5,
    splits_csv="",
    split="",
    layer="",
    image_root="",
    only_annotated=None,
    predictions_coco=(),
):
    coco_path = Path(coco_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coco = load_json(coco_path)
    references = reference_instances(coco)
    splits_map = _load_splits_csv(splits_csv)
    if only_annotated is None:
        only_annotated = bool(splits_csv)

    backends = {
        name: make_backend(
            name,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            apply_cleanup=apply_cleanup,
            opening_fraction=opening_fraction,
            auto_imgsz=auto_imgsz,
        )
        for name in backend_names
    }
    for pred_name, pred_path in _parse_prediction_specs(predictions_coco).items():
        backends[pred_name] = _PrecomputedCocoBackend(pred_name, pred_path, confidence_threshold=confidence_threshold)

    rows = []
    per_class_stats = defaultdict(lambda: defaultdict(_new_stats_bucket))
    shell_stats = defaultdict(lambda: {"signed_rel": [], "abs_rel": []})
    clip_stats = defaultdict(list)
    image_abs_stats = defaultdict(list)

    layer_class_stats = defaultdict(lambda: defaultdict(lambda: defaultdict(_new_stats_bucket)))
    layer_shell_stats = defaultdict(lambda: defaultdict(lambda: {"signed_rel": [], "abs_rel": []}))
    layer_clip_stats = defaultdict(lambda: defaultdict(list))
    layer_image_abs_stats = defaultdict(lambda: defaultdict(list))

    images = []
    for image in coco.get("images", []):
        if splits_map and split:
            if splits_map.get(_image_source_id(image)) != split:
                continue
        img_layer = _image_layer(image)
        if layer and img_layer != layer:
            continue
        if only_annotated and not references.get(image.get("id")):
            continue
        images.append(image)

    if max_images:
        images = images[:max_images]

    for image in images:
        image_path = resolve_image_path(image.get("file_name", ""), coco_path, image_root=image_root or None)
        if not image_path:
            continue
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        gt_items = references.get(image.get("id"), [])
        gt_contours = [item["contour"] for item in gt_items]
        gt_classes = [item["class"] for item in gt_items]
        gt_mask = mask_from_contours(frame.shape, gt_contours)
        img_layer = _image_layer(image)
        img_source = _image_source_id(image)

        for name, backend in backends.items():
            start = time.perf_counter()
            if name == "manual":
                result = backend.predict(frame, contours=gt_contours, classes=gt_classes)
            elif isinstance(backend, _PrecomputedCocoBackend):
                result = backend.predict(frame, image_id=image.get("id"), file_name=image.get("file_name", ""))
            else:
                result = backend.predict(frame)
            elapsed = time.perf_counter() - start
            predicted_mask = mask_from_contours(frame.shape, result.contours)
            metrics = mask_metrics(gt_mask, predicted_mask)

            pred_classes = result.classes or ["Au_core"] * len(result.contours)
            class_matches = {}
            image_class_bias = {}
            image_all_abs = []
            for cls_name in CLASS_NAMES:
                ref_cls = [item["contour"] for item in gt_items if item["class"] == cls_name]
                pred_cls = [c for c, lbl in zip(result.contours, pred_classes, strict=True) if lbl == cls_name]
                matches = match_instances_by_iou(frame.shape, ref_cls, pred_cls, iou_threshold=iou_threshold)
                class_matches[cls_name] = matches
                interior = [m for m in matches if not m["touches_border"]]
                for bucket in (per_class_stats[name][cls_name], layer_class_stats[name][img_layer][cls_name]):
                    bucket["ref"] += len(ref_cls)
                    bucket["pred"] += len(pred_cls)
                    bucket["matched"] += len(matches)
                    bucket["ious"].extend(m["iou"] for m in matches)
                    bucket["signed_rel"].extend(m["signed_rel_error"] for m in interior)
                    bucket["abs_rel"].extend(m["abs_rel_error"] for m in interior)
                    if interior:
                        img_bias = float(np.mean([m["signed_rel_error"] for m in interior]))
                        img_abs = float(np.mean([m["abs_rel_error"] for m in interior]))
                        bucket["image_biases"].append(img_bias)
                        bucket["image_abs_errs"].append(img_abs)
                if interior:
                    image_class_bias[cls_name] = round(float(np.mean([m["signed_rel_error"] for m in interior])) * 100.0, 2)
                    image_all_abs.extend(m["abs_rel_error"] for m in interior)
                else:
                    image_class_bias[cls_name] = ""

            if image_all_abs:
                img_mean_abs = float(np.mean(image_all_abs))
                image_abs_stats[name].append(img_mean_abs)
                layer_image_abs_stats[name][img_layer].append(img_mean_abs)

            s_signed, s_abs = _pair_shell_errors(class_matches["Au_core"], class_matches["SiO2_outer"])
            shell_stats[name]["signed_rel"].extend(s_signed)
            shell_stats[name]["abs_rel"].extend(s_abs)
            layer_shell_stats[name][img_layer]["signed_rel"].extend(s_signed)
            layer_shell_stats[name][img_layer]["abs_rel"].extend(s_abs)

            img_clip = ""
            if result.boxes and len(result.boxes) == len(result.contours):
                clips = [contour_bbox_clip_fraction(c, b, frame.shape) for c, b in zip(result.contours, result.boxes, strict=True)]
                if clips:
                    clip_stats[name].extend(clips)
                    layer_clip_stats[name][img_layer].extend(clips)
                    img_clip = f"{float(np.mean(clips)):.4f}"

            rows.append(
                {
                    "image_id": image.get("id"),
                    "file_name": image.get("file_name", ""),
                    "source_id": img_source,
                    "dataset_layer": img_layer,
                    "backend": name,
                    "reference_instances": len(gt_contours),
                    "predicted_instances": len(result.contours),
                    "count_error": len(result.contours) - len(gt_contours),
                    "iou": f"{metrics['iou']:.6f}",
                    "dice": f"{metrics['dice']:.6f}",
                    "au_core_bias_pct": image_class_bias.get("Au_core", ""),
                    "sio2_outer_bias_pct": image_class_bias.get("SiO2_outer", ""),
                    "mean_bbox_clip_fraction": img_clip,
                    "seconds": f"{elapsed:.6f}",
                    "review_required": result.review_required,
                    "review_status": result.review_status,
                    "model_version": result.model_version,
                }
            )

    csv_path = out_dir / "benchmark.csv"
    fields = [
        "image_id",
        "file_name",
        "source_id",
        "dataset_layer",
        "backend",
        "reference_instances",
        "predicted_instances",
        "count_error",
        "iou",
        "dice",
        "au_core_bias_pct",
        "sio2_outer_bias_pct",
        "mean_bbox_clip_fraction",
        "seconds",
        "review_required",
        "review_status",
        "model_version",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(
        rows,
        per_class_stats=per_class_stats,
        shell_stats=shell_stats,
        clip_stats=clip_stats,
        image_abs_stats=image_abs_stats,
        layer_class_stats=layer_class_stats,
        layer_shell_stats=layer_shell_stats,
        layer_clip_stats=layer_clip_stats,
        layer_image_abs_stats=layer_image_abs_stats,
    )
    summary["filter"] = {
        "coco": str(coco_path),
        "splits_csv": str(splits_csv) if splits_csv else "",
        "split": split,
        "layer": layer,
        "auto_imgsz": bool(auto_imgsz),
        "apply_cleanup": bool(apply_cleanup),
        "images_evaluated": len({row["image_id"] for row in rows}),
    }
    json_path = out_dir / "benchmark.json"
    write_json(json_path, summary)
    md_path = write_markdown_summary(out_dir / "benchmark.md", summary)
    figure_path = write_figure(out_dir / "backend_iou.png", rows)
    return {
        "ok": True,
        "rows": len(rows),
        "images": len({row["image_id"] for row in rows}),
        "csv": str(csv_path),
        "json": str(json_path),
        "markdown": str(md_path),
        "figure": str(figure_path),
    }


def summarize(
    rows,
    per_class_stats=None,
    shell_stats=None,
    clip_stats=None,
    image_abs_stats=None,
    layer_class_stats=None,
    layer_shell_stats=None,
    layer_clip_stats=None,
    layer_image_abs_stats=None,
):
    by_backend = {}
    for row in rows:
        block = by_backend.setdefault(row["backend"], {"images": 0, "mean_iou": 0.0, "mean_dice": 0.0, "mean_seconds": 0.0})
        block["images"] += 1
        block["mean_iou"] += float(row["iou"])
        block["mean_dice"] += float(row["dice"])
        block["mean_seconds"] += float(row["seconds"])
    for name, block in by_backend.items():
        count = max(1, block["images"])
        block["mean_iou"] = round(block["mean_iou"] / count, 4)
        block["mean_dice"] = round(block["mean_dice"] / count, 4)
        block["mean_seconds"] = round(block["mean_seconds"] / count, 4)
        if per_class_stats and name in per_class_stats:
            grouped = _summarize_bucket_group(
                per_class_stats[name],
                shell_stats.get(name) if shell_stats else None,
                clip_stats.get(name) if clip_stats else None,
                image_abs_stats.get(name) if image_abs_stats else None,
            )
            block.update(grouped)
        if layer_class_stats and name in layer_class_stats:
            block["by_layer"] = {}
            for img_layer in sorted(layer_class_stats[name]):
                block["by_layer"][img_layer] = _summarize_bucket_group(
                    layer_class_stats[name][img_layer],
                    layer_shell_stats[name].get(img_layer) if layer_shell_stats else None,
                    layer_clip_stats[name].get(img_layer) if layer_clip_stats else None,
                    layer_image_abs_stats[name].get(img_layer) if layer_image_abs_stats else None,
                )
    return {"ok": True, "backends": by_backend}


def _fmt_metric(value, suffix=""):
    if value is None:
        return "—"
    return f"{value}{suffix}"


def write_markdown_summary(path, summary):
    lines = ["# Segmentation Backend Benchmark", ""]
    flt = summary.get("filter") or {}
    if flt:
        lines.append(
            f"- Dataset: `{flt.get('coco', '')}` | Split: `{flt.get('split') or 'all'}` "
            f"| Images: **{flt.get('images_evaluated', 0)}** | `auto_imgsz={flt.get('auto_imgsz')}` | `cleanup={flt.get('apply_cleanup')}`"
        )
        lines.append("")

    lines.extend(
        [
            "## Overall comparison",
            "",
            "| Backend | F1 | Precision | Recall | Mean img err % | Au_core IoU / Med / P90 | SiO2_outer IoU / Med / P90 | t_shell Med / P90 | BBox clip | s/img |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, block in summary.get("backends", {}).items():
        det = block.get("overall_detection") or {}
        core = (block.get("per_class") or {}).get("Au_core") or {}
        outer = (block.get("per_class") or {}).get("SiO2_outer") or {}
        shell = block.get("t_shell_error_pct") or {}
        c_err = core.get("diameter_abs_err_pct") or {}
        o_err = outer.get("diameter_abs_err_pct") or {}
        lines.append(
            f"| `{name}` | {_fmt_metric(det.get('f1'))} | {_fmt_metric(det.get('precision'))} | {_fmt_metric(det.get('recall'))} "
            f"| {_fmt_metric(det.get('mean_image_abs_err_pct'), '%')} "
            f"| {_fmt_metric(core.get('mean_iou'))} / {_fmt_metric(c_err.get('median'), '%')} / {_fmt_metric(c_err.get('p90'), '%')} "
            f"| {_fmt_metric(outer.get('mean_iou'))} / {_fmt_metric(o_err.get('median'), '%')} / {_fmt_metric(o_err.get('p90'), '%')} "
            f"| {_fmt_metric(shell.get('median'), '%')} / {_fmt_metric(shell.get('p90'), '%')} "
            f"| {_fmt_metric(block.get('mean_bbox_clip_fraction'))} | {_fmt_metric(block.get('mean_seconds'))} |"
        )

    all_layers = sorted(
        {
            layer_name
            for block in summary.get("backends", {}).values()
            for layer_name in (block.get("by_layer") or {})
        }
    )
    if all_layers:
        lines.extend(["", "## Breakdown by dataset layer", ""])
        for layer_name in all_layers:
            lines.extend(
                [
                    f"### `{layer_name}`",
                    "",
                    "| Backend | F1 | Mean img err % | Au_core IoU / Med / P90 | SiO2_outer IoU / Med / P90 | t_shell Med / P90 |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for name, block in summary.get("backends", {}).items():
                lblock = (block.get("by_layer") or {}).get(layer_name)
                if not lblock:
                    continue
                det = lblock.get("overall_detection") or {}
                core = (lblock.get("per_class") or {}).get("Au_core") or {}
                outer = (lblock.get("per_class") or {}).get("SiO2_outer") or {}
                shell = lblock.get("t_shell_error_pct") or {}
                c_err = core.get("diameter_abs_err_pct") or {}
                o_err = outer.get("diameter_abs_err_pct") or {}
                lines.append(
                    f"| `{name}` | {_fmt_metric(det.get('f1'))} | {_fmt_metric(det.get('mean_image_abs_err_pct'), '%')} "
                    f"| {_fmt_metric(core.get('mean_iou'))} / {_fmt_metric(c_err.get('median'), '%')} / {_fmt_metric(c_err.get('p90'), '%')} "
                    f"| {_fmt_metric(outer.get('mean_iou'))} / {_fmt_metric(o_err.get('median'), '%')} / {_fmt_metric(o_err.get('p90'), '%')} "
                    f"| {_fmt_metric(shell.get('median'), '%')} / {_fmt_metric(shell.get('p90'), '%')} |"
                )
            lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def write_figure(path, rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    summary = summarize(rows)["backends"]
    if not summary:
        return ""
    names = sorted(summary)
    values = [summary[name]["mean_iou"] for name in names]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(names, values, color="#789f8a")
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title("Segmentation backend benchmark")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Benchmark Corpus segmentation backends against COCO masks.")
    parser.add_argument("--coco", required=True)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--backend", action="append", choices=["classical", "manual", "ai", "hybrid"])
    parser.add_argument("--model", default="", help="Model path for ai/hybrid backends.")
    parser.add_argument(
        "--predictions-coco",
        action="append",
        default=[],
        help="External model predictions in COCO polygon format as NAME=PATH (repeatable).",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--opening-fraction", type=float, default=DEFAULT_OPENING_FRACTION)
    parser.add_argument("--auto-imgsz", action="store_true", help="Enable automatic imgsz downscaling for large particles.")
    parser.add_argument("--splits-csv", default="", help="Optional fixed splits CSV (source_id,split).")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"], help="Filter to one split in --splits-csv.")
    parser.add_argument("--layer", default="", help="Optional dataset_layer filter (e.g. real_exact).")
    parser.add_argument("--image-root", default="", help="Optional fallback directory for image files.")
    parser.add_argument("--include-empty", action="store_true", help="Include images with 0 reference annotations.")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    backend_names = tuple(args.backend or ([] if args.predictions_coco else ["classical", "manual"]))
    result = benchmark(
        args.coco,
        out_dir=args.out,
        backend_names=backend_names,
        model_path=args.model,
        max_images=args.max_images,
        confidence_threshold=args.confidence,
        apply_cleanup=not args.no_cleanup,
        opening_fraction=args.opening_fraction,
        auto_imgsz=args.auto_imgsz,
        splits_csv=args.splits_csv,
        split=args.split,
        layer=args.layer,
        image_root=args.image_root,
        only_annotated=False if args.include_empty else (True if args.splits_csv else None),
        predictions_coco=tuple(args.predictions_coco or ()),
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
