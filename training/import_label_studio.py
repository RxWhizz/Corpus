import argparse
import csv
import json
import urllib.parse
from pathlib import Path

from common_training import CLASS_NAMES, canonical_categories, normalize_class_name, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT = ROOT / "data" / "annotations" / "label_studio_core_shell_v0" / "result.json"
DEFAULT_OUT = ROOT / "data" / "annotations" / "coco_master.json"
# Outline proposed by SAM for particles without a visible core; never core-shell truth.
NEUTRAL_LABEL = "particle"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_file_from_task(task, image_root=None):
    data = task.get("data") or {}
    value = data.get("image") or data.get("image_url") or data.get("file") or ""
    parsed = urllib.parse.urlparse(value)
    if parsed.path == "/data/local-files/":
        query = urllib.parse.parse_qs(parsed.query)
        name = (query.get("d") or [""])[0]
        if image_root:
            return str((Path(image_root) / name).resolve())
        return name
    if value.startswith("file://"):
        return urllib.parse.unquote(parsed.path.lstrip("/"))
    if image_root and value and not parsed.scheme:
        return str((Path(image_root) / value).resolve())
    return value


def image_size_from_task(task):
    for annotation in task.get("annotations", []) + task.get("completions", []):
        for result in annotation.get("result", []):
            width = result.get("original_width")
            height = result.get("original_height")
            if width and height:
                return int(width), int(height)
    meta = task.get("meta") or {}
    if meta.get("width") and meta.get("height"):
        return int(float(meta["width"])), int(float(meta["height"]))
    return 0, 0


def polygon_area(points):
    area = 0.0
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def bbox(points):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)]


def label_from_result(result):
    value = result.get("value") or {}
    labels = value.get("polygonlabels") or value.get("labels") or []
    if not labels:
        return ""
    return normalize_class_name(labels[0])


def polygon_from_result(result):
    value = result.get("value") or {}
    points = value.get("points") or []
    width = int(result.get("original_width") or 0)
    height = int(result.get("original_height") or 0)
    if not width or not height:
        raise ValueError("Polygon result is missing original_width/original_height.")
    if len(points) < 3:
        raise ValueError("Polygon result has fewer than three points.")
    absolute = []
    for point in points:
        if len(point) != 2:
            raise ValueError("Polygon point must be [x, y].")
        # Label Studio polygon points are percentages of original image dimensions.
        absolute.append((float(point[0]) * width / 100.0, float(point[1]) * height / 100.0))
    flat = []
    for x, y in absolute:
        flat.extend([round(x, 3), round(y, 3)])
    return absolute, flat


def review_choice(task):
    for annotation in task.get("annotations", []) + task.get("completions", []):
        for result in annotation.get("result", []):
            if result.get("type") == "choices":
                choices = (result.get("value") or {}).get("choices") or []
                if choices:
                    return choices[0]
    return (task.get("meta") or {}).get("review_label", "")


def iter_annotation_results(task):
    for annotation in task.get("annotations", []) + task.get("completions", []):
        for result in annotation.get("result", []):
            yield annotation, result


def load_scales_csv(path):
    """Read optional ``scales.csv`` produced by ``review_proposals.py`` or calibration."""
    if not path or not Path(path).exists():
        return {}
    scales = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            image_id = str(row.get("image_id") or "").strip()
            if not image_id:
                continue
            try:
                nm_per_px = float(row.get("nm_per_px") or 0)
            except ValueError:
                continue
            if nm_per_px > 0:
                scales[image_id] = {
                    "nm_per_px": nm_per_px,
                    "scale_nm": float(row.get("scale_nm") or 0),
                    "scale_px": float(row.get("scale_px") or 0),
                }
    return scales


def import_label_studio(export_path, output_path, image_root=None, reject_brush=True, scales_csv=None):
    tasks = load_json(export_path)
    if not isinstance(tasks, list):
        raise SystemExit("Label Studio export must be a JSON list of tasks.")

    auto_scales = Path(export_path).with_name("scales.csv")
    scales_map = load_scales_csv(scales_csv or (auto_scales if auto_scales.exists() else None))

    images = []
    annotations = []
    warnings = []
    errors = []
    annotation_id = 1
    for image_index, task in enumerate(tasks, start=1):
        width, height = image_size_from_task(task)
        file_name = local_file_from_task(task, image_root=image_root)
        meta = dict(task.get("meta") or {})
        task_data = dict(task.get("data") or {})
        image_id = meta.get("image_id") or task_data.get("image_id") or task.get("id") or image_index
        review = review_choice(task)
        scale_info = scales_map.get(str(image_id)) or {}
        nm_per_px = float(meta.get("nm_per_px") or scale_info.get("nm_per_px") or 0)
        image_meta = {
            **meta,
            "label_studio_task_id": task.get("id", ""),
            "review_label": review,
            "image_id": image_id,
        }
        if nm_per_px > 0:
            image_meta["nm_per_px"] = nm_per_px
            if scale_info.get("scale_nm") or meta.get("scale_nm"):
                image_meta["scale_nm"] = float(meta.get("scale_nm") or scale_info.get("scale_nm") or 0)
            if scale_info.get("scale_px") or meta.get("scale_px"):
                image_meta["scale_px"] = float(meta.get("scale_px") or scale_info.get("scale_px") or 0)
        image_record = {
            "id": image_index,
            "file_name": file_name,
            "width": width,
            "height": height,
            # A curated article id beats the file it came from: one bundle can hold many articles.
            "source_id": meta.get("source_id") or meta.get("source_pdf") or task_data.get("source_pdf", ""),
            "metadata": image_meta,
        }
        if nm_per_px > 0:
            image_record["nm_per_px"] = nm_per_px
        images.append(image_record)
        if review == "not_core_shell":
            continue
        for _, result in iter_annotation_results(task):
            result_type = result.get("type")
            if result_type == "choices":
                continue
            if result_type in {"brushlabels", "brush"}:
                message = f"Task {image_id} uses brush/RLE labels; convert to polygons before COCO import."
                if reject_brush:
                    errors.append(message)
                else:
                    warnings.append(message)
                continue
            if result_type != "polygonlabels":
                continue
            label = label_from_result(result)
            if label == NEUTRAL_LABEL:
                continue
            if label not in CLASS_NAMES:
                errors.append(f"Task {image_id} has unsupported label {label!r}; expected {CLASS_NAMES}.")
                continue
            try:
                absolute_points, segmentation = polygon_from_result(result)
            except ValueError as exc:
                errors.append(f"Task {image_id}: {exc}")
                continue
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_index,
                    "category_id": CLASS_NAMES.index(label),
                    "segmentation": [segmentation],
                    "area": round(polygon_area(absolute_points), 3),
                    "bbox": bbox(absolute_points),
                    "iscrowd": 0,
                    "attributes": {
                        "source": "label_studio",
                        "review_status": "needs_review" if review == "needs_review" else "ready",
                    },
                }
            )
            annotation_id += 1

    if errors:
        raise SystemExit("\n".join(errors))
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": canonical_categories(),
        "corpus_import": {
            "source": str(Path(export_path).resolve()),
            "format": "Label Studio JSON export",
            "classes": CLASS_NAMES,
            "warnings": warnings,
        },
    }
    write_json(output_path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description="Convert Label Studio polygon annotations to Corpus COCO master format.")
    parser.add_argument("--export", default=str(DEFAULT_EXPORT), help="Label Studio JSON export.")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--image-root", default="", help="Optional Label Studio local-files document root.")
    parser.add_argument("--scales-csv", default="", help="Optional scales.csv mapping image_id -> nm_per_px.")
    parser.add_argument("--allow-brush-skip", action="store_true", help="Skip brush labels instead of failing.")
    args = parser.parse_args()
    payload = import_label_studio(
        args.export,
        args.out,
        image_root=args.image_root or None,
        reject_brush=not args.allow_brush_skip,
        scales_csv=args.scales_csv or None,
    )
    class_counts = dict.fromkeys(CLASS_NAMES, 0)
    for annotation in payload["annotations"]:
        class_counts[CLASS_NAMES[annotation["category_id"]]] += 1
    print(
        {
            "ok": True,
            "output": args.out,
            "images": len(payload["images"]),
            "annotations": len(payload["annotations"]),
            "class_counts": class_counts,
        }
    )


if __name__ == "__main__":
    main()
