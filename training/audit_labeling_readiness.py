import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_training_dataset import audit_dataset
from audit_training_dataset import write_report as write_training_report
from common_training import CLASS_NAMES, DEFAULT_YOLO_DIR, ROOT, normalize_class_name, portable_path

DEFAULT_TRIAGE = ROOT / "data" / "interim" / "figures" / "triaged"
DEFAULT_REVIEW_BATCH = ROOT / "data" / "annotations" / "core_shell_review_v0"
DEFAULT_LABEL_STUDIO = ROOT / "data" / "annotations" / "label_studio_core_shell_v0"
DEFAULT_LABEL_STUDIO_EXPORT = DEFAULT_LABEL_STUDIO / "result.json"
DEFAULT_COCO = ROOT / "data" / "annotations" / "coco_master.json"
DEFAULT_BUNDLE = ROOT / "data" / "training" / "colab_bundle" / "corpus_colab_training_bundle.zip"
DEFAULT_REPORT = ROOT / "reports" / "labeling_readiness.md"

TRAINING_IMAGE_TARGETS = {
    "smoke": 5,
    "first_fine_tune": 50,
    "pilot": 150,
    "v0": 300,
    "publication": 600,
}


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "si", "sí"}


def count_label_studio_polygons(tasks):
    class_counts = Counter()
    task_counts = {"with_annotations": 0, "with_both_classes": 0, "skipped_not_core_shell": 0}
    tasks_with_classes = {}
    unsupported = Counter()

    for index, task in enumerate(tasks or [], start=1):
        task_key = str((task.get("meta") or {}).get("image_id") or (task.get("data") or {}).get("image_id") or task.get("id") or index)
        review = ""
        classes = set()
        for annotation in task.get("annotations", []) + task.get("completions", []):
            if annotation.get("result"):
                task_counts["with_annotations"] += 1
            for result in annotation.get("result", []):
                result_type = result.get("type", "")
                value = result.get("value") or {}
                if result_type == "choices":
                    choices = value.get("choices") or []
                    review = choices[0] if choices else review
                    continue
                if result_type != "polygonlabels":
                    if result_type:
                        unsupported[result_type] += 1
                    continue
                labels = value.get("polygonlabels") or value.get("labels") or []
                label = normalize_class_name(labels[0] if labels else "")
                if label in CLASS_NAMES:
                    class_counts[label] += 1
                    classes.add(label)
                else:
                    unsupported[label or "missing_label"] += 1
        if review == "not_core_shell":
            task_counts["skipped_not_core_shell"] += 1
        if set(CLASS_NAMES).issubset(classes) and review != "not_core_shell":
            task_counts["with_both_classes"] += 1
        tasks_with_classes[task_key] = sorted(classes)

    return {
        "class_counts": dict(class_counts),
        "task_counts": task_counts,
        "unsupported_results": dict(unsupported),
        "tasks_with_classes": tasks_with_classes,
    }


def audit_triage(triage_dir):
    manifest = Path(triage_dir) / "figure_triage_manifest.csv"
    rows = read_csv(manifest)
    counts = Counter(row.get("classification", "unspecified") for row in rows)
    return {
        "exists": manifest.exists(),
        "manifest": rel(manifest),
        "rows": len(rows),
        "counts": dict(counts),
        "tem_rows": counts.get("tem", 0),
        "tiles": sum(1 for row in rows if row.get("tile_path")),
        "needs_review": counts.get("needs_review", 0),
    }


def audit_review_batch(review_batch):
    review_batch = Path(review_batch)
    manifest = review_batch / "codex_prelabel_manifest.csv"
    if not manifest.exists():
        manifest = review_batch / "core_shell_review_manifest.csv"
    rows = read_csv(manifest)
    label_counts = Counter(row.get("review_label", "unspecified") for row in rows)
    missing_files = []
    for row in rows:
        candidates = [
            review_batch / "images" / row.get("file_name", ""),
            ROOT / portable_path(row.get("file_path", "")),
            portable_path(row.get("file_path", "")),
        ]
        if not any(candidate.exists() for candidate in candidates if str(candidate)):
            missing_files.append(row.get("image_id") or row.get("file_name") or "<unknown>")
    duplicate_rows = read_csv(review_batch / "duplicate_manifest.csv")
    send_count = sum(1 for row in rows if truthy(row.get("send_to_label_studio") or row.get("send_to_cvat")))
    return {
        "exists": manifest.exists(),
        "manifest": rel(manifest),
        "rows": len(rows),
        "label_counts": dict(label_counts),
        "send_to_label_studio": send_count,
        "duplicates": len(duplicate_rows),
        "missing_files": missing_files,
    }


def audit_label_studio_package(label_studio_dir):
    label_studio_dir = Path(label_studio_dir)
    tasks_path = label_studio_dir / "tasks.json"
    manifest_path = label_studio_dir / "manifest.csv"
    tasks = load_json(tasks_path) or []
    rows = read_csv(manifest_path)
    image_files = list((label_studio_dir / "images").glob("*")) if (label_studio_dir / "images").exists() else []
    return {
        "exists": tasks_path.exists() and manifest_path.exists(),
        "tasks_json": rel(tasks_path),
        "manifest": rel(manifest_path),
        "tasks": len(tasks) if isinstance(tasks, list) else 0,
        "manifest_rows": len(rows),
        "images": len([path for path in image_files if path.is_file()]),
        "label_config": (label_studio_dir / "label_config.xml").exists(),
        "contact_sheet": (label_studio_dir / "contact_sheet.png").exists(),
    }


def audit_label_studio_export(export_path):
    tasks = load_json(export_path)
    if tasks is None:
        return {"exists": False, "path": rel(export_path), "tasks": 0}
    if not isinstance(tasks, list):
        return {"exists": True, "path": rel(export_path), "tasks": 0, "error": "export_json_must_be_a_list"}
    polygon_info = count_label_studio_polygons(tasks)
    return {
        "exists": True,
        "path": rel(export_path),
        "tasks": len(tasks),
        **polygon_info,
    }


def audit_coco(coco_path):
    coco = load_json(coco_path)
    if not coco:
        return {"exists": False, "path": rel(coco_path), "images": 0, "annotations": 0}
    category_names = {category.get("id"): normalize_class_name(category.get("name")) for category in coco.get("categories", [])}
    class_counts = Counter()
    by_image = defaultdict(set)
    for annotation in coco.get("annotations", []):
        label = category_names.get(annotation.get("category_id"), "")
        if label in CLASS_NAMES:
            class_counts[label] += 1
            by_image[annotation.get("image_id")].add(label)
    paired_images = sum(1 for labels in by_image.values() if set(CLASS_NAMES).issubset(labels))
    return {
        "exists": True,
        "path": rel(coco_path),
        "images": len(coco.get("images", [])),
        "annotations": len(coco.get("annotations", [])),
        "class_counts": dict(class_counts),
        "images_with_both_classes": paired_images,
    }


def audit_yolo(yolo_dir):
    yolo_dir = Path(yolo_dir)
    if not (yolo_dir / "data.yaml").exists():
        return {"exists": False, "path": rel(yolo_dir)}
    report_path = ROOT / "reports" / "training_dataset_audit_from_readiness.md"
    result = audit_dataset(yolo_dir)
    write_training_report(report_path, result)
    return {"exists": True, "path": rel(yolo_dir), "report": rel(report_path), **result}


def audit_bundle(bundle_path):
    bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        return {"exists": False, "path": rel(bundle_path)}
    entries = []
    if zipfile.is_zipfile(bundle_path):
        with zipfile.ZipFile(bundle_path) as archive:
            entries = archive.namelist()
    return {
        "exists": True,
        "path": rel(bundle_path),
        "size_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
        "has_data_yaml": "dataset/data.yaml" in entries,
        "has_images": any(name.startswith("dataset/images/") for name in entries),
        "has_labels": any(name.startswith("dataset/labels/") for name in entries),
    }


def deliverable_state(result):
    yolo = result["yolo"]
    coco = result["coco"]
    label_studio = result["label_studio_package"]
    review = result["review_batch"]
    triage = result["triage"]

    if yolo.get("exists") and yolo.get("ok"):
        reached = yolo.get("reached_target")
        return {
            "state": f"training_{reached}_ready" if reached else "training_dataset_ready",
            "next_action": "Package the YOLO dataset for Colab, or start cloud training.",
        }
    if coco.get("exists") and coco.get("images_with_both_classes", 0) >= 5:
        return {
            "state": "coco_smoke_ready",
            "next_action": "Convert COCO to YOLO-seg and run the training audit.",
        }
    if result["label_studio_export"].get("exists"):
        return {
            "state": "annotations_need_import_or_fix",
            "next_action": "Import the Label Studio JSON; fix brush/RLE or missing polygon labels if import fails.",
        }
    if label_studio.get("exists") and label_studio.get("tasks", 0) > 0:
        return {
            "state": "ready_for_labeling",
            "next_action": "Open Label Studio, annotate Au_core and SiO2_outer polygons, then export JSON.",
        }
    if review.get("rows", 0) > 0:
        return {
            "state": "review_batch_ready",
            "next_action": "Create the Label Studio package from the review batch.",
        }
    if triage.get("tem_rows", 0) > 0:
        return {
            "state": "triage_ready",
            "next_action": "Build a deduplicated core-shell review batch.",
        }
    return {
        "state": "needs_ingestion",
        "next_action": "Ingest legal sources, extract figures, and run triage.",
    }


def readiness_audit(args):
    result = {
        "ok": True,
        "triage": audit_triage(args.triage),
        "review_batch": audit_review_batch(args.review_batch),
        "label_studio_package": audit_label_studio_package(args.label_studio),
        "label_studio_export": audit_label_studio_export(args.label_studio_export),
        "coco": audit_coco(args.coco),
        "yolo": audit_yolo(args.yolo),
        "bundle": audit_bundle(args.bundle),
        "errors": [],
        "warnings": [],
    }
    result["deliverable"] = deliverable_state(result)
    task_count = result["label_studio_package"].get("tasks", 0)
    paired_count = result["coco"].get("images_with_both_classes", 0)
    yolo_count = sum(result["yolo"].get("counts", {}).values()) if result["yolo"].get("exists") else 0
    current_trainable = max(paired_count, yolo_count)
    result["training_targets"] = {
        name: {
            "target_images": target,
            "label_studio_task_gap": max(0, target - task_count),
            "trainable_image_gap": max(0, target - current_trainable),
            "task_pool_available": task_count >= target,
            "trainable_ready": current_trainable >= target,
        }
        for name, target in TRAINING_IMAGE_TARGETS.items()
    }

    if result["review_batch"].get("missing_files"):
        result["errors"].append(f"Review batch has {len(result['review_batch']['missing_files'])} missing image file(s).")
    package = result["label_studio_package"]
    if package.get("exists") and package.get("tasks") != package.get("images"):
        result["warnings"].append("Label Studio package task count does not match copied image count.")
    export = result["label_studio_export"]
    if export.get("exists") and export.get("unsupported_results"):
        result["errors"].append(f"Unsupported Label Studio result types: {export['unsupported_results']}")
    if result["coco"].get("exists") and result["coco"].get("images_with_both_classes", 0) == 0:
        result["warnings"].append("COCO exists but no image has both Au_core and SiO2_outer.")
    if result["yolo"].get("exists") and not result["yolo"].get("ok"):
        result["warnings"].append("YOLO dataset exists but training audit is not passing yet.")
    if task_count and task_count < TRAINING_IMAGE_TARGETS["first_fine_tune"]:
        result["warnings"].append(
            f"Label Studio task pool has {task_count} image(s); first useful fine-tune target is "
            f"{TRAINING_IMAGE_TARGETS['first_fine_tune']} annotated images."
        )

    result["ok"] = not result["errors"]
    write_report(args.report, result)
    return result


def write_report(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deliverable = result["deliverable"]
    lines = [
        "# Corpus Labeling Readiness",
        "",
        f"- State: `{deliverable['state']}`",
        f"- Next action: {deliverable['next_action']}",
        f"- OK: {result['ok']}",
        "",
        "## Counts",
        f"- Triage rows: {result['triage']['rows']} ({result['triage'].get('counts', {})})",
        f"- Review batch images: {result['review_batch']['rows']}",
        f"- Review labels: {result['review_batch'].get('label_counts', {})}",
        f"- Label Studio tasks: {result['label_studio_package'].get('tasks', 0)}",
        f"- Label Studio export tasks: {result['label_studio_export'].get('tasks', 0)}",
        f"- COCO images / annotations: {result['coco'].get('images', 0)} / {result['coco'].get('annotations', 0)}",
        f"- COCO paired images: {result['coco'].get('images_with_both_classes', 0)}",
        f"- YOLO split counts: {result['yolo'].get('counts', {})}",
        f"- Colab bundle: {result['bundle'].get('path')} ({result['bundle'].get('size_mb', 0)} MB)",
        "",
        "## Training Targets",
    ]
    for name, target in result.get("training_targets", {}).items():
        lines.append(
            f"- {name}: target {target['target_images']} image(s), "
            f"task gap {target['label_studio_task_gap']}, "
            f"trainable gap {target['trainable_image_gap']}"
        )
    lines.extend([
        "",
        "## Gates",
        "- Ready for Label Studio: "
        + ("yes" if result["label_studio_package"].get("tasks", 0) > 0 else "no"),
        "- Ready for YOLO smoke training: "
        + ("yes" if result["yolo"].get("ok") and sum(result["yolo"].get("counts", {}).values()) >= 5 else "no"),
        "- Ready for pilot training: "
        + ("yes" if result["yolo"].get("reached_target") in {"pilot", "v0", "publication"} else "no"),
        "",
        "## Errors",
    ])
    lines.extend(f"- {item}" for item in result["errors"]) if result["errors"] else lines.append("- None")
    lines.extend(["", "## Warnings"])
    lines.extend(f"- {item}" for item in result["warnings"]) if result["warnings"] else lines.append("- None")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit whether Corpus has a Label Studio or YOLO training deliverable.")
    parser.add_argument("--triage", default=str(DEFAULT_TRIAGE))
    parser.add_argument("--review-batch", default=str(DEFAULT_REVIEW_BATCH))
    parser.add_argument("--label-studio", default=str(DEFAULT_LABEL_STUDIO))
    parser.add_argument("--label-studio-export", default=str(DEFAULT_LABEL_STUDIO_EXPORT))
    parser.add_argument("--coco", default=str(DEFAULT_COCO))
    parser.add_argument("--yolo", default=str(DEFAULT_YOLO_DIR))
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    result = readiness_audit(args)
    message = f"AI readiness: {result['deliverable']['state']}. {result['deliverable']['next_action']}"
    print(json.dumps({"ok": result["ok"], "message": message, "report": rel(args.report), **result["deliverable"]}, ensure_ascii=True))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
