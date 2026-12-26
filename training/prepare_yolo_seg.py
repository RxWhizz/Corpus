import argparse
from collections import defaultdict
from pathlib import Path

from common_training import (
    CLASS_NAMES,
    DATA_DIR,
    DEFAULT_IMPORTED_COCO,
    DEFAULT_YOLO_DIR,
    annotation_review_status,
    category_mapping,
    copy_image,
    file_sha256,
    layers_for,
    load_json,
    normalize_polygon,
    portable_path,
    read_csv,
    resolve_image_path,
    safe_stem,
    stable_hash,
    write_manifest,
)


def split_for_group(group, ranked_groups):
    if len(ranked_groups) == 1:
        return "train"
    if len(ranked_groups) == 2:
        return "train" if group == ranked_groups[0] else "val"
    index = ranked_groups.index(group)
    train_cut = max(1, int(round(len(ranked_groups) * 0.7)))
    val_cut = max(train_cut + 1, int(round(len(ranked_groups) * 0.85)))
    if index < train_cut:
        return "train"
    if index < val_cut:
        return "val"
    return "test"


def _balanced_fold_bins(groups, n_bins, group_weights):
    """Assign whole sources to ``n_bins`` buckets with balanced instance weight.

    Deterministic: ties break by ``stable_hash(group)``.
    """
    bins = [[] for _ in range(n_bins)]
    totals = [0 for _ in range(n_bins)]
    ordered = sorted(groups, key=lambda g: (-int(group_weights.get(g, 0)), stable_hash(g)))
    for group in ordered:
        target = min(range(n_bins), key=lambda idx: (totals[idx], len(bins[idx]), idx))
        bins[target].append(group)
        totals[target] += max(1, int(group_weights.get(group, 0)))
    return bins


def split_by_layer(group_layers, train_only=(), held_out=0.2, group_weights=None, folds=0, fold=0):
    """Split whole sources inside each dataset layer, so every layer is also validated and tested.

    ``train_only`` layers are related material: useful to learn from, misleading to be scored on.
    When ``folds >= 3``, performs deterministic article-level K-fold rotation (``fold`` is test,
    ``(fold + 1) % folds`` is val, the rest is train). When ``group_weights`` is provided,
    buckets are greedily balanced by particle count so ``val`` and ``test`` are representative.
    """
    if folds and (folds < 3 or not (0 <= fold < folds)):
        raise ValueError(f"folds must be >= 3 with 0 <= fold < folds; got folds={folds}, fold={fold}.")
    splits = {}
    for layer in sorted(set(group_layers.values())):
        groups = sorted((group for group in group_layers if group_layers[group] == layer), key=stable_hash)
        if layer in train_only or len(groups) < 3:
            for group in groups:
                splits[group] = "train"
            continue

        if folds >= 3:
            if len(groups) < folds:
                raise SystemExit(
                    f"Layer {layer!r} has only {len(groups)} sources, fewer than requested folds={folds}."
                )
            if group_weights:
                bins = _balanced_fold_bins(groups, folds, group_weights)
            else:
                bins = [groups[idx::folds] for idx in range(folds)]
            test_bin = fold
            val_bin = (fold + 1) % folds
            for bin_idx, members in enumerate(bins):
                split_name = "test" if bin_idx == test_bin else "val" if bin_idx == val_bin else "train"
                for group in members:
                    splits[group] = split_name
            continue

        if group_weights:
            n_bins = max(3, int(round(1.0 / held_out)))
            n_bins = min(n_bins, len(groups))
            bins = _balanced_fold_bins(groups, n_bins, group_weights)
            for bin_idx, members in enumerate(bins):
                split_name = "test" if bin_idx == 0 else "val" if bin_idx == 1 else "train"
                for group in members:
                    splits[group] = split_name
            continue

        held = max(1, round(len(groups) * held_out))
        for index, group in enumerate(groups):
            splits[group] = "test" if index < held else "val" if index < 2 * held else "train"
    return splits


def corpus_image_index():
    rows = read_csv(DATA_DIR / "images.csv")
    by_name = {}
    by_id = {}
    for row in rows:
        file_path = row.get("file_path", "")
        if file_path:
            by_name[portable_path(file_path).name] = row
        if row.get("image_id"):
            by_id[row["image_id"]] = row
    return by_name, by_id


def annotations_by_image(coco, category_map):
    grouped = defaultdict(list)
    skipped_by_image = defaultdict(int)
    warnings = []
    skipped_review = 0
    for annotation in coco.get("annotations", []):
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        if category_id not in category_map:
            warnings.append(f"Annotation {annotation.get('id')} uses unknown category {category_id}.")
            continue
        segmentation = annotation.get("segmentation") or []
        if not isinstance(segmentation, list):
            warnings.append(f"Annotation {annotation.get('id')} uses RLE segmentation; skipped.")
            continue
        if annotation_review_status(annotation) != "ready":
            skipped_review += 1
            skipped_by_image[image_id] += 1
            continue
        grouped[image_id].append((category_map[category_id], segmentation))
    if skipped_review:
        warnings.append(f"Skipped {skipped_review} needs_review/ignored annotations.")
    return grouped, skipped_by_image, warnings


def load_fixed_splits(path):
    """Read a ``source_id,split`` CSV that freezes which sources are validated and tested."""
    fixed = {}
    for row in read_csv(path):
        source, split = (row.get("source_id") or "").strip(), (row.get("split") or "").strip()
        if not source or split not in {"train", "val", "test"}:
            raise SystemExit(f"{path}: every row needs a source_id and a train/val/test split; got {row}.")
        if fixed.setdefault(source, split) != split:
            raise SystemExit(f"{path}: {source} is listed in two splits.")
    if not {"val", "test"} <= set(fixed.values()):
        raise SystemExit(f"{path}: needs at least one val and one test source.")
    return fixed


def apply_fixed_splits(groups, fixed):
    """Keep every listed source where it was and send new sources to train, so scores stay comparable."""
    missing = sorted(group for group, split in fixed.items() if split != "train" and group not in groups)
    if missing:
        raise SystemExit(f"Fixed val/test sources missing from the dataset: {missing}")
    return {group: fixed.get(group, "train") for group in groups}


def prepare_yolo(
    coco_path,
    output_dir,
    require_both_classes=True,
    by_layer=False,
    train_only_layers=(),
    balance_by_instances=False,
    folds=0,
    fold=0,
    fixed_splits="",
):
    if fixed_splits and (by_layer or folds or balance_by_instances):
        raise SystemExit("--fixed-splits cannot be combined with --split-by-layer, --folds or --balance-by-instances.")
    coco = load_json(coco_path)
    category_map, unknown = category_mapping(coco.get("categories", []))
    if unknown:
        raise SystemExit(f"Unsupported category names: {unknown}.")

    output_dir = Path(output_dir)
    by_name, by_id = corpus_image_index()
    annotations, skipped_by_image, warnings = annotations_by_image(coco, category_map)

    image_infos = []
    for image in coco.get("images", []):
        image_id = image.get("id")
        file_name = image.get("file_name", "")
        source_path = resolve_image_path(file_name, coco_path)
        if not source_path:
            warnings.append(f"Missing image file: {file_name}")
            continue
        corpus_row = by_id.get(str(image.get("image_id", ""))) or by_name.get(Path(file_name).name, {})
        group = corpus_row.get("source_id") or image.get("source_id") or image.get("metadata", {}).get("source_id") or Path(file_name).stem
        split = corpus_row.get("split") or image.get("split") or image.get("metadata", {}).get("split") or ""
        image_infos.append((image, source_path, corpus_row, group, split))

    exportable = []
    manifest = []
    exported_images = 0
    exported_labels = 0
    skipped_without_labels = 0
    class_counts = dict.fromkeys(CLASS_NAMES, 0)

    for image, source_path, corpus_row, group, split in image_infos:
        width = int(image.get("width") or corpus_row.get("width") or 0)
        height = int(image.get("height") or corpus_row.get("height") or 0)
        label_lines = []
        image_class_counts = dict.fromkeys(CLASS_NAMES, 0)
        for class_id, polygons in annotations.get(image.get("id"), []):
            for polygon in polygons:
                normalized = normalize_polygon(polygon, width, height)
                if not normalized:
                    warnings.append(f"Invalid polygon in image {image.get('id')}; skipped.")
                    continue
                label_lines.append(" ".join([str(class_id)] + [f"{value:.6f}" for value in normalized]))
                class_name = CLASS_NAMES[class_id]
                image_class_counts[class_name] += 1

        if not label_lines:
            skipped_without_labels += 1
            continue
        if require_both_classes and not all(image_class_counts[class_name] > 0 for class_name in CLASS_NAMES):
            skipped_without_labels += 1
            warnings.append(
                f"Image {image.get('id')} skipped: core-shell training requires both "
                "Au_core and SiO2_outer labels."
            )
            continue
        exportable.append((image, source_path, corpus_row, group, split, label_lines, image_class_counts))

    # Only sources that reach the dataset take part in the split. Ranking the rest
    # too can leave val or test empty while their share goes to unlabelled sources.
    ranked_groups = sorted({group for _, _, _, group, _, _, _ in exportable}, key=stable_hash)

    layer_splits = {}
    if by_layer or folds:
        layers = {}
        group_weights = defaultdict(int)
        for image, _, corpus_row, group, _, _, image_class_counts in exportable:
            sources = (corpus_row, image, image.get("metadata") or {})
            layer_val = next((x["dataset_layer"] for x in sources if x.get("dataset_layer")), "")
            if by_layer:
                layers.setdefault(group, set()).add(layer_val)
            else:
                layers.setdefault(group, set()).add(layer_val or "default")
            group_weights[group] += max(1, image_class_counts.get("Au_core", 0) or sum(image_class_counts.values()))
        mixed = sorted(group for group, found in layers.items() if len(found) > 1 or found == {""})
        if mixed:
            raise SystemExit(f"Splitting by layer needs one dataset_layer per source; check: {mixed}")
        layer_splits = split_by_layer(
            {group: found.pop() for group, found in layers.items()},
            train_only_layers,
            group_weights=group_weights if balance_by_instances else None,
            folds=folds,
            fold=fold,
        )

    fixed = apply_fixed_splits(set(ranked_groups), load_fixed_splits(fixed_splits)) if fixed_splits else {}

    for image, source_path, corpus_row, group, split, label_lines, image_class_counts in exportable:
        split = fixed.get(group, split)
        if split not in {"train", "val", "test"}:
            split = layer_splits.get(group) or split_for_group(group, ranked_groups)
        for class_name, count in image_class_counts.items():
            class_counts[class_name] += count

        stem = f"{image.get('id')}_{safe_stem(Path(source_path).stem)}"
        image_target = output_dir / "images" / split / f"{stem}{source_path.suffix.lower()}"
        label_target = output_dir / "labels" / split / f"{stem}.txt"
        copy_image(source_path, image_target)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.write_text("\n".join(label_lines), encoding="utf-8")
        exported_images += 1
        exported_labels += len(label_lines)
        skipped_labels = skipped_by_image.get(image.get("id"), 0)

        # Classify the image on both layer axes. An explicit `dataset_layer`
        # recorded anywhere (corpus row, COCO image, COCO metadata) is the
        # curator's decision and wins over the text heuristics.
        layer_row = dict(image.get("metadata") or {})
        layer_row.update({key: value for key, value in image.items() if key != "metadata"})
        layer_row.update({key: value for key, value in (corpus_row or {}).items() if value})
        layer_info = layers_for(layer_row)
        declared = str(layer_row.get("dataset_layer", "") or "").strip()
        if declared:
            # Preserve the recorded value verbatim (e.g. `real_near_emps`),
            # which downstream audits match on.
            layer_info["dataset_layer"] = declared

        nm_per_px = corpus_row.get("nm_per_px") or image.get("nm_per_px") or image.get("metadata", {}).get("nm_per_px", "")
        license_text = corpus_row.get("license") or image.get("license") or image.get("metadata", {}).get("license", "")
        license_status = corpus_row.get("license_status") or image.get("license_status") or image.get("metadata", {}).get("license_status", "")
        source_url = corpus_row.get("source_url") or image.get("metadata", {}).get("source_url", "")

        # Missing provenance is surfaced here rather than discovered at
        # publication time.
        if not license_text and not license_status:
            warnings.append(f"Missing license and license_status for image {image.get('id')} ({source_path.name}).")
        if not source_url and not (corpus_row.get("doi") or image.get("metadata", {}).get("doi", "")):
            warnings.append(f"Missing source_url and doi for image {image.get('id')} ({source_path.name}).")

        manifest.append(
            {
                "image_id": image.get("id"),
                "source_id": group,
                "split": split,
                "dataset_layer": layer_info["dataset_layer"],
                "content_layer": layer_info["content_layer"],
                "distribution_layer": layer_info["distribution_layer"],
                "image_path": str(image_target),
                "label_path": str(label_target),
                "file_sha256": file_sha256(image_target),
                "labels": len(label_lines),
                "au_core_labels": image_class_counts["Au_core"],
                "sio2_outer_labels": image_class_counts["SiO2_outer"],
                "annotation_review": "partial" if skipped_labels else "ready",
                "skipped_review_labels": skipped_labels,
                "annotation_origin": corpus_row.get("annotation_origin") or image.get("annotation_origin") or image.get("metadata", {}).get("annotation_origin", ""),
                "nm_per_px": nm_per_px,
                "calibration_state": "confirmed" if nm_per_px else "missing",
                "license": license_text,
                "license_status": license_status,
                "doi": corpus_row.get("doi") or image.get("metadata", {}).get("doi", ""),
                "source_url": source_url,
                "figure_label": corpus_row.get("figure_label") or image.get("metadata", {}).get("figure_label", ""),
                "panel_label": corpus_row.get("panel_label") or image.get("metadata", {}).get("panel_label", ""),
                "caption": corpus_row.get("caption") or image.get("metadata", {}).get("caption", ""),
            }
        )

    data_yaml = output_dir / "data.yaml"
    names_yaml = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    data_yaml.write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"{names_yaml}\n",
        encoding="utf-8",
    )
    write_manifest(output_dir / "manifest.csv", manifest)
    (output_dir / "prepare_warnings.txt").write_text("\n".join(warnings), encoding="utf-8")
    return {
        "output": str(output_dir),
        "data_yaml": str(data_yaml),
        "images": exported_images,
        "labels": exported_labels,
        "class_counts": class_counts,
        "skipped_without_labels": skipped_without_labels,
        "warnings": len(warnings),
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare an Ultralytics YOLO instance-segmentation dataset.")
    parser.add_argument("--coco", default=str(DEFAULT_IMPORTED_COCO))
    parser.add_argument("--out", default=str(DEFAULT_YOLO_DIR))
    parser.add_argument(
        "--allow-single-class-images",
        action="store_true",
        help="Allow images that contain only Au_core or only SiO2_outer. Off by default for core-shell training.",
    )
    parser.add_argument(
        "--split-by-layer", action="store_true", help="Split sources within each dataset_layer instead of all together."
    )
    parser.add_argument(
        "--train-only-layers", default="", help="Comma-separated layers kept out of val and test (with --split-by-layer)."
    )
    parser.add_argument(
        "--balance-by-instances",
        action="store_true",
        help="Balance whole-source val/test splits by Au_core instance count instead of pure hash order.",
    )
    parser.add_argument("--folds", type=int, default=0, help="Enable K-fold cross-validation by whole source (K >= 3).")
    parser.add_argument("--fold", type=int, default=0, help="Active fold index (0 .. K-1) when --folds is set.")
    parser.add_argument(
        "--fixed-splits",
        default="",
        help="CSV with source_id,split. Listed sources keep their split and any new source goes to train.",
    )
    args = parser.parse_args()

    print(
        prepare_yolo(
            args.coco,
            args.out,
            require_both_classes=not args.allow_single_class_images,
            by_layer=args.split_by_layer,
            train_only_layers=tuple(filter(None, args.train_only_layers.split(","))),
            balance_by_instances=args.balance_by_instances,
            folds=args.folds,
            fold=args.fold,
            fixed_splits=args.fixed_splits,
        )
    )


if __name__ == "__main__":
    main()
