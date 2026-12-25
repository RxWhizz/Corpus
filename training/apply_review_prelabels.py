import argparse
import csv
import math
import shutil
from pathlib import Path

from common_training import portable_path
from PIL import Image, ImageDraw

ALLOWED_LABELS = {
    "core_shell_candidate",
    "needs_review",
    "decorated_or_other",
    "not_core_shell",
}

CVAT_DEFAULT_LABELS = ("Au_core", "SiO2_outer")


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "si", "sí"}


def resolve_image_path(row, manifest_path, image_root):
    if image_root:
        candidate = Path(image_root) / row.get("file_name", "")
        if candidate.exists():
            return candidate

    file_path = row.get("file_path", "")
    if file_path:
        file_path = portable_path(file_path)
        candidate = file_path
        if candidate.is_absolute() and candidate.exists():
            return candidate
        for base in (Path.cwd(), Path(manifest_path).parent):
            joined = base / file_path
            if joined.exists():
                return joined

    fallback = Path(manifest_path).parent / "images" / row.get("file_name", "")
    if fallback.exists():
        return fallback
    return None


def load_prelabels(path):
    index = {}
    for row in read_csv(path):
        image_id = row.get("image_id", "").strip()
        if not image_id:
            continue
        label = row.get("review_label", "").strip() or "needs_review"
        if label not in ALLOWED_LABELS:
            raise ValueError(f"Unsupported review_label={label!r} for image_id={image_id}")
        index[image_id] = row
    return index


def make_contact_sheet(image_rows, images_dir, out_path, thumb_width=260, columns=4):
    cells = []
    for row in image_rows:
        path = Path(images_dir) / row["file_name"]
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        scale = thumb_width / max(1, image.width)
        thumb_height = max(1, int(image.height * scale))
        thumb = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (thumb_width, thumb_height + 42), "white")
        canvas.paste(thumb, (0, 0))
        label = f"{row.get('image_id', '')[-3:]} {row.get('review_label', '')}"
        ImageDraw.Draw(canvas).text((4, thumb_height + 7), label[:42], fill=(0, 0, 0))
        cells.append(canvas)

    rows = math.ceil(len(cells) / columns) if cells else 1
    row_heights = [
        max((cells[i].height for i in range(r * columns, min((r + 1) * columns, len(cells)))), default=thumb_width)
        for r in range(rows)
    ]
    sheet = Image.new("RGB", (columns * thumb_width, sum(row_heights)), "white")
    y = 0
    for r, height in enumerate(row_heights):
        for c in range(columns):
            index = r * columns + c
            if index < len(cells):
                sheet.paste(cells[index], (c * thumb_width, y))
        y += height
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def apply_prelabels(manifest_path, prelabels_path, out_manifest, by_label_dir, cvat_out, image_root=None):
    manifest_path = Path(manifest_path)
    rows = read_csv(manifest_path)
    prelabels = load_prelabels(prelabels_path)

    output_rows = []
    copied_by_label = {}
    cvat_rows = []
    missing_images = []

    by_label_dir = Path(by_label_dir)
    cvat_out = Path(cvat_out)
    cvat_images = cvat_out / "images"

    for label in ALLOWED_LABELS:
        (by_label_dir / label).mkdir(parents=True, exist_ok=True)
    cvat_images.mkdir(parents=True, exist_ok=True)

    for row in rows:
        image_id = row.get("image_id", "")
        prelabel = prelabels.get(image_id, {})
        merged = dict(row)
        merged["review_label"] = prelabel.get("review_label", row.get("review_label", "needs_review")) or "needs_review"
        merged["send_to_cvat"] = prelabel.get("send_to_cvat", row.get("send_to_cvat", ""))
        merged["codex_prelabel_confidence"] = prelabel.get("codex_prelabel_confidence", "")
        merged["codex_prelabel_notes"] = prelabel.get("codex_prelabel_notes", "")
        merged["human_review_status"] = prelabel.get("human_review_status", row.get("human_review_status", "pending")) or "pending"

        if merged["review_label"] not in ALLOWED_LABELS:
            raise ValueError(f"Unsupported review_label={merged['review_label']!r} for image_id={image_id}")

        image_path = resolve_image_path(merged, manifest_path, image_root)
        if image_path is None:
            missing_images.append(image_id or merged.get("file_name", ""))
        else:
            label_target = by_label_dir / merged["review_label"] / merged["file_name"]
            shutil.copy2(image_path, label_target)
            copied_by_label[merged["review_label"]] = copied_by_label.get(merged["review_label"], 0) + 1
            if truthy(merged.get("send_to_cvat", "")):
                cvat_target = cvat_images / merged["file_name"]
                shutil.copy2(image_path, cvat_target)
                cvat_rows.append(merged)

        output_rows.append(merged)

    fields = list(rows[0].keys()) if rows else []
    for field in (
        "review_label",
        "send_to_cvat",
        "codex_prelabel_confidence",
        "codex_prelabel_notes",
        "human_review_status",
    ):
        if field not in fields:
            fields.append(field)

    write_csv(out_manifest, output_rows, fields)
    write_csv(cvat_out / "manifest.csv", cvat_rows, fields)
    (cvat_out / "labels.txt").write_text("\n".join(CVAT_DEFAULT_LABELS) + "\n", encoding="utf-8")
    (cvat_out / "annotation_policy.md").write_text(
        "# Corpus Core-Shell v0 Annotation Policy\n\n"
        "- Annotate only real microscopy objects where both masks are visible.\n"
        "- `Au_core`: closed mask around the visible dark gold core.\n"
        "- `SiO2_outer`: closed mask around the full outer particle boundary, not just the shell ring.\n"
        "- Skip plots, panel labels, scale bars, severe blur, edge-clipped objects, and ambiguous overlaps.\n"
        "- Images marked `needs_review` are included only to rescue useful panels/crops; they are not automatically trainable.\n",
        encoding="utf-8",
    )
    make_contact_sheet(cvat_rows, cvat_images, cvat_out / "contact_sheet.png")

    return {
        "rows": len(output_rows),
        "cvat_images": len(cvat_rows),
        "copied_by_label": copied_by_label,
        "missing_images": missing_images,
        "out_manifest": str(Path(out_manifest)),
        "by_label_dir": str(by_label_dir),
        "cvat_out": str(cvat_out),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Apply Corpus/Codex review prelabels, split images by class, and build a CVAT seed package."
    )
    parser.add_argument("--manifest", required=True, help="Review manifest with image_id/file_name/file_path columns.")
    parser.add_argument("--prelabels", required=True, help="CSV containing image_id, review_label, send_to_cvat, notes.")
    parser.add_argument("--out-manifest", required=True)
    parser.add_argument("--by-label-dir", required=True)
    parser.add_argument("--cvat-out", required=True)
    parser.add_argument("--image-root", default="", help="Optional folder containing manifest image files.")
    args = parser.parse_args()
    result = apply_prelabels(
        args.manifest,
        args.prelabels,
        args.out_manifest,
        args.by_label_dir,
        args.cvat_out,
        image_root=args.image_root or None,
    )
    print(result)


if __name__ == "__main__":
    main()
