import argparse
import csv
import json
import math
import shutil
from pathlib import Path

from common_training import portable_path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW_BATCH = ROOT / "data" / "annotations" / "core_shell_review_v0"
DEFAULT_OUT = ROOT / "data" / "annotations" / "label_studio_core_shell_v0"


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


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def resolve_image(row, review_batch):
    candidates = [
        Path(review_batch) / "images" / row.get("file_name", ""),
        ROOT / portable_path(row.get("file_path", "")),
        portable_path(row.get("file_path", "")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def label_config_xml():
    return """<View>
  <Header value="Corpus Au@SiO2 Core-Shell Review"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <Choices name="image_review" toName="image" choice="single-radio" showInline="true">
    <Choice value="core_shell_candidate"/>
    <Choice value="decorated_or_other"/>
    <Choice value="not_core_shell"/>
    <Choice value="needs_review"/>
  </Choices>
  <PolygonLabels name="particle_masks" toName="image" strokeWidth="2" pointSize="small" opacity="0.25">
    <Label value="Au_core" background="#e53935"/>
    <Label value="SiO2_outer" background="#00acc1"/>
  </PolygonLabels>
</View>
"""


def task_for_row(row, image_path, local_files_root):
    relative_image = str(image_path.relative_to(local_files_root)).replace("\\", "/")
    prediction_choices = []
    if row.get("review_label"):
        prediction_choices.append(
            {
                "from_name": "image_review",
                "to_name": "image",
                "type": "choices",
                "value": {"choices": [row["review_label"]]},
            }
        )
    task = {
        "data": {
            "image": f"/data/local-files/?d={relative_image}",
            "image_id": row.get("image_id", ""),
            "source_pdf": row.get("source_pdf", ""),
            "source_path": row.get("source_path", ""),
            "review_label": row.get("review_label", ""),
            "codex_prelabel_notes": row.get("codex_prelabel_notes", ""),
        },
        "meta": dict(row),
    }
    if prediction_choices:
        task["predictions"] = [
            {
                "model_version": "corpus_codex_triage_v0",
                "score": float(row.get("codex_prelabel_confidence") or 0),
                "result": prediction_choices,
            }
        ]
    return task


def make_contact_sheet(rows, images_dir, out_path, thumb_width=260, columns=4):
    cells = []
    for row in rows:
        path = Path(images_dir) / row["file_name"]
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        scale = thumb_width / max(1, image.width)
        thumb_height = max(1, int(image.height * scale))
        thumb = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (thumb_width, thumb_height + 42), "white")
        cell.paste(thumb, (0, 0))
        label = f"{row.get('image_id', '')[-3:]} {row.get('review_label', '')}"
        ImageDraw.Draw(cell).text((4, thumb_height + 7), label[:42], fill=(0, 0, 0))
        cells.append(cell)
    row_count = math.ceil(len(cells) / columns) if cells else 1
    heights = [
        max((cells[i].height for i in range(r * columns, min((r + 1) * columns, len(cells)))), default=thumb_width)
        for r in range(row_count)
    ]
    sheet = Image.new("RGB", (columns * thumb_width, sum(heights)), "white")
    y = 0
    for r, height in enumerate(heights):
        for c in range(columns):
            index = r * columns + c
            if index < len(cells):
                sheet.paste(cells[index], (c * thumb_width, y))
        y += height
    sheet.save(out_path)


def export_package(review_batch, out_dir, include_needs_review=True):
    review_batch = Path(review_batch)
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = review_batch / "codex_prelabel_manifest.csv"
    if not manifest_path.exists():
        manifest_path = review_batch / "core_shell_review_manifest.csv"
    rows = read_csv(manifest_path)
    exported_rows = []
    tasks = []
    for row in rows:
        label = row.get("review_label", "")
        send = row.get("send_to_label_studio", row.get("send_to_cvat", ""))
        if label == "not_core_shell":
            continue
        if label == "decorated_or_other" and not truthy(send):
            continue
        if label == "needs_review" and not include_needs_review and not truthy(send):
            continue
        if label not in {"core_shell_candidate", "needs_review"} and not truthy(send):
            continue
        source = resolve_image(row, review_batch)
        if not source:
            continue
        target = images_dir / row.get("file_name", source.name)
        shutil.copy2(source, target)
        output_row = dict(row)
        output_row["label_studio_file"] = rel(target)
        exported_rows.append(output_row)
        tasks.append(task_for_row(output_row, target.resolve(), images_dir.resolve()))

    fields = list(exported_rows[0].keys()) if exported_rows else ["image_id", "file_name", "label_studio_file"]
    write_csv(out_dir / "manifest.csv", exported_rows, fields)
    (out_dir / "tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    (out_dir / "label_config.xml").write_text(label_config_xml(), encoding="utf-8")
    (out_dir / "annotation_policy.md").write_text(
        "# Corpus Label Studio Annotation Policy\n\n"
        "- Confirm the image-level review choice first.\n"
        "- Draw `Au_core` around the visible dark gold core.\n"
        "- Draw `SiO2_outer` around the full visible outer particle boundary.\n"
        "- Skip scale bars, panel letters, legends, plots, edge-clipped particles, and ambiguous overlaps.\n"
        "- Prefer polygons. If a SAM backend returns brush masks, convert/review them before COCO/YOLO export.\n",
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        "# Label Studio Package for Corpus\n\n"
        "1. Start Label Studio with local files enabled and document root set to this package `images` folder.\n"
        "2. Create a project named `Corpus Au@SiO2 Core-Shell v0`.\n"
        "3. Paste `label_config.xml` into the labeling setup.\n"
        "4. Import `tasks.json`.\n"
        "5. Export completed annotations as Label Studio JSON and import them back with `training/import_label_studio.py`.\n",
        encoding="utf-8",
    )
    make_contact_sheet(exported_rows, images_dir, out_dir / "contact_sheet.png")
    return {"tasks": len(tasks), "manifest": out_dir / "manifest.csv", "tasks_json": out_dir / "tasks.json"}


def main():
    parser = argparse.ArgumentParser(description="Create a Label Studio package from a Corpus review batch.")
    parser.add_argument("--review-batch", default=str(DEFAULT_REVIEW_BATCH))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--exclude-needs-review", action="store_true")
    args = parser.parse_args()
    result = export_package(args.review_batch, args.out, include_needs_review=not args.exclude_needs_review)
    print({"ok": True, "tasks": result["tasks"], "manifest": str(result["manifest"]), "tasks_json": str(result["tasks_json"])})


if __name__ == "__main__":
    main()
