import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from common_training import portable_path
from PIL import Image, ImageDraw
from triage_pdf_figures import classify_image, image_read

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / "data" / "annotations" / "label_studio_core_shell_v2_800"
DEFAULT_OUT = ROOT / "data" / "annotations" / "label_studio_core_shell_v2_800_visual_gate"
DECISION_FIELDS = [
    "image_id",
    "file_name",
    "decision",
    "visual_classification",
    "visual_confidence",
    "tem_score",
    "graph_score",
    "abstract_score",
    "panel_score",
    "text_score",
    "axis_score",
    "color_score",
    "white_fraction",
    "reason",
    "label_studio_file",
]


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "si", "sí"}


def load_manual_rejects(path):
    if not path:
        return set()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manual reject list not found: {path}")
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned:
            continue
        ids.add(cleaned)
        if cleaned.isdigit():
            ids.add(f"core_shell_review_v2_800_{int(cleaned):04d}")
    return ids


def resolve_image(row, package_dir):
    candidates = [
        Path(package_dir) / "images" / row.get("file_name", ""),
        ROOT / portable_path(row.get("label_studio_file", "")),
        ROOT / portable_path(row.get("file_path", "")),
        portable_path(row.get("label_studio_file", "")),
        portable_path(row.get("file_path", "")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def extra_visual_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 60, 160)
    height, width = gray.shape[:2]

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(45, min(width, height) // 5),
        minLineLength=max(70, min(width, height) // 4),
        maxLineGap=10,
    )
    horizontal = 0
    vertical = 0
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = line
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dy <= max(4, dx * 0.06):
                horizontal += 1
            if dx <= max(4, dy * 0.06):
                vertical += 1

    _, dark = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    text_like = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        near_margin = y < height * 0.18 or y > height * 0.76 or x < width * 0.18 or x > width * 0.76
        if near_margin and 4 <= w <= 95 and 6 <= h <= 70 and 12 <= area <= 1800:
            text_like += 1

    return {
        "axis_score": min(1.0, (min(horizontal, 5) + min(vertical, 5)) / 7),
        "text_score": min(1.0, text_like / 55),
        "color_score": min(1.0, float(hsv[:, :, 1].mean()) / 80 + float((hsv[:, :, 1] > 70).mean()) * 0.5),
        "white_fraction": float((gray > 242).mean()),
        "edge_density": float(edges.mean() / 255.0),
    }


def visual_decision(features, extra, row, strict_tem=False):
    classification = features["classification"]
    confidence = float(features["confidence"])
    tem_score = float(features["tem_score"])
    graph_score = float(features["graph_score"])
    abstract_score = float(features["abstract_score"])
    panel_score = float(features["panel_score"])
    axis_score = extra["axis_score"]
    text_score = extra["text_score"]
    color_score = extra["color_score"]
    white_fraction = extra["white_fraction"]
    reasons = []

    strict_clean_tem = (
        classification != "abstract_or_scheme"
        and tem_score >= 0.58
        and graph_score < 0.70
        and abstract_score < 0.48
        and panel_score < 0.66
        and axis_score < 0.70
        and text_score < 0.55
        and color_score < 0.30
        and white_fraction < 0.90
    )

    source_text = " ".join(
        str(row.get(key, "")).lower()
        for key in ("file_name", "source_pdf", "source_path", "prescreen_reason", "codex_prelabel_notes")
    )
    if any(token in source_text for token in ("graph", "plot", "chart", "scheme", "abstract")):
        reasons.append("source text suggests graph/scheme")

    hard_graph = (
        classification == "graph"
        and confidence >= 0.42
        and (axis_score >= 0.40 or text_score >= 0.32 or graph_score >= 0.48)
    )
    hard_abstract = (
        classification == "abstract_or_scheme"
        and confidence >= 0.42
        and (color_score >= 0.28 or abstract_score >= 0.48)
    )
    very_blank = white_fraction >= 0.91 and tem_score < 0.58
    low_tem_with_layout = tem_score < 0.50 and (axis_score >= 0.30 or text_score >= 0.30 or color_score >= 0.26)

    if hard_graph or hard_abstract or very_blank:
        if strict_tem and (classification in {"tem", "mixed_figure"} or tem_score >= 0.58):
            return "needs_visual_review", "microscopy-like crop rescued from hard rejection"
        if hard_graph:
            reasons.append("axis/text layout is stronger than TEM texture")
        if hard_abstract:
            reasons.append("schematic/color layout is stronger than TEM texture")
        if very_blank:
            reasons.append("mostly blank or page-background crop")
        return "reject_non_tem", "; ".join(reasons) or features["reason"]

    if strict_tem and not strict_clean_tem:
        return "needs_visual_review", "strict TEM gate held for visual review"

    if low_tem_with_layout or panel_score >= 0.66 or graph_score >= tem_score - 0.03 or abstract_score >= tem_score - 0.02:
        reasons.append("visual scores are ambiguous")
        return "needs_visual_review", "; ".join(reasons)

    if classification in {"tem", "mixed_figure", "needs_review"} and tem_score >= 0.50:
        return "keep_tem", features["reason"]

    return "needs_visual_review", "low-confidence visual gate"


def load_tasks(path):
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def task_by_image_id(tasks):
    mapped = {}
    for task in tasks:
        image_id = task.get("data", {}).get("image_id") or task.get("meta", {}).get("image_id")
        if image_id:
            mapped[image_id] = task
    return mapped


def rewrite_task(task, target_name):
    copied = json.loads(json.dumps(task))
    copied.setdefault("data", {})["image"] = f"/data/local-files/?d={target_name}"
    return copied


def make_contact_sheet(rows, images_dir, out_path, thumb_width=220, columns=5):
    cells = []
    for row in rows:
        path = Path(images_dir) / row["file_name"]
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        scale = thumb_width / max(1, image.width)
        thumb_height = max(1, int(image.height * scale))
        thumb = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (thumb_width, thumb_height + 56), "white")
        cell.paste(thumb, (0, 0))
        label = f"{row.get('image_id', '')[-4:]} {row.get('decision', '')}"
        scores = f"T{float(row.get('tem_score') or 0):.2f} G{float(row.get('graph_score') or 0):.2f} A{float(row.get('abstract_score') or 0):.2f}"
        draw = ImageDraw.Draw(cell)
        draw.text((4, thumb_height + 6), label[:34], fill=(0, 0, 0))
        draw.text((4, thumb_height + 28), scores, fill=(0, 0, 0))
        cells.append(cell)

    if not cells:
        return
    row_count = math.ceil(len(cells) / columns)
    heights = [
        max(cells[i].height for i in range(r * columns, min((r + 1) * columns, len(cells))))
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def make_contact_sheet_pages(rows, images_dir, out_dir, prefix, page_size=25):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(0, len(rows), page_size):
        page = index // page_size + 1
        make_contact_sheet(
            rows[index : index + page_size],
            images_dir,
            out_dir / f"{prefix}_{page:03d}.png",
            thumb_width=300,
            columns=5,
        )


def copy_support_files(package_dir, out_dir):
    for name in ("label_config.xml", "annotation_policy.md", "README.md"):
        source = Path(package_dir) / name
        if source.exists():
            shutil.copy2(source, Path(out_dir) / name)


def visual_gate_package(package_dir, out_dir, include_review=False, strict_tem=False, manual_rejects=None):
    package_dir = Path(package_dir)
    out_dir = Path(out_dir)
    out_images = out_dir / "images"
    suspect_dir = out_dir / "visual_review_suspects"
    rejected_dir = out_dir / "visual_rejected_non_tem"
    out_images.mkdir(parents=True, exist_ok=True)
    suspect_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(package_dir / "manifest.csv")
    tasks = task_by_image_id(load_tasks(package_dir / "tasks.json"))
    kept_rows = []
    all_decisions = []
    kept_tasks = []
    counts = Counter()
    manual_reject_ids = load_manual_rejects(manual_rejects)

    for row in rows:
        source = resolve_image(row, package_dir)
        if not source:
            continue
        image = image_read(source)
        features = classify_image(image)
        extra = extra_visual_features(image)
        if row.get("image_id") in manual_reject_ids or row.get("file_name") in manual_reject_ids:
            decision, reason = "reject_non_tem", "manual visual exclusion from contact-sheet review"
        else:
            decision, reason = visual_decision(features, extra, row, strict_tem=strict_tem)
        counts[decision] += 1
        decision_row = {
            **row,
            "decision": decision,
            "visual_classification": features["classification"],
            "visual_confidence": f"{float(features['confidence']):.4f}",
            "tem_score": f"{float(features['tem_score']):.4f}",
            "graph_score": f"{float(features['graph_score']):.4f}",
            "abstract_score": f"{float(features['abstract_score']):.4f}",
            "panel_score": f"{float(features['panel_score']):.4f}",
            "text_score": f"{extra['text_score']:.4f}",
            "axis_score": f"{extra['axis_score']:.4f}",
            "color_score": f"{extra['color_score']:.4f}",
            "white_fraction": f"{extra['white_fraction']:.4f}",
            "reason": reason,
        }
        all_decisions.append(decision_row)

        if decision == "reject_non_tem":
            shutil.copy2(source, rejected_dir / row["file_name"])
            continue
        if decision == "needs_visual_review":
            shutil.copy2(source, suspect_dir / row["file_name"])
            if not include_review:
                continue

        target = out_images / row["file_name"]
        shutil.copy2(source, target)
        output_row = dict(decision_row)
        output_row["label_studio_file"] = rel(target)
        kept_rows.append(output_row)
        if row.get("image_id") in tasks:
            kept_tasks.append(rewrite_task(tasks[row["image_id"]], row["file_name"]))

    manifest_fields = list(kept_rows[0].keys()) if kept_rows else list(rows[0].keys()) + DECISION_FIELDS
    write_csv(out_dir / "manifest.csv", kept_rows, manifest_fields)
    write_csv(out_dir / "visual_gate_manifest.csv", all_decisions, list(dict.fromkeys(list(rows[0].keys()) + DECISION_FIELDS)))
    (out_dir / "tasks.json").write_text(json.dumps(kept_tasks, indent=2), encoding="utf-8")
    copy_support_files(package_dir, out_dir)

    make_contact_sheet(kept_rows[:250], out_images, out_dir / "contact_sheet_kept.png")
    make_contact_sheet([row for row in all_decisions if row["decision"] == "needs_visual_review"][:250], suspect_dir, out_dir / "contact_sheet_suspects.png")
    make_contact_sheet([row for row in all_decisions if row["decision"] == "reject_non_tem"][:250], rejected_dir, out_dir / "contact_sheet_rejected.png")
    make_contact_sheet_pages(kept_rows, out_images, out_dir / "contact_sheets" / "kept", "kept")
    make_contact_sheet_pages(
        [row for row in all_decisions if row["decision"] == "needs_visual_review"],
        suspect_dir,
        out_dir / "contact_sheets" / "suspects",
        "suspects",
    )
    make_contact_sheet_pages(
        [row for row in all_decisions if row["decision"] == "reject_non_tem"],
        rejected_dir,
        out_dir / "contact_sheets" / "rejected",
        "rejected",
    )

    report = [
        "# Visual Gate Audit",
        "",
        f"- Source package: `{rel(package_dir)}`",
        f"- Output package: `{rel(out_dir)}`",
        f"- Strict TEM mode: {str(bool(strict_tem)).lower()}",
        f"- Manual visual rejects: {len(manual_reject_ids)}",
        f"- Input images: {len(rows)}",
        f"- Label Studio tasks kept: {len(kept_tasks)}",
        "",
        "## Decisions",
    ]
    for key, value in sorted(counts.items()):
        report.append(f"- {key}: {value}")
    report.extend(
        [
            "",
            "## Interpretation",
            "- `keep_tem` images are copied into the new Label Studio package.",
            "- `needs_visual_review` images are set aside unless `--include-review` is used.",
            "- `reject_non_tem` images are retained for audit but excluded from the new package.",
        ]
    )
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "visual_gate_label_studio_v2_800.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "ok": True,
        "input_images": len(rows),
        "kept_tasks": len(kept_tasks),
        "counts": dict(counts),
        "out": rel(out_dir),
        "manifest": rel(out_dir / "visual_gate_manifest.csv"),
        "report": rel(reports_dir / "visual_gate_label_studio_v2_800.md"),
    }


def main():
    parser = argparse.ArgumentParser(description="Run a lightweight visual gate on a Label Studio image package.")
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--include-review", action="store_true", help="Include ambiguous visual-review images in tasks.json.")
    parser.add_argument("--strict-tem", action="store_true", help="Only keep clean TEM-like images; quarantine mixed/ambiguous crops.")
    parser.add_argument("--manual-rejects", default="", help="Text file with image_ids, file names, or 4-digit suffixes to exclude.")
    args = parser.parse_args()
    print(
        json.dumps(
            visual_gate_package(
                args.package,
                args.out,
                include_review=args.include_review,
                strict_tem=args.strict_tem,
                manual_rejects=args.manual_rejects,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
