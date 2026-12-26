import argparse
import csv
import hashlib
import math
import shutil
from pathlib import Path

from common_training import portable_path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRIAGE = ROOT / "data" / "interim" / "figures" / "triaged"
DEFAULT_OUT = ROOT / "data" / "annotations" / "core_shell_review_v0"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path, size=8):
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = list(image.tobytes())
    mean = sum(pixels) / len(pixels)
    bits = ["1" if pixel >= mean else "0" for pixel in pixels]
    return f"{int(''.join(bits), 2):0{size * size // 4}x}"


def hamming_hex(left, right):
    return bin(int(left, 16) ^ int(right, 16)).count("1")


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def resolve_path(value):
    if not value:
        return None
    path = portable_path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def read_triage_rows(triage_dir):
    triage_dir = Path(triage_dir)
    manifest = triage_dir / "figure_triage_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing triage manifest: {manifest}")
    with manifest.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def candidate_path(row):
    return row.get("tile_path") or row.get("crop_path") or row.get("image_path")


def should_include(row, include_mixed=False):
    classification = row.get("classification", "")
    review_status = row.get("review_status", "")
    if classification == "tem":
        return True
    if classification == "needs_review":
        return True
    if include_mixed and classification == "mixed_figure" and review_status != "auto_rejected":
        return True
    return False


def prelabel_for(row):
    classification = row.get("classification", "")
    reason = row.get("reason", "")
    text = " ".join(str(row.get(key, "")) for key in ("source_pdf", "reason", "crop_path", "image_path")).lower()
    confidence = float(row.get("confidence") or 0)
    if classification != "tem":
        return "needs_review", "yes", 0.35, f"Triage class is {classification}; human review required."
    if any(term in text for term in ("qr", "graph", "plot", "spectrum", "scheme", "diagram")):
        return "not_core_shell", "no", 0.80, "Triage retained a likely non-microscopy or plot/scheme item."
    if any(term in text for term in ("decoration", "decorated", "patchy", "cluster", "mesoporous")):
        return "decorated_or_other", "no", max(0.55, confidence), "Related/decorated morphology, not clean core-shell v0 truth."
    if any(term in text for term in ("au@sio2", "au-sio2", "au_sio2", "core_shell", "core-shell", "sio2")):
        return "core_shell_candidate", "yes", max(0.55, confidence), "TEM-like source with Au/SiO2/core-shell hints."
    return "needs_review", "yes", max(0.40, confidence), reason or "TEM-like image; scientific category needs review."


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_contact_sheet(rows, images_dir, out_path, thumb_width=260, columns=4):
    cells = []
    for row in rows:
        path = Path(images_dir) / row["file_name"]
        if not path.exists():
            continue
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        scale = thumb_width / max(1, image.width)
        thumb_height = max(1, int(image.height * scale))
        thumb = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (thumb_width, thumb_height + 38), "white")
        cell.paste(thumb, (0, 0))
        label = f"{row['image_id'][-3:]} {row['review_label']}"
        ImageDraw.Draw(cell).text((4, thumb_height + 7), label[:44], fill=(0, 0, 0))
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def build_review_batch(triage_dir, out_dir, include_mixed=False, near_duplicate_distance=4):
    rows = read_triage_rows(triage_dir)
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    exact_seen = {}
    hashes = []
    duplicates = []
    for row in rows:
        if not should_include(row, include_mixed=include_mixed):
            continue
        source = resolve_path(candidate_path(row))
        if not source or not source.exists() or source.suffix.lower() not in IMAGE_EXTS:
            continue
        digest = sha256(source)
        phash = average_hash(source)
        duplicate_of = exact_seen.get(digest, "")
        near_duplicate_of = ""
        if not duplicate_of:
            for previous_hash, previous_id in hashes:
                if hamming_hex(phash, previous_hash) <= near_duplicate_distance:
                    near_duplicate_of = previous_id
                    break
        if duplicate_of:
            duplicates.append({"source": rel(source), "duplicate_of": duplicate_of, "type": "sha256"})
            continue
        image_id = f"{Path(out_dir).name}_{len(selected) + 1:03d}"
        target_name = f"{image_id}{source.suffix.lower()}"
        target = images_dir / target_name
        shutil.copy2(source, target)
        image = Image.open(target)
        review_label, send_to_label_studio, confidence, notes = prelabel_for(row)
        exact_seen[digest] = image_id
        hashes.append((phash, image_id))
        selected.append(
            {
                "image_id": image_id,
                "file_name": target_name,
                "file_path": rel(target),
                "sha256": digest,
                "perceptual_hash": phash,
                "near_duplicate_of": near_duplicate_of,
                "width": image.width,
                "height": image.height,
                "source_pdf": row.get("source_pdf", ""),
                "source_path": candidate_path(row),
                "page": row.get("page", ""),
                "panel_label": row.get("panel_label", ""),
                "triage_classification": row.get("classification", ""),
                "triage_confidence": row.get("confidence", ""),
                "scale_bar_detected": row.get("scale_bar_detected", ""),
                "is_crowded": row.get("is_crowded", ""),
                "review_label": review_label,
                "send_to_label_studio": send_to_label_studio,
                "codex_prelabel_confidence": f"{confidence:.2f}",
                "codex_prelabel_notes": notes,
                "human_review_status": "pending",
            }
        )
    fields = list(selected[0].keys()) if selected else ["image_id"]
    write_csv(out_dir / "core_shell_review_manifest.csv", selected, fields)
    write_csv(out_dir / "duplicate_manifest.csv", duplicates, ["source", "duplicate_of", "type"])
    make_contact_sheet(selected, images_dir, out_dir / "contact_sheet.png")
    (out_dir / "README.md").write_text(
        f"# {Path(out_dir).name}\n\n"
        f"- Unique review images: {len(selected)}\n"
        f"- Exact duplicates skipped: {len(duplicates)}\n"
        "- Prelabels are triage only; final masks must be reviewed in Label Studio or CVAT.\n",
        encoding="utf-8",
    )
    return {"images": len(selected), "duplicates": len(duplicates), "manifest": out_dir / "core_shell_review_manifest.csv"}


def main():
    parser = argparse.ArgumentParser(description="Build a deduplicated Corpus core-shell review batch from triage output.")
    parser.add_argument("--triage", default=str(DEFAULT_TRIAGE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--near-duplicate-distance", type=int, default=4)
    args = parser.parse_args()
    result = build_review_batch(args.triage, args.out, include_mixed=args.include_mixed, near_duplicate_distance=args.near_duplicate_distance)
    print({"ok": True, "images": result["images"], "duplicates": result["duplicates"], "manifest": str(result["manifest"])})


if __name__ == "__main__":
    main()
