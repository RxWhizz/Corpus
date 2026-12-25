import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from build_review_batch import average_hash, hamming_hex, make_contact_sheet, prelabel_for, rel, sha256, write_csv
from common_training import portable_path
from PIL import Image
from triage_pdf_figures import classify_image, image_read

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "annotations" / "core_shell_review_v2_800"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "si", "sí"}


def read_triage_manifest(path):
    path = Path(path)
    if path.is_dir():
        path = path / "figure_triage_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing triage manifest: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def resolve_candidate_path(row):
    for key in ("tile_path", "crop_path", "image_path"):
        value = row.get(key)
        if value:
            path = portable_path(value)
            return path if path.is_absolute() else ROOT / path
    return None


def row_from_triage(row, source_set, include_mixed=False):
    classification = row.get("classification", "")
    if classification == "tem":
        keep = True
    elif classification == "needs_review":
        keep = True
    elif classification == "mixed_figure" and include_mixed and row.get("review_status") != "auto_rejected":
        keep = True
    else:
        keep = False
    if not keep:
        return None
    return {
        **row,
        "source_set": source_set,
        "prescreen_source": "triage_manifest",
        "prescreen_classification": classification,
        "prescreen_confidence": row.get("confidence", ""),
        "prescreen_reason": row.get("reason", ""),
    }


def row_from_image(path, source_set):
    path = Path(path)
    image = image_read(path)
    features = classify_image(image)
    classification = features["classification"]
    if classification in {"graph", "abstract_or_scheme"}:
        return None
    return {
        "source_pdf": source_set,
        "page": "",
        "image_path": rel(path),
        "crop_path": rel(path),
        "tile_path": "",
        "classification": classification,
        "confidence": f"{features['confidence']:.3f}",
        "panel_label": "",
        "scale_bar_detected": str(bool(features["scale_bar_detected"])).lower(),
        "is_multipanel": str(bool(features["is_multipanel"])).lower(),
        "is_crowded": str(bool(features["is_crowded"])).lower(),
        "review_status": "auto_candidate" if classification == "tem" else "needs_review",
        "reason": features["reason"],
        "tem_score": f"{features['tem_score']:.3f}",
        "graph_score": f"{features['graph_score']:.3f}",
        "abstract_score": f"{features['abstract_score']:.3f}",
        "panel_score": f"{features['panel_score']:.3f}",
        "crowding_score": f"{features['crowding_score']:.3f}",
        "width": features["width"],
        "height": features["height"],
        "source_set": source_set,
        "prescreen_source": "image_dir_classifier",
        "prescreen_classification": classification,
        "prescreen_confidence": f"{features['confidence']:.3f}",
        "prescreen_reason": features["reason"],
    }


def iter_image_paths(image_dir):
    image_dir = Path(image_dir)
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def source_set_for_image_dir(value):
    path = Path(value)
    if path.name.lower() == "images" and path.parent.name:
        parts = [part for part in (path.parent.parent.name, path.parent.name, path.name) if part]
        return "_".join(parts)
    return path.name


def priority(row):
    classification = row.get("classification", "")
    source = row.get("prescreen_source", "")
    confidence = float(row.get("prescreen_confidence") or row.get("confidence") or 0)
    score = confidence
    if classification == "tem":
        score += 2.0
    elif classification == "needs_review":
        score += 1.0
    elif classification == "mixed_figure":
        score += 0.45
    if row.get("tile_path"):
        score += 0.25
    if source == "image_dir_classifier":
        score += 0.10
    return score


def copy_selected(rows, out_dir, near_duplicate_distance=4, limit=800):
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    duplicates = []
    exact_seen = {}
    hashes = []
    sorted_rows = sorted(rows, key=priority, reverse=True)

    for row in sorted_rows:
        if limit and len(selected) >= limit:
            break
        source = resolve_candidate_path(row)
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

        image_id = f"{Path(out_dir).name}_{len(selected) + 1:04d}"
        target_name = f"{image_id}{source.suffix.lower()}"
        target = images_dir / target_name
        shutil.copy2(source, target)
        image = Image.open(target)
        review_label, send_to_label_studio, confidence, notes = prelabel_for(row)
        if row.get("classification") == "tem" and review_label in {"not_core_shell", "decorated_or_other"}:
            review_label = "needs_review"
            send_to_label_studio = "yes"
            notes = (
                "Visual pre-screen accepted this as TEM; textual prelabel was downgraded "
                "to human review instead of excluding it."
            )
            confidence = min(float(confidence), 0.50)
        if row.get("classification") in {"mixed_figure", "needs_review"}:
            review_label = "needs_review"
            send_to_label_studio = "yes"
            notes = f"Expanded-batch candidate from {row.get('classification')}; human recovery required."
            confidence = min(float(confidence), 0.45)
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
                "source_path": str(row.get("tile_path") or row.get("crop_path") or row.get("image_path") or ""),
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
                "source_set": row.get("source_set", ""),
                "prescreen_source": row.get("prescreen_source", ""),
                "prescreen_classification": row.get("prescreen_classification", ""),
                "prescreen_confidence": row.get("prescreen_confidence", ""),
                "prescreen_reason": row.get("prescreen_reason", ""),
            }
        )
    fields = list(selected[0].keys()) if selected else ["image_id"]
    write_csv(out_dir / "core_shell_review_manifest.csv", selected, fields)
    write_csv(out_dir / "duplicate_manifest.csv", duplicates, ["source", "duplicate_of", "type"])
    make_contact_sheet(selected[: min(len(selected), 240)], images_dir, out_dir / "contact_sheet.png")
    return selected, duplicates


def build_large_review_batch(args):
    rows = []
    rejected = Counter()
    for value in args.triage:
        triage_rows = read_triage_manifest(value)
        source_set = Path(value).name if Path(value).is_dir() else Path(value).parent.name
        for row in triage_rows:
            converted = row_from_triage(row, source_set, include_mixed=args.include_mixed)
            if converted:
                rows.append(converted)
            else:
                rejected[row.get("classification", "unspecified")] += 1
    for value in args.image_dir:
        source_set = source_set_for_image_dir(value)
        for path in iter_image_paths(value):
            converted = row_from_image(path, source_set)
            if converted:
                rows.append(converted)
            else:
                rejected["image_dir_graph_or_abstract"] += 1

    selected, duplicates = copy_selected(
        rows,
        args.out,
        near_duplicate_distance=args.near_duplicate_distance,
        limit=args.limit,
    )
    counts = Counter(row["triage_classification"] for row in selected)
    source_counts = Counter(row["source_set"] for row in selected)
    payload = {
        "ok": len(selected) >= args.min_images,
        "images": len(selected),
        "target": args.min_images,
        "candidate_rows_before_dedup": len(rows),
        "duplicates": len(duplicates),
        "rejected_prescreen": dict(rejected),
        "classification_counts": dict(counts),
        "source_counts": dict(source_counts),
        "manifest": rel(Path(args.out) / "core_shell_review_manifest.csv"),
        "contact_sheet": rel(Path(args.out) / "contact_sheet.png"),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "large_review_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Corpus Large Review Batch\n\n"
        f"- Images after dedup/prescreen: {payload['images']}\n"
        f"- Target: {payload['target']}\n"
        f"- Candidate rows before dedup: {payload['candidate_rows_before_dedup']}\n"
        f"- Duplicates skipped: {payload['duplicates']}\n\n"
        "This is an expanded candidate pool for human/SAM review. It includes "
        "`mixed_figure` and `needs_review` rows only as review tasks, not as training truth.\n",
        encoding="utf-8",
    )
    return payload


def main():
    parser = argparse.ArgumentParser(description="Build a large deduplicated Corpus review batch from triages and image folders.")
    parser.add_argument("--triage", action="append", default=[], help="Triaged folder or figure_triage_manifest.csv.")
    parser.add_argument("--image-dir", action="append", default=[], help="Image folder to pre-screen with Corpus heuristics.")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--min-images", type=int, default=800)
    parser.add_argument("--near-duplicate-distance", type=int, default=4)
    args = parser.parse_args()
    if not args.triage and not args.image_dir:
        raise SystemExit("Provide at least one --triage or --image-dir.")
    payload = build_large_review_batch(args)
    print(json.dumps(payload, ensure_ascii=True))
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
