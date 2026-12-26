"""Bridge calibrated TEM ground truth (manual/Fiji) and Corpus backends into ``corpus.validation``.

Evaluates ``D_core`` (``core_nm``), ``D_total`` (``outer_nm``) and ``t_shell`` (``shell_nm``)
in real nanometres, matching predicted particles 1-to-1 against reference particles while
retaining unmatched detections so precision and recall stay explicit.

Writes:
- ``validation_table.csv`` (canonical ``corpus.validation`` schema)
- ``report.json``, ``metrics.csv``, ``paired_rows.csv``, ``report.md`` and Bland-Altman/identity figures
- ``per_image_bias.csv`` (signed relative bias per micrograph/source to diagnose systematic drift)
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from common_training import CLASS_NAMES, category_mapping, load_json, resolve_image_path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.metrology import shell_thickness  # noqa: E402
from corpus.segmentation import DEFAULT_OPENING_FRACTION, get_backend  # noqa: E402
from corpus.validation.plots import MATPLOTLIB_AVAILABLE, write_figures  # noqa: E402
from corpus.validation.report import build_report, write_report  # noqa: E402
from corpus.validation.table import load_validation_table, schema_columns  # noqa: E402


def _load_scales_csv(path):
    if not path or not Path(path).exists():
        return {}
    scales = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            image_id = str(row.get("image_id") or "").strip()
            if not image_id:
                continue
            try:
                val = float(row.get("nm_per_px") or 0)
            except ValueError:
                continue
            if val > 0:
                scales[image_id] = val
    return scales


def _polygon_to_contour(polygon):
    pts = np.asarray(list(zip(polygon[0::2], polygon[1::2])), dtype=np.int32)
    return pts.reshape(-1, 1, 2) if len(pts) >= 3 else None


def _contour_record(contour, shape, nm_per_px):
    area_px = float(cv2.contourArea(contour))
    if area_px <= 0:
        return None
    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        pts = contour.reshape(-1, 2)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    x, y, w, h = cv2.boundingRect(contour)
    height, width = shape[:2]
    touches_border = x <= 1 or y <= 1 or (x + w) >= width - 2 or (y + h) >= height - 2
    diam_px = 2.0 * math.sqrt(area_px / math.pi)
    return {
        "cx": float(cx),
        "cy": float(cy),
        "area_px": area_px,
        "diameter_px": diam_px,
        "diameter_nm": diam_px * nm_per_px,
        "touches_border": touches_border,
    }


def pair_core_shell_records(core_records, outer_records, exclude_border=True):
    """Pair concentric ``Au_core`` and ``SiO2_outer`` records into particle metrology dicts."""
    cores = [c for c in core_records if not (exclude_border and c["touches_border"])]
    outers = [o for o in outer_records if not (exclude_border and o["touches_border"])]
    used_cores = set()
    particles = []
    for outer in outers:
        best_idx = None
        best_dist = None
        max_dist = max(outer["diameter_px"] * 0.55, 10.0)
        for idx, core in enumerate(cores):
            if idx in used_cores:
                continue
            dist = math.hypot(core["cx"] - outer["cx"], core["cy"] - outer["cy"])
            if dist <= max_dist and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_idx = idx
        core = cores[best_idx] if best_idx is not None else None
        if best_idx is not None:
            used_cores.add(best_idx)
        d_core = core["diameter_nm"] if core else None
        d_outer = outer["diameter_nm"]
        t_shell = shell_thickness(d_outer, d_core) if d_core is not None and d_outer >= d_core else None
        particles.append(
            {
                "cx": outer["cx"],
                "cy": outer["cy"],
                "diameter_px": outer["diameter_px"],
                "core_nm": d_core,
                "outer_nm": d_outer,
                "shell_nm": t_shell,
            }
        )
    return particles


def match_particle_sets(ref_particles, pred_particles, max_distance_factor=0.6):
    """1-to-1 greedy nearest-centroid matching between reference and predicted particles."""
    candidates = []
    for r_idx, ref in enumerate(ref_particles):
        limit = max(ref["diameter_px"] * max_distance_factor, 10.0)
        for p_idx, pred in enumerate(pred_particles):
            dist = math.hypot(ref["cx"] - pred["cx"], ref["cy"] - pred["cy"])
            if dist <= limit:
                candidates.append((dist, r_idx, p_idx))
    candidates.sort(key=lambda item: item[0])
    used_ref, used_pred, pairs = set(), set(), []
    for _, r_idx, p_idx in candidates:
        if r_idx in used_ref or p_idx in used_pred:
            continue
        used_ref.add(r_idx)
        used_pred.add(p_idx)
        pairs.append((ref_particles[r_idx], pred_particles[p_idx]))
    unmatched_ref = [ref_particles[idx] for idx in range(len(ref_particles)) if idx not in used_ref]
    unmatched_pred = [pred_particles[idx] for idx in range(len(pred_particles)) if idx not in used_pred]
    return pairs, unmatched_ref, unmatched_pred


def _extract_coco_contours_by_image(coco):
    mapping, unknown = category_mapping(coco.get("categories", []))
    if unknown:
        raise SystemExit(f"Unsupported COCO categories: {unknown}")
    grouped = defaultdict(lambda: {"Au_core": [], "SiO2_outer": []})
    for ann in coco.get("annotations", []):
        cat_id = ann.get("category_id")
        if cat_id not in mapping:
            continue
        cls_name = CLASS_NAMES[mapping[cat_id]]
        for poly in ann.get("segmentation") or []:
            cnt = _polygon_to_contour(poly)
            if cnt is not None:
                grouped[ann.get("image_id")][cls_name].append(cnt)
    return grouped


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


def evaluate_metrology(
    reference_coco_path,
    out_dir,
    backend_name="ai",
    model_path="",
    confidence=0.25,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
    auto_imgsz=False,
    scales_csv="",
    splits_csv="",
    split="",
    image_root="",
    exclude_border=True,
    reference_name="manual_from_scratch",
    no_figures=False,
    backend=None,
):
    """Run calibrated validation and emit canonical ``corpus.validation`` artifacts."""
    coco_path = Path(reference_coco_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    coco = load_json(coco_path)
    scales_override = _load_scales_csv(scales_csv)
    splits_map = _load_splits_csv(splits_csv)
    gt_by_image = _extract_coco_contours_by_image(coco)

    if backend is None:
        if backend_name in {"ai", "hybrid"}:
            backend = get_backend(
                backend_name,
                model_path=model_path,
                confidence_threshold=confidence,
                apply_cleanup=apply_cleanup,
                opening_fraction=opening_fraction,
                auto_imgsz=auto_imgsz,
            )
        else:
            backend = get_backend(backend_name)

    table_rows = []
    per_image_rows = []
    skipped_uncalibrated = 0

    for image in coco.get("images", []):
        meta = image.get("metadata") or {}
        source_id = str(image.get("source_id") or meta.get("source_id") or "")
        if splits_map and split:
            if splits_map.get(source_id) != split:
                continue
        gt_groups = gt_by_image.get(image.get("id"), {"Au_core": [], "SiO2_outer": []})
        if not gt_groups["Au_core"] and not gt_groups["SiO2_outer"]:
            continue
        img_key = str(meta.get("image_id") or image.get("id"))
        nm_per_px = float(
            scales_override.get(img_key)
            or scales_override.get(str(image.get("id")))
            or image.get("nm_per_px")
            or meta.get("nm_per_px")
            or 0
        )
        if nm_per_px <= 0:
            skipped_uncalibrated += 1
            continue

        image_path = resolve_image_path(image.get("file_name", ""), coco_path, image_root=image_root or None)
        if not image_path:
            continue
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue

        ref_cores = [r for r in (_contour_record(c, frame.shape, nm_per_px) for c in gt_groups["Au_core"]) if r]
        ref_outers = [r for r in (_contour_record(c, frame.shape, nm_per_px) for c in gt_groups["SiO2_outer"]) if r]
        ref_particles = pair_core_shell_records(ref_cores, ref_outers, exclude_border=exclude_border)

        if backend_name == "classical":
            core_res = get_backend("classical", target="particles").predict(frame)
            outer_res = get_backend("classical", target="carriers").predict(frame)
            pred_cores = [r for r in (_contour_record(c, frame.shape, nm_per_px) for c in core_res.contours) if r]
            pred_outers = [r for r in (_contour_record(c, frame.shape, nm_per_px) for c in outer_res.contours) if r]
        else:
            res = backend.predict(frame)
            classes = res.classes or ["particle"] * len(res.contours)
            pred_cores = [
                r
                for c, lbl in zip(res.contours, classes, strict=True)
                if lbl == "Au_core"
                for r in (_contour_record(c, frame.shape, nm_per_px),)
                if r
            ]
            pred_outers = [
                r
                for c, lbl in zip(res.contours, classes, strict=True)
                if lbl == "SiO2_outer"
                for r in (_contour_record(c, frame.shape, nm_per_px),)
                if r
            ]
        pred_particles = pair_core_shell_records(pred_cores, pred_outers, exclude_border=exclude_border)
        pairs, unmatched_ref, unmatched_pred = match_particle_sets(ref_particles, pred_particles)

        morphology = str(meta.get("dataset_layer") or meta.get("material") or "au_sio2")
        source_id = str(image.get("source_id") or meta.get("source_id") or img_key)
        p_counter = 1
        img_biases = {"core_nm": [], "outer_nm": [], "shell_nm": []}

        def _fmt(val):
            return f"{val:.4f}" if val is not None else ""

        for ref_p, pred_p in pairs:
            table_rows.append(
                {
                    "image_id": img_key,
                    "particle_id": f"p_{p_counter:04d}",
                    "reference_diameter_nm": "",
                    "corpus_diameter_nm": "",
                    "reference_core_nm": _fmt(ref_p["core_nm"]),
                    "corpus_core_nm": _fmt(pred_p["core_nm"]),
                    "reference_outer_nm": _fmt(ref_p["outer_nm"]),
                    "corpus_outer_nm": _fmt(pred_p["outer_nm"]),
                    "reference_shell_nm": _fmt(ref_p["shell_nm"]),
                    "corpus_shell_nm": _fmt(pred_p["shell_nm"]),
                    "morphology": morphology,
                    "mode": backend_name,
                    "magnification": str(meta.get("magnification") or ""),
                    "source": source_id,
                    "status": "matched",
                    "notes": f"nm_per_px={nm_per_px:.6g}",
                }
            )
            p_counter += 1
            for q in ("core_nm", "outer_nm", "shell_nm"):
                if ref_p[q] and pred_p[q] is not None and ref_p[q] > 0:
                    img_biases[q].append((pred_p[q] - ref_p[q]) / ref_p[q])

        for ref_p in unmatched_ref:
            table_rows.append(
                {
                    "image_id": img_key,
                    "particle_id": f"missed_{p_counter:04d}",
                    "reference_diameter_nm": "",
                    "corpus_diameter_nm": "",
                    "reference_core_nm": _fmt(ref_p["core_nm"]),
                    "corpus_core_nm": "",
                    "reference_outer_nm": _fmt(ref_p["outer_nm"]),
                    "corpus_outer_nm": "",
                    "reference_shell_nm": _fmt(ref_p["shell_nm"]),
                    "corpus_shell_nm": "",
                    "morphology": morphology,
                    "mode": backend_name,
                    "magnification": str(meta.get("magnification") or ""),
                    "source": source_id,
                    "status": "missed",
                    "notes": "",
                }
            )
            p_counter += 1

        for pred_p in unmatched_pred:
            table_rows.append(
                {
                    "image_id": img_key,
                    "particle_id": f"extra_{p_counter:04d}",
                    "reference_diameter_nm": "",
                    "corpus_diameter_nm": "",
                    "reference_core_nm": "",
                    "corpus_core_nm": _fmt(pred_p["core_nm"]),
                    "reference_outer_nm": "",
                    "corpus_outer_nm": _fmt(pred_p["outer_nm"]),
                    "reference_shell_nm": "",
                    "corpus_shell_nm": _fmt(pred_p["shell_nm"]),
                    "morphology": morphology,
                    "mode": backend_name,
                    "magnification": str(meta.get("magnification") or ""),
                    "source": source_id,
                    "status": "extra",
                    "notes": "",
                }
            )
            p_counter += 1

        per_image_rows.append(
            {
                "image_id": img_key,
                "source": source_id,
                "morphology": morphology,
                "nm_per_px": f"{nm_per_px:.6g}",
                "ref_particles": len(ref_particles),
                "pred_particles": len(pred_particles),
                "matched_particles": len(pairs),
                "core_bias_pct": f"{float(np.mean(img_biases['core_nm'])) * 100.0:.2f}" if img_biases["core_nm"] else "",
                "outer_bias_pct": f"{float(np.mean(img_biases['outer_nm'])) * 100.0:.2f}" if img_biases["outer_nm"] else "",
                "shell_bias_pct": f"{float(np.mean(img_biases['shell_nm'])) * 100.0:.2f}" if img_biases["shell_nm"] else "",
            }
        )

    if not table_rows:
        raise SystemExit(
            f"No calibrated images with comparable particles found (skipped_uncalibrated={skipped_uncalibrated}). "
            "Calibrate images with nm_per_px first (e.g. review_proposals.py key 'C' or --scales-csv)."
        )

    table_path = out / "validation_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema_columns())
        writer.writeheader()
        writer.writerows(table_rows)

    per_image_path = out / "per_image_bias.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "image_id",
            "source",
            "morphology",
            "nm_per_px",
            "ref_particles",
            "pred_particles",
            "matched_particles",
            "core_bias_pct",
            "outer_bias_pct",
            "shell_bias_pct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_image_rows)

    loaded_rows, quantities = load_validation_table(table_path)
    report = build_report(loaded_rows, quantities, stratify_by=("morphology", "mode"), reference_name=reference_name)
    figure_names = []
    if not no_figures and MATPLOTLIB_AVAILABLE:
        figure_names = write_figures(loaded_rows, quantities, out)
    write_report(report, out, rows=loaded_rows, figure_names=figure_names)

    return {
        "ok": True,
        "out": str(out),
        "table": str(table_path),
        "per_image_bias": str(per_image_path),
        "images": len(per_image_rows),
        "skipped_uncalibrated": skipped_uncalibrated,
        "rows": len(table_rows),
        "figures": len(figure_names),
        "targets": report.get("targets_summary", {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-coco", required=True, help="Calibrated reference COCO JSON (manual/Fiji truth).")
    parser.add_argument("--out", default="reports/metrology_validation")
    parser.add_argument("--backend", choices=["ai", "hybrid", "classical"], default="ai")
    parser.add_argument("--model", default="", help="Trained YOLO-seg weights (.pt) for ai/hybrid backends.")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--opening-fraction", type=float, default=DEFAULT_OPENING_FRACTION)
    parser.add_argument("--auto-imgsz", action="store_true", help="Enable automatic imgsz downscaling for large particles.")
    parser.add_argument("--scales-csv", default="", help="Optional scales.csv overriding nm_per_px per image_id.")
    parser.add_argument("--splits-csv", default="", help="Optional fixed splits CSV (source_id,split).")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"], help="Evaluate only one split from --splits-csv.")
    parser.add_argument("--image-root", default="", help="Optional fallback directory for resolving image files.")
    parser.add_argument("--include-border", action="store_true")
    parser.add_argument("--reference-name", default="manual_from_scratch")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    result = evaluate_metrology(
        args.reference_coco,
        args.out,
        backend_name=args.backend,
        model_path=args.model,
        confidence=args.confidence,
        apply_cleanup=not args.no_cleanup,
        opening_fraction=args.opening_fraction,
        auto_imgsz=args.auto_imgsz,
        scales_csv=args.scales_csv,
        splits_csv=args.splits_csv,
        split=args.split,
        image_root=args.image_root,
        exclude_border=not args.include_border,
        reference_name=args.reference_name,
        no_figures=args.no_figures,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
