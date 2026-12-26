import argparse
import json
import shutil
from pathlib import Path

from audit_labeling_readiness import DEFAULT_REPORT, readiness_audit
from build_review_batch import build_review_batch
from export_label_studio_package import export_package
from extract_paper_figures import extract_batch
from ingest_sources import ingest_sources
from triage_pdf_figures import run_triage

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "sources.csv"
DEFAULT_PDFS = ROOT / "data" / "external" / "papers"
DEFAULT_EXTRACTED = ROOT / "data" / "interim" / "figures" / "pdf_extracted"
DEFAULT_TRIAGE = ROOT / "data" / "interim" / "figures" / "triaged"
DEFAULT_REVIEW_BATCH = ROOT / "data" / "annotations" / "core_shell_review_v0"
DEFAULT_LABEL_STUDIO = ROOT / "data" / "annotations" / "label_studio_core_shell_v0"
DEFAULT_PIPELINE_REPORT = ROOT / "reports" / "semiauto_pipeline_report.md"


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def clean_dir(path):
    path = Path(path).resolve()
    data_root = (ROOT / "data").resolve()
    if data_root not in path.parents and path != data_root:
        raise SystemExit(f"Refusing to clean outside data/: {path}")
    if path.exists():
        shutil.rmtree(path)


def pipeline(args):
    steps = []

    if not args.skip_ingest:
        sources = Path(args.sources)
        if sources.exists():
            ingest = ingest_sources(
                sources,
                args.pdfs,
                dry_run=args.dry_run_ingest,
                allow_needs_review=args.allow_needs_review_sources,
            )
            steps.append(
                {
                    "step": "ingest_sources",
                    "ok": True,
                    "sources": len(ingest["rows"]),
                    "downloaded": len(ingest["download_rows"]),
                }
            )
        else:
            steps.append({"step": "ingest_sources", "ok": False, "message": f"Missing sources CSV: {sources}"})

    if not args.skip_extract:
        if args.clean_extract:
            clean_dir(args.extracted)
        rows = extract_batch(args.pdfs, args.extracted, min_size=args.min_size)
        steps.append(
            {
                "step": "extract_paper_figures",
                "ok": True,
                "pdfs": len(rows),
                "images": sum(int(row.get("extracted") or 0) for row in rows),
            }
        )

    if not args.skip_triage:
        triage = run_triage(
            args.extracted,
            args.triage,
            tile_size=args.tile_size,
            overlap=args.overlap,
            clean=args.clean_triage,
            report_path=args.triage_report,
        )
        steps.append(
            {
                "step": "triage_pdf_figures",
                "ok": not triage["errors"],
                "rows": triage["rows"],
                "counts": triage["counts"],
                "tiles": triage["tiles"],
            }
        )

    if not args.skip_review_batch:
        if args.clean_review_batch:
            clean_dir(args.review_batch)
        review = build_review_batch(
            args.triage,
            args.review_batch,
            include_mixed=args.include_mixed,
            near_duplicate_distance=args.near_duplicate_distance,
        )
        steps.append(
            {
                "step": "build_review_batch",
                "ok": True,
                "images": review["images"],
                "duplicates": review["duplicates"],
            }
        )

    if not args.skip_label_studio:
        if args.clean_label_studio:
            clean_dir(args.label_studio)
        label_studio = export_package(
            args.review_batch,
            args.label_studio,
            include_needs_review=not args.exclude_needs_review,
        )
        steps.append({"step": "export_label_studio_package", "ok": True, "tasks": label_studio["tasks"]})

    readiness_args = argparse.Namespace(
        triage=str(args.triage),
        review_batch=str(args.review_batch),
        label_studio=str(args.label_studio),
        label_studio_export=str(args.label_studio / "result.json"),
        coco=str(ROOT / "data" / "annotations" / "coco_master.json"),
        yolo=str(ROOT / "data" / "training" / "yolo_seg"),
        bundle=str(ROOT / "data" / "training" / "colab_bundle" / "corpus_colab_training_bundle.zip"),
        report=str(args.readiness_report),
    )
    readiness = readiness_audit(readiness_args)
    payload = {
        "ok": readiness["ok"] and all(step.get("ok", False) for step in steps if step["step"] != "ingest_sources"),
        "message": f"Semi-auto pipeline finished: {readiness['deliverable']['state']}. {readiness['deliverable']['next_action']}",
        "steps": steps,
        "deliverable": readiness["deliverable"],
        "readiness_report": rel(args.readiness_report),
        "pipeline_report": rel(args.pipeline_report),
        "label_studio_package": rel(args.label_studio),
    }
    write_pipeline_report(args.pipeline_report, payload)
    return payload


def write_pipeline_report(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Corpus Semi-Automated Pipeline",
        "",
        f"- OK: {payload['ok']}",
        f"- State: `{payload['deliverable']['state']}`",
        f"- Next action: {payload['deliverable']['next_action']}",
        f"- Label Studio package: `{payload['label_studio_package']}`",
        f"- Readiness report: `{payload['readiness_report']}`",
        "",
        "## Steps",
    ]
    for step in payload["steps"]:
        details = ", ".join(f"{key}={value}" for key, value in step.items() if key not in {"step", "ok"})
        lines.append(f"- {step['step']}: {'OK' if step.get('ok') else 'CHECK'}" + (f" ({details})" if details else ""))
    lines.extend(
        [
            "",
            "## Notes",
            "- If extraction reports `pdfs=0` but triage has rows, the run used figures already present in `data/interim/figures/pdf_extracted`.",
            "- Prelabels are triage decisions only. YOLO training still requires reviewed `Au_core` and `SiO2_outer` polygons.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run the semi-autonomous Corpus ingestion-to-Label-Studio pipeline.")
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--pdfs", default=str(DEFAULT_PDFS))
    parser.add_argument("--extracted", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--triage", type=Path, default=DEFAULT_TRIAGE)
    parser.add_argument("--review-batch", type=Path, default=DEFAULT_REVIEW_BATCH)
    parser.add_argument("--label-studio", type=Path, default=DEFAULT_LABEL_STUDIO)
    parser.add_argument("--triage-report", type=Path, default=ROOT / "reports" / "figure_triage_audit.md")
    parser.add_argument("--readiness-report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--pipeline-report", type=Path, default=DEFAULT_PIPELINE_REPORT)
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-triage", action="store_true")
    parser.add_argument("--skip-review-batch", action="store_true")
    parser.add_argument("--skip-label-studio", action="store_true")
    parser.add_argument("--dry-run-ingest", action="store_true")
    parser.add_argument("--allow-needs-review-sources", action="store_true")
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--exclude-needs-review", action="store_true")
    parser.add_argument("--clean-extract", action="store_true")
    parser.add_argument("--clean-triage", action="store_true")
    parser.add_argument("--clean-review-batch", action="store_true")
    parser.add_argument("--clean-label-studio", action="store_true")
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--near-duplicate-distance", type=int, default=4)
    args = parser.parse_args()
    result = pipeline(args)
    print(json.dumps(result, ensure_ascii=True))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
