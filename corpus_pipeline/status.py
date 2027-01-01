import argparse
import csv

from common import (
    CALIBRATION_CSV,
    CALIBRATION_FIELDS,
    IMAGE_FIELDS,
    IMAGES_CSV,
    REVIEW_FIELDS,
    REVIEW_QUEUE_CSV,
    ROOT,
    SOURCE_FIELDS,
    SOURCES_CSV,
    print_json,
    read_csv,
)

TRIAGE_MANIFEST = ROOT / "data" / "interim" / "figures" / "triaged" / "figure_triage_manifest.csv"


def read_triage_rows():
    if not TRIAGE_MANIFEST.exists():
        return []
    with TRIAGE_MANIFEST.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description="Report the state of the corpus pipeline.")
    parser.parse_args()
    sources = read_csv(SOURCES_CSV, SOURCE_FIELDS)
    images = read_csv(IMAGES_CSV, IMAGE_FIELDS)
    calibrations = read_csv(CALIBRATION_CSV, CALIBRATION_FIELDS)
    review_queue = read_csv(REVIEW_QUEUE_CSV, REVIEW_FIELDS)
    triage_rows = read_triage_rows()

    print_json(
        {
            "ok": True,
            "message": "Corpus state loaded.",
            "sources": sources,
            "images": images,
            "calibrations": calibrations,
            "reviewQueue": review_queue,
            "triageRows": triage_rows,
            "summary": {
                "sources": len(sources),
                "acceptedSources": sum(1 for row in sources if row["decision"] == "accepted"),
                "images": len(images),
                "acceptedImages": sum(1 for row in images if row["curation_status"] == "accepted"),
                "rejectedImages": sum(1 for row in images if row["curation_status"] == "rejected"),
                "needsReview": sum(1 for row in images if row["curation_status"] == "needs_review"),
                "calibrated": sum(1 for row in images if row.get("nm_per_px")),
                "publicationReadySources": sum(1 for row in sources if row.get("license_status") == "accepted"),
                "licenseBlockedSources": sum(1 for row in sources if row.get("license_status") == "rejected_for_public_corpus"),
                "imagesMissingCaption": sum(1 for row in images if not (row.get("caption") or row.get("notes"))),
                "imagesMissingScale": sum(1 for row in images if not row.get("nm_per_px")),
                "imagesMissingChecksum": sum(1 for row in images if not row.get("file_sha256")),
                "metadataReadyImages": sum(1 for row in images if row.get("metadata_status") == "ready"),
                "triageRows": len(triage_rows),
                "triageTem": sum(1 for row in triage_rows if row.get("classification") == "tem"),
                "triageGraphs": sum(1 for row in triage_rows if row.get("classification") == "graph"),
                "triageAbstracts": sum(1 for row in triage_rows if row.get("classification") == "abstract_or_scheme"),
                "triageMixed": sum(1 for row in triage_rows if row.get("classification") == "mixed_figure"),
                "triageNeedsReview": sum(1 for row in triage_rows if row.get("classification") == "needs_review"),
                "triageTiles": sum(1 for row in triage_rows if row.get("tile_path")),
            },
        }
    )


if __name__ == "__main__":
    main()
