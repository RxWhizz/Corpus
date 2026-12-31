# Corpus Pipeline

This pipeline runs from the command line. The application no longer has a tab for it. It keeps a public-corpus bias: sources without a clear reusable license are rejected by default.

## Phase 2 Scraper

The scraper is centralized in `scraper.py`. The older entrypoints remain as wrappers:

- `search_sources.py` -> `scraper.py validate`
- `download_sources.py` -> `scraper.py download`
- `extract_figures.py` -> `scraper.py extract`

Supported adapters:

- DOI resolver
- Zenodo API
- Figshare API
- PMC / NCBI HTML
- MDPI HTML
- generic HTML with detectable public license
- direct images only when already attached to an accepted source

## Workflow

1. Validate DOI or URL candidates: `search_sources.py --sources "..."`.
2. Download the accepted ones: `download_sources.py`.
3. Extract their figures: `extract_figures.py`.
4. Review each image: `curate_images.py --image-id ID --status accepted` (or `rejected`, `needs_review`).
5. Record the manual scale: `calibrate_images.py --image-id ID --scale-nm 50 --scale-px 212 --method manual`.
6. Enrich, edit, validate and hash records: `metadata.py` (see [Metadata Commands](#metadata-commands)).
7. Export: `export_dataset.py --coco`, `--yolo` or `--audit`.

`status.py` reports the current state of the corpus.

## Files

- `data/sources.csv`: source URL, DOI, license, decision, and download status.
- `data/images.csv`: extracted figure metadata, hashes, captions, and curation state.
- `data/calibration.csv`: manual `nm_per_px` calibration and metrology context.
- `data/annotations/coco_master.json`: master annotation scaffold.
- `data/training/yolo_seg/`: YOLO-seg training export used by audits and Colab packaging.
- `reports/audit.md`: public-corpus audit summary.
- `reports/scraper_audit.md`: source acceptance/rejection and extraction summary.
- `reports/metadata_audit.md`: metadata completeness and publication-readiness summary.

## License Policy

Accepted by default: CC BY, CC0, public domain, and equivalent open attribution licenses.

Rejected by default: missing license, closed publisher pages, CC BY-NC, CC BY-ND, and CC BY-NC-ND.

The scraper never downloads rejected sources into `data/raw/public/`.

## CLI Smoke Test

```powershell
python corpus_pipeline\scraper.py validate --sources "https://zenodo.org/records/4563942"
python corpus_pipeline\scraper.py download
python corpus_pipeline\scraper.py extract
python corpus_pipeline\scraper.py audit
```

## Metadata Commands

- `metadata.py enrich-source`: enriches source metadata from Zenodo API or HTML meta tags.
- `metadata.py hash-images`: calculates SHA256 hashes for extracted images.
- `metadata.py validate-metadata`: updates metadata status and writes `reports/metadata_audit.md`.
- `metadata.py update-source` / `update-image`: save manual edits.
