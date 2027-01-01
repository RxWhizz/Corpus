# Changelog

All notable changes to Corpus are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Corpus uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.3.0] - Unreleased

### Added

- **PyPI release preparation.** The Python core can be distributed as `corpus-tem` with
  optional MCP and AI extras. The release workflow checks TestPyPI before PyPI.
- **The interface is now in Spanish and English.** A selector in the header changes the language at
  once, also with results on screen, and the choice is remembered. The first time it follows the
  system: Spanish if the system is in Spanish, English otherwise. The page to review proposed masks
  has the same selector. Files, column names and measured values do not depend on the language.

### Changed

- **Tidier repository root.** `build-ubuntu.sh` and `corpus-launch.sh` are now in `scripts/`,
  `sources.example.csv` in `configs/`, the unused `Diameter-Measurement.py` and `python_script.py`
  in `scripts/legacy/`, and the original plans and screenshots in `docs/archive/`.

### Removed

- **The Corpus Builder tab.** The application now only measures particles. The same steps still run
  from the command line, see `corpus_pipeline/README.md`.

### Fixed

- The histograms of outer diameter, outer axes and shell thickness use the bin width of the carrier.
  They were using the one of the decoration. Measured values do not change.
- The Gaussian fit appears in the legend of the charts.

### Pending

- Run the pilot validation against expert manual/ImageJ measurements on real
  TEM images (see `docs/validation/README.md`).
- Replace the placeholder maintainer email in `package.json` before publishing
  `.deb`/`.rpm` packages (see `AUTHORS.md`).

## [1.2.0] - 2026-12-26

### Added

- **AI assistants can run the whole analysis.** `corpus-mcp` is a local MCP server with 12 tools,
  installed with `corpus-tem[mcp]`. It only reads the folders you allow.
- **`corpus` command** to inspect, measure, count, export and validate, with JSON output and
  documented exit codes. It never asks questions.
- **Python API** in `corpus.api`, with typed options and errors.
- **Batches** with a calibration and a sample for each image. One bad image does not stop the rest.
- **One folder per run**, so results are never overwritten: PNG masks, CSV tables, COCO annotations,
  size figures and a ZIP package.
- **Calibration states** `verified`, `provided`, `auto_detected` and `none`. A detected bar is never
  verified, and without a scale Corpus can measure in pixels.
- **Particle count** that does not count a core and its outer contour twice.
- **Official model registry**: `corpus models download` asks for the licence, downloads the package
  from Zenodo and verifies the weights against the SHA-256 published by the author.
- Guides for assistants in `AGENTS.md`, `llms.txt` and `docs/`.

### Changed

- **The fingerprint of AI runs covers every inference setting** and the full checksum of the model.
  AI fingerprints of earlier versions are not comparable; classical ones do not change.
- The measurement code moved from `measurement_modes.py` to `corpus/pipeline.py`. The options, files
  and results of `corpus-measure` and the application do not change.
- Ultralytics runs without network access or automatic installations while measuring. Set
  `YOLO_OFFLINE` or `YOLO_AUTOINSTALL` to decide otherwise.
- A model that does not segment, or a damaged file, gives a clear error.

## [1.1.2] - 2026-12-26

### Fixed

- **Installed copies can measure from a read-only folder.** The application saved
  its results next to its own code, which failed in the Linux AppImage and could
  fail in `Program Files`. Installed copies now use the `Corpus` folder inside the
  user's documents, or the folder set in `CORPUS_RESULTS_DIR`. Running from the
  source code does not change.
- The dataset tools explain that they need the source code when the application
  folder is read-only.

### Added

- Releases are only published after the packaged application measures a demo image
  on Linux, from a read-only folder, and on Windows.

## [1.1.1] - 2026-12-26

This version also brings to the installers everything listed under 1.1.0, which was
published on Zenodo only.

### Added

- **Installation with `pip`** — the measurement core installs from GitHub without
  the application, with the `corpus-measure` and `corpus-validate` commands.
- Guides to contribute and get help, a code of conduct, and issue and pull request
  templates.

### Fixed

- **AI proposals are no longer discarded by the preset limits.** The size and
  shape limits filled in for each sample type are tuned for the classical method
  and removed correct proposals without notice. With `ai`, and with `hybrid`
  when the model answers, only the limits changed by the user apply now.
  Proposals with an unusual shape are kept and flagged `irregular_shape`.
  `measurements.json` lists the limits left out in `limits_not_applied`.

### Changed

- The README is shorter, lists the Zenodo records and uses new images. Installation
  now asks for Node.js 22.12 or later, which Electron 44 requires.

## [1.1.0] - 2026-12-26

### Added

- **Optional AI segmentation** — `ai` and `hybrid` backends for YOLO-seg models,
  with mask clean-up, automatic image size and a validated overlap limit (0.65).
  The model is distributed separately under AGPL-3.0.
- **Review page** — local page to correct cores and outer contours, with optional
  YOLO and SAM proposals and a blind mode.
- **Training and evaluation tools** — fixed splits by article, Colab runner,
  Mask R-CNN baseline and a benchmark that reports diameter and shell errors.
- `CITATION.cff` and `.zenodo.json`.

### Changed

- Training no longer rotates or flips images vertically by default; 5-fold
  cross-validation showed no benefit.

## [1.0.0] - 2026-09-06

First release aimed at reproducibility and reviewability rather than new
measurement features.

### Added

- **`corpus` package** — the scientific core, importable and testable without
  Electron: `calibration`, `segmentation`, `measurement`, `metrology`,
  `review`, `io`, `validation`, `dev`.
- **Test suite** — 364 tests over synthetic fixtures, with no dependency on
  private TEM images. Covers calibration, particle measurement, core-shell
  metrology, watershed, filters, metadata schema, COCO export, the dataset
  pipeline, the segmentation backend contract, and end-to-end reproducibility.
- **Run provenance** — `measurements.json` now records `corpus_version`,
  `segmentation_backend`, and a `run_fingerprint` binding the image checksum to
  the measurement settings. Two runs with the same fingerprint are asserted to
  produce identical measurements.
- **Demo dataset** — `Examples/demo_dataset/`: six CC0 synthetic TEM phantoms
  with exact ground truth, COCO masks, provenance metadata, and versioned
  expected results for regression testing. Regenerates byte-for-byte from a
  fixed seed.
- **Validation harness** — `python -m corpus.validation` compares Corpus
  against a manual/ImageJ reference in one command, emitting CSV, JSON,
  Markdown and publication-ready figures with MAE, RMSE, bias, relative error,
  R² about the identity line, Pearson r, Bland–Altman limits, and explicit
  recall/precision. Uncomparable rows are counted and listed, never dropped.
- **Synthetic self-check** — a validation run against the demo phantoms'
  ground truth, committed under `docs/validation/synthetic_selfcheck/`.
- **Segmentation backend contract** — `SegmentationBackend` /
  `SegmentationResult` with `ClassicalBackend` and `ManualBackend`. Every
  measurement records which backend produced it. No ML runtime is imported by
  the classical path, and the tests assert it.
- **Continuous integration** — GitHub Actions running tests, lint, Python and
  Node syntax checks, demo-dataset integrity, and the smoke test on Linux and
  Windows, plus an Electron build smoke.
- **Release automation** — tag-triggered workflow building the Windows
  installer/ZIP and the Linux AppImage, with checksums, gated on the test
  suite and on the tag matching `package.json`.
- **Canonical smoke test** — `python -m corpus.dev.smoke` exercises
  measurement, demo integrity, the demo baseline, the dataset pipeline, split
  determinism, validation, and the backend contract.
- **Attribution** — `AUTHORS.md` distinguishing original author, current
  maintainer, third-party components, the derivative-work position, and data
  provenance.

### Changed

- **Repository metadata** — `package.json` description, homepage, repository
  URL, bug tracker, keywords and maintainer now point at `RxWhizz/Corpus`. All
  obsolete migration references and hard-coded local development paths are gone.
- **README** — rewritten around what a new visitor needs in the first minute,
  with the classical and AI subsystems clearly separated and limitations stated
  plainly.
- **`measurement_modes.py`** — reduced from ~1070 to ~520 lines by moving the
  scientific logic into `corpus/`. It keeps the same CLI contract and
  re-exports every name it previously defined, so existing imports still work.
  Verified byte-identical output across all four presets before and after.
- **Dataset manifest** — now records `file_sha256`, `annotation_review`,
  `skipped_review_labels` and `calibration_state` per image.
- **Dataset audit** — missing licence, source and checksum are surfaced for
  every image rather than only for the public demo layer; a missing manifest is
  now an error; a public-demo row without an accepted licence now fails instead
  of warning.
- **`measurements.json`** — written with sorted keys, so repeated runs produce
  a byte-identical file.

### Fixed

- **Scale-bar detection crashed on OpenCV 5.** `cv2.HoughLinesP` changed its
  return shape from `(N, 1, 4)` to `(N, 4)`; Corpus now handles both. Before
  this fix, automatic calibration raised an unhandled `IndexError` on any image
  where the Hough detector found a line.
- **Synthetic dataset generation crashed on small canvases.** A fine nm/px on a
  small frame produced a particle larger than the image and raised an opaque
  `low >= high` from the placement draw. Particle size is now clamped to the
  frame, and a genuinely unusable canvas raises a clear message.

[Unreleased]: https://github.com/RxWhizz/Corpus/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/RxWhizz/Corpus/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/RxWhizz/Corpus/releases/tag/v1.2.0
[1.1.2]: https://github.com/RxWhizz/Corpus/releases/tag/v1.1.2
[1.1.1]: https://github.com/RxWhizz/Corpus/releases/tag/v1.1.1
[1.1.0]: https://doi.org/10.5281/zenodo.25651733
[1.0.0]: https://github.com/RxWhizz/Corpus/releases/tag/v1.0.0
