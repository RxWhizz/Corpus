<div align="center">

# Corpus

**Nanoparticle metrology and dataset curation for TEM images**

[![CI](https://github.com/RxWhizz/Corpus/actions/workflows/ci.yml/badge.svg)](https://github.com/RxWhizz/Corpus/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25651732.svg)](https://doi.org/10.5281/zenodo.25651732)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/RxWhizz/Corpus/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

[Quick start](#quick-start) ·
[AI assistants](#ai-assistants) ·
[AI segmentation](#ai-segmentation) ·
[Validation](#validation-and-limitations) ·
[Documentation](#documentation) ·
[Citation](#citation)

</div>

Corpus is an open-source desktop application that measures nanoparticles in
transmission electron microscopy (TEM) images, with a focus on core-shell
particles. It reports core diameter, outer diameter and shell thickness, and
keeps the scale calibration, the settings and the review status with every result.

It works offline with classical image processing. Optionally, it can use a
trained model that proposes cores and outer contours for a person to review.

![TEM panel of silica-coated gold nanorods, next to the cores and outer contours proposed by the Corpus model](https://raw.githubusercontent.com/RxWhizz/Corpus/main/docs/images/ai-segmentation.png)

<sub>Unedited proposals of the published model on a test image not used in training. TEM panel cropped from Candreva et al.,
<i>Nanomaterials</i> 2024, <a href="https://doi.org/10.3390/nano14191543">10.3390/nano14191543</a>,
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub>

## Features

- **Calibrated measurement.** Set the scale from the printed bar and measure
  spheres, rods, decorated particles or generic particles in nanometres.
- **Core-shell metrology.** Cores are paired with their outer contour to derive
  shell thickness, with implausible pairs flagged.
- **Human review.** Edit or reject any detection. Doubtful ones are marked
  `needs_review`; none is dropped without notice for being uncertain.
- **Reproducible results.** Each run stores its settings and a fingerprint of
  the image, the settings and the Corpus version.
- **Optional AI proposals.** YOLO segmentation, always subject to review.
- **AI assistants.** Claude, Gemini CLI and other agents can run the whole analysis through an MCP
  server, a command or Python. Corpus does the measuring, and it never invents a scale.
- **Dataset curation.** Image provenance, licences and checksums, COCO and YOLO
  export, and training splits that keep each source in a single group.

| Review table | Size distribution |
|---|---|
| ![Table of measured particles with edit and reject buttons](https://raw.githubusercontent.com/RxWhizz/Corpus/main/docs/images/review-basket.png) | ![Histogram of the core major axis](https://raw.githubusercontent.com/RxWhizz/Corpus/main/docs/images/distribution-summary.png) |

## Published records

The software, the trained model and its images are archived on Zenodo.

| Record | DOI | Licence |
|---|---|---|
| Corpus (software, all versions) | [10.5281/zenodo.25651732](https://doi.org/10.5281/zenodo.25651732) | MIT |
| Corpus v10 (YOLO11s-seg weights) | [10.5281/zenodo.25651702](https://doi.org/10.5281/zenodo.25651702) | AGPL-3.0 |
| Core-shell TEM dataset (214 images, 76 articles) | [10.5281/zenodo.25651650](https://doi.org/10.5281/zenodo.25651650) | CC BY; see each image |

## Installation

You need **Python 3.10 or later** and **[Node.js](https://nodejs.org/) 22.12 or
later**. The Node.js version packaged by some Linux distributions is older; check
yours with `node --version`.

**Linux**

```bash
sudo apt install -y git python3-venv libgtk-3-0 libnotify4 libnss3 libxss1 \
  libxtst6 xdg-utils libatspi2.0-0 libuuid1 libsecret-1-0

git clone https://github.com/RxWhizz/Corpus.git
cd Corpus
npm ci
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm run start
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/RxWhizz/Corpus.git
cd Corpus
npm.cmd ci
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd run start
```

Corpus uses the Python in `.venv` when there is one. To use another, set the
`PYTHON` environment variable to its full path.

Installers for Windows and Linux are on the
[Releases](https://github.com/RxWhizz/Corpus/releases) page. Version 1.0.0 does not
include AI segmentation, and the Linux AppImage cannot measure in versions before
1.1.2. They also need Python with the packages in `requirements.txt`.

The AppImage needs FUSE 2, which recent distributions do not include. Install it
(`libfuse2t64` on Ubuntu 24.04 or later, `libfuse2` before), or start the file with
`--appimage-extract-and-run`. The dataset tools need the source code installation.

**Command line only**

Install the Python core from PyPI:

```bash
python -m pip install corpus-tem
corpus --help
```

The pip package contains only the Python core and command-line tools. It does not install the
Electron desktop application; use the installers or source installation above for the desktop.

`corpus` measures images one by one or in batches, counts, exports and validates; see the
[command line guide](https://github.com/RxWhizz/Corpus/blob/main/docs/cli.md). `corpus-measure` takes the same options as `measurement_modes.py`
and writes its results to the current folder. `corpus-validate` compares results with reference
measurements.

## Quick start

The repository includes six synthetic images with known dimensions, so you can
try it without your own data. The interface is in English and Spanish: change
it with the selector in the header.

1. Set **Workflow** to *Advanced*.
2. Load `Examples/demo_dataset/images/demo_001_core_shell_spheres.png`.
3. Set **1. Shape** to *Core-shell spheres* and **3. Scale length (nm)** to `100`.
4. Under **Particle filters**, set the core radius (*Au/Core*) from `5` to `40` nm and the
   outer radius (*SiO2/Outer*) from `30` to `90` nm.
5. Click **Mark scale bar** and mark both ends of the white bar.
6. Process the image, review the table and export it with **Export CSV**.

The same measurement from the command line, with the Python of `.venv`:

```bash
python measurement_modes.py \
  --image Examples/demo_dataset/images/demo_001_core_shell_spheres.png \
  --scale 100 --manual-scale-px 100 --shape-preset spheres --mode both \
  --au-min-radius 5 --au-max-radius 40 \
  --sio2-min-radius 30 --sio2-max-radius 90
```

Both give four paired particles, with a mean core diameter of 39.5 nm, outer
diameter of 105.0 nm and shell thickness of 32.8 nm.

> **Set the radius limits for your sample.** They decide which particles are
> measured with the classical method, and the values filled in by each shape are
> only a starting point.

## AI assistants

You can ask an assistant to analyse your images instead of learning the application:

> Count the nanoparticles in these TEM images, measure their cores and shells, and give me the
> annotated images and the statistics.

Install Corpus with its [MCP](https://modelcontextprotocol.io) server (Python 3.11 or later), and
connect it to a client on your computer, such as Claude Code:

```bash
python -m pip install "corpus-tem[mcp]"
claude mcp add corpus -- corpus-mcp --allow-dir /path/to/micrographs
```

The assistant asks you for the scale, runs Corpus and returns annotated JPG images, PNG masks, CSV
and JSON files, and warnings. The server only reads the folders you allow and does not send your
images anywhere, but the assistant receives the results and a reduced annotated image. Assistants
that only run in a browser cannot use it.

- [MCP server](https://github.com/RxWhizz/Corpus/blob/main/docs/mcp.md): setup for Claude Desktop, Claude Code and Gemini CLI, tools and security
- [Complete example](https://github.com/RxWhizz/Corpus/blob/main/docs/agent-integration.md): from the image to the report, and how to read it
- [Python API](https://github.com/RxWhizz/Corpus/blob/main/docs/api.md) and [command line](https://github.com/RxWhizz/Corpus/blob/main/docs/cli.md)

## AI segmentation

The optional AI runtime uses Ultralytics (AGPL-3.0). The model is separately licensed
AGPL-3.0, is a separate download and never runs unless you select it. Install its
runtime in your Python environment and download the weights from
[Zenodo](https://doi.org/10.5281/zenodo.25651702):

```bash
python -m pip install "corpus-tem[ai]"
corpus-measure --image image.png --scale 100 --manual-scale-px 267 \
  --shape-preset pellets --mode both --backend ai --model corpus_v10_best.pt
```

`corpus models download corpus-v10 --accept-license AGPL-3.0` downloads and verifies the same
file for the `corpus` command and the MCP server.

In the application, set **Motor de segmentación** to *IA* and choose the `.pt`
file. The size and shape limits of each sample type do not apply to the model;
only those you change under **Particle Filters** do.

**Performance of the published model**

| Evaluation | Images / articles | F1 | Mean diameter error |
|---|---|---|---|
| Test set | 27 / 9 | 94.0 | 4.46 % |
| Same recipe, 5-fold cross-validation by article | 148 / 51 | 91.4 | 4.50 % |

F1 is computed at a mask IoU of 0.5. No article is shared between training and
evaluation. Cross-validation retrains the model for each fold, and is the better
guide to what to expect on new articles. Shell thickness is less reliable, with a
mean error of 11.7 % per particle on the test set.

These figures compare the model with model-assisted labels reviewed by one person,
in pixels. They do not establish accuracy in nanometres. The training and
evaluation notes are in Spanish: [model](https://github.com/RxWhizz/Corpus/blob/main/docs/entrenamiento-v10.md) and
[dataset](https://github.com/RxWhizz/Corpus/blob/main/docs/conjunto-v11.md).

## Results and reproducibility

| Output | Contents |
|---|---|
| `measurements.json` | Settings, calibration, measurements, flags, review status and run fingerprint |
| `processed_image.jpg` | Image with the detections drawn on it |
| `diameters.txt` | Plain list of diameters, kept for compatibility |

They are saved in the folder of the source code or, with an installer, in `Corpus`
inside your documents. Each measurement replaces the previous one, so export or copy the
results you want to keep. Set `CORPUS_RESULTS_DIR` to use another folder.

The `corpus` command, the API and the MCP server create a new folder for each run instead, with
[more files](https://github.com/RxWhizz/Corpus/blob/main/docs/api.md#files-of-a-run): CSV tables, PNG masks, COCO annotations and figures.

Two runs with the same fingerprint give the same measurements with the classical
method; the test suite checks this end to end. An automatically detected scale is
always flagged so that you can confirm it by hand.

## Validation and limitations

Against synthetic images of known geometry, the classical method finds all 20
reference particles, plus one false detection, with a mean absolute error of 1.3 %
in overall diameter. It misses 3 of 12 cores, all in the low-contrast image
([report](https://github.com/RxWhizz/Corpus/blob/main/docs/validation/synthetic_selfcheck/report.md)). This is a check of the
software, not evidence of accuracy on real samples.

**Agreement with blind expert measurements on real TEM images has not been
established yet.** Keep this in mind before using the results in a publication.

- Low contrast can make the classical method miss cores entirely. Corpus warns
  about it, but the result still needs your review.
- Blurred edges make classical diameters slightly small: −1.4 % on outer diameters
  and −6.4 % on cores in the synthetic images.
- Watershed separation can split elongated particles, so it is off by default for rods.
- With fewer than eight particles, Corpus reports `insufficient_n` instead of
  assessing the size distribution.

The [validation guide](https://github.com/RxWhizz/Corpus/blob/main/docs/validation/README.md) explains how to compare Corpus
with your own reference measurements.

## Dataset curation and training

The tools in `training/` cover the path from open-access articles to a trained
model: source ingestion, figure extraction, label proposals, local review, COCO
and YOLO export, and evaluation. COCO is the master format, splits are
deterministic, and the audit fails if one source appears in two splits.

```bash
npm run training:synthetic-bundle    # try the whole export with synthetic data
npm run training:readiness           # report the state of the labels
npm run training:review              # open the local review page
npm run training:audit               # check a prepared dataset
```

An article's open licence does not always cover all its figures. Check the caption
too: reviews often reproduce figures from other publishers with permission.

## Documentation

| Guide | Contents |
|---|---|
| [AI assistants](https://github.com/RxWhizz/Corpus/blob/main/docs/agent-integration.md) | A complete analysis, how to calibrate and how to read the results |
| [MCP server](https://github.com/RxWhizz/Corpus/blob/main/docs/mcp.md) | Client setup, tools and security |
| [Command line](https://github.com/RxWhizz/Corpus/blob/main/docs/cli.md) and [Python API](https://github.com/RxWhizz/Corpus/blob/main/docs/api.md) | Commands, options, errors and result files |
| [Training guide](https://github.com/RxWhizz/Corpus/blob/main/training/README.md) | Labelling, dataset preparation, training and evaluation |
| [Validation guide](https://github.com/RxWhizz/Corpus/blob/main/docs/validation/README.md) | Comparison with reference measurements |
| [Dataset sources](https://github.com/RxWhizz/Corpus/blob/main/docs/dataset_sources.md) | Where images come from and licence rules |
| [Demo dataset](https://github.com/RxWhizz/Corpus/blob/main/Examples/demo_dataset/README.md) | The synthetic images and their exact dimensions |
| [Changelog](https://github.com/RxWhizz/Corpus/blob/main/CHANGELOG.md) | Changes in each version |

## Development

```bash
python -m pip install -r requirements-dev.txt
pytest tests -q                     # unit tests
ruff check .                        # lint
python -m corpus.dev.smoke          # end-to-end check without the interface
npm run qa:gui                      # drive the application with the demo image
```

| Path | Contents |
|---|---|
| `corpus/` | Calibration, segmentation, measurement, metrology, review and validation |
| `corpus/api.py`, `corpus/cli.py`, `corpus/mcp/` | Python API, `corpus` command and MCP server |
| `measurement_modes.py` | Command-line measurement, also used by the application |
| `main.js`, `render.js`, `index.html`, `i18n.js` | Electron application and its texts in both languages |
| `corpus_pipeline/`, `training/` | Dataset curation, training and evaluation |
| `tests/` | Test suite |
| `scripts/` | Demo data generators, Ubuntu build and launcher; `scripts/legacy/` keeps unused originals |
| `configs/` | Training settings, article lists and the image split |
| `docs/archive/` | Original project plans and old screenshots |

Bug reports, suggestions and contributions are welcome. See
[how to contribute](https://github.com/RxWhizz/Corpus/blob/main/CONTRIBUTING.md), [where to get help](https://github.com/RxWhizz/Corpus/blob/main/SUPPORT.md) and the
[code of conduct](https://github.com/RxWhizz/Corpus/blob/main/CODE_OF_CONDUCT.md).

## Citation

If you use Corpus in published work, please cite the version you used and report
the calibration method, the settings and the share of detections accepted in review.

> Ochoa Balderrama, L. G. (2026). *Corpus: TEM nanoparticle metrology and dataset
> curation* (Version 1.3.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25651732

```bibtex
@software{ochoa_corpus_2026,
  author    = {Ochoa Balderrama, Luis Gerardo},
  title     = {Corpus: {TEM} nanoparticle metrology and dataset curation},
  year      = {2026},
  version   = {1.3.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25651732},
  url       = {https://doi.org/10.5281/zenodo.25651732}
}
```

This DOI covers all versions and leads to the latest. Each version also has its own on
Zenodo. If you use the model or the images, please cite their records as well:
[10.5281/zenodo.25651702](https://doi.org/10.5281/zenodo.25651702) and
[10.5281/zenodo.25651650](https://doi.org/10.5281/zenodo.25651650).

## Licence and acknowledgements

Corpus is released under the [MIT License](https://github.com/RxWhizz/Corpus/blob/main/LICENSE). The model weights and the
images have their own licences, listed under [Published records](#published-records).

Developed by Luis Gerardo Ochoa Balderrama, Universidad de Sonora
([ORCID 0009-0001-0485-1895](https://orcid.org/0009-0001-0485-1895)).

Corpus grew out of
[Particle-Size-Distribution-Counter](https://github.com/Tesla-SHT/Particle-Size-Distribution-Counter)
by Tesla-SHT (2023, ISC licence). See [AUTHORS.md](https://github.com/RxWhizz/Corpus/blob/main/AUTHORS.md) and
[THIRD_PARTY_NOTICES.md](https://github.com/RxWhizz/Corpus/blob/main/THIRD_PARTY_NOTICES.md).
