# Python API

```python
from corpus.api import analyze_batch, analyze_image, count_particles, export_results, get_statistics

result = analyze_image(
    "sample.png",
    scale_nm=100, scale_px=212, calibration_confirmed=True,
    shape_preset="spheres", mode="both",
    core_radius_nm=(5, 40), outer_radius_nm=(30, 90),
    output_dir="results",
)
result.summary["particle_count"]
result.measurements                       # one dictionary per object
count_particles(result, structure="paired")
get_statistics(result)["pooled"]["shell_thickness"]
export_results(result, ["figures", "zip"])

batch = analyze_batch(input_dir="images", manifest="calibration.csv", output_dir="results")
```

Functions do not print, ask, exit or change the working directory. Without `output_dir`,
`analyze_image` writes nothing.

| Function | Returns |
|---|---|
| `analyze_image(path, *, output_dir, formats, sample_id, options, **options)` | `AnalysisResult` |
| `analyze_batch(images, *, input_dir, manifest, output_dir, on_progress, should_cancel, **options)` | `AnalysisResult` |
| `inspect_image(path)`, `detect_scale_bar(path)` | Dictionary |
| `count_particles(run, *, structure, review, min_diameter, max_diameter...)` | Dictionary |
| `get_statistics(run, *, image_id, subset)` | Dictionary |
| `get_results(run, *, image_id, offset, limit)` | Dictionary |
| `export_results(run, formats)` | Dictionary |
| `validate_measurements(run, reference_csv)` | Dictionary |
| `get_capabilities()`, `list_models()`, `download_model(id, accept_license=...)` | Dictionary or list |

`run` is an `AnalysisResult`, the folder of a run, or its id together with `output_dir`.

## Options

They are the fields of `AnalysisOptions`. Unknown or contradictory options raise `ParameterError`.

| Option | Default | |
|---|---|---|
| `backend` | `"classical"` | `"ai"` and `"hybrid"` need a model |
| `shape_preset` | `"generic"` | `"spheres"`, `"pellets"`, `"decorated"` |
| `mode` | `"au"` | `"au"` cores, `"sio2"` outer contours, `"both"` |
| `scale_nm` with `scale_px` or `scale_line` | | Length of the bar. `scale_nm` alone uses the detected bar |
| `nm_per_px` | | Instead of the bar |
| `calibration_confirmed` | `False` | A person checked the explicit calibration |
| `pixel_units` | `False` | Measure in pixels, without calibration |
| `core_radius_nm`, `outer_radius_nm` | 1-50, 20-500 | `(min, max)`. Set them for the sample |
| `core_radius_px`, `outer_radius_px` | | Required with `pixel_units`, except for `"ai"` |
| `circularity`, `elongation` | | `(min, max)` |
| `exclude_edges` | `True` | Leave out particles cut by the border |
| `watershed` | `"auto"` | Separate touching particles; `"auto"` is off for `"pellets"` |
| `watershed_min_distance_factor` | `0.55` | Higher separates more |
| `contrast_strategy`, `gray_range` | `"dark_particles"` | `"bright_shells"`, or `"manual_gray_range"` with `(min, max)` |
| `include_holes` | `False` | Keep internal voids of outer contours |
| `model` | installed one | Registered id or path to a `.pt` file you trust |
| `ai_confidence` | `0.25` | |
| `mask_cleanup`, `cleanup_opening_fraction`, `auto_image_size` | `True`, `0.2`, `True` | Validated defaults |
| `device` | automatic | For example `"cpu"` |
| `numbered_overlay` | `False` | Write the object numbers on the annotated image |

With `ai`, and with `hybrid` when the model answers, only the limits you set are applied.

## Errors

All are subclasses of `corpus.errors.CorpusError`, with `code`, `hint`, `details` and `to_dict()`.
The most useful are `CalibrationRequiredError`, `ParameterError`, `ImageReadError`, `ModelError` and
`LimitExceededError`. In a batch, the error of one image goes to `summary["errors"]` and the others
continue.

## Files of a run

Every analysis creates a new folder. Existing results are never overwritten, and simultaneous
analyses do not mix.

```text
results/run_<id>/
    manifest.json               images with SHA-256, options, status, versions, files with checksum
    summary.json                counts, statistics, warnings and errors
    measurements.csv            one row per object
    statistics.csv              by run, image and sample
    annotations_coco.json       coco
    figures/size_distribution.png   figures
    run_<id>.zip                zip
    image_001/
        measurements.json       full record
        segmentation.json       contours that were measured, COCO format
        processed_image.jpg     jpg: image with the segmentation drawn on it
        masks/core_labels.png   png: 16 bits, each particle with its mask_label
        masks/core_mask.png     png: 0 or 255
        masks/outer_labels.png, masks/outer_mask.png
```

- The default formats are `json`, `csv`, `jpg` and `png`. The rest are `coco`, `figures` and `zip`.
- `measurements.json` has every key of the `corpus-measure` file plus `units`, `calibration`,
  `counts`, `provenance` and `count_role`.
- The columns and values state their unit. A size that was not measured is empty, not zero.
- `mask_label` links the masks, the COCO contours and the measurements. If two particles of the same
  class overlap, the mask gives the shared pixels to the last one; the COCO contours stay complete.
- `manifest.json` has the original path of each image. The ZIP leaves it out, so it can be shared.
- COCO annotations are predictions, not reviewed ground truth.

## Reproducibility

`run_fingerprint` joins the SHA-256 of the image, the Corpus version and a hash of the settings that
affect the numbers.

- **Classical method in nanometres:** the same fingerprint gives the same measurements, and the hash
  is the same as in Corpus 1.0 and 1.1.
- **AI, hybrid or pixels:** since 1.2 the hash also covers the SHA-256 of the model, confidence,
  overlap limit, inference size, mask clean-up, device and units (`settings_schema: 2`). Earlier
  versions left them out, so their AI fingerprints are not comparable.

With a model the fingerprint identifies the analysis but does not promise identical numbers: another
GPU, driver or library version can change them slightly. `provenance` therefore records the device
and versions, the method requested and used, the fallback and its reason, and the limits applied.
