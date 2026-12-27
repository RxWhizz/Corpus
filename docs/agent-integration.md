# Using Corpus from an AI assistant

A researcher can ask an assistant:

> Analyse these TEM images, count the nanoparticles, segment their cores and shells, measure them
> and give me the annotated images and the statistics.

The assistant understands the request, asks for what is missing and calls Corpus. Corpus does the
segmentation and the measurements. No language model takes part in them.

```text
Assistant ── MCP server ─┐
          ── corpus CLI ─┼── corpus.api ── corpus.pipeline ── results folder
          ── Python ─────┘                       │
Desktop application ── measurement_modes.py ─────┘
```

## Which images

2-D TEM images in PNG, JPEG, TIFF or BMP, with particles darker than the background. Images with
more than 8 bits are measured as 8-bit, and only the first frame of a multi-frame file is used;
Corpus warns about both. Convert microscope formats such as DM3 or DM4 first, and keep the pixel
size, because Corpus does not read it from the metadata.

## Choose a method

| Method | When | Needs |
|---|---|---|
| `classical` | Good contrast, or results that must be repeatable | Radius limits for the sample |
| `ai` | Core-shell particles that the classical method separates badly | Model, `ultralytics`, human review |
| `hybrid` | Like `ai`, with the classical method if the model finds nothing | The same, plus radius limits |

| Sample | `shape_preset` | `mode` |
|---|---|---|
| Core-shell spheres | `spheres` | `both` |
| Core-shell rods | `pellets` | `both` |
| Large carriers with small particles on them | `decorated` | `both` |
| Solid particles | `generic` | `au` |
| Outer contours only | `generic` | `sio2` |

The names `au` and `sio2` come from the first samples measured with Corpus: they mean dark cores
and outer contours, whatever the material.

## A complete analysis

This example uses a synthetic image of the repository, so anyone can repeat it. Its scale bar
represents 100 nm. Each step gives the MCP tool; the commands are in the
[command line guide](cli.md).

1. **Inspect.** `inspect_image` gives the size, the grey levels and possible problems.
2. **Settle the calibration.** `detect_scale_bar` proposes a bar of 100 px at (384, 484). The
   assistant shows it and asks: *"Does the bar measure 100 px, and how many nm does it represent?"*
   The researcher answers: *"Yes, 100 nm."*
3. **Measure.** `analyze_image` with `scale_nm=100`, `scale_px=100`, `calibration_confirmed=true`,
   `shape_preset="spheres"`, `mode="both"`, `core_radius_nm=[5, 40]`, `outer_radius_nm=[30, 90]`.
   The answer has the summary, a `run_id` and the annotated image.
4. **Check the annotated image.** Are there missing particles, or contours in the wrong place?
5. **Count.** `count_particles` gives 4 particles, all of them core-shell pairs.
6. **Statistics.** `get_statistics` gives a mean core diameter of 39.5 nm, outer diameter of
   105.0 nm and shell thickness of 32.75 nm, with n = 4.
7. **Deliver.** `export_results` with `figures` and `zip`. The run folder already has the annotated
   JPG, the PNG masks, the CSV tables and the JSON records.

A good final answer states the count, the sizes with n and SD, the calibration, the method and its
limits, how many particles need review, the warnings and where the files are. With four particles
it also says that they are too few to describe a distribution.

To run the whole demo dataset, with a calibration for each image, and compare it with its exact
geometry:

```bash
corpus batch --manifest Examples/agent_integration/demo_manifest.csv --output-dir results \
  --format csv,jpg,png,coco,figures,zip
python Examples/agent_integration/build_reference.py reference.csv
corpus validate --run results/run_<id> --reference reference.csv \
  --reference-name "synthetic ground truth"
```

It finds 21 particles. All 20 reference particles are matched and there is one false detection. In
the low-contrast image the 3 cores are missed, so core-shell sizes exist for 9 of 12 particles.

## Calibration

| State | Meaning |
|---|---|
| `verified` | Given explicitly, and the caller says that a person checked it |
| `provided` | Given explicitly, not checked by a person |
| `auto_detected` | Corpus found the bar. The length may be wrong: ask before using the sizes |
| `none` | Sizes are in pixels |

- Without a calibration Corpus refuses to measure in nanometres and says what to ask for.
- Only white bars are detected. For a black one, mark both ends with `scale_line`.
- A detected bar can never be marked as verified. After the researcher confirms it, pass its length
  as `scale_px`.
- If the given length does not match any bar in the image, there is a warning and the given value
  is used.
- Pixel units need their own limits (`core_radius_px`, `outer_radius_px`), because the default ones
  are nanometres.

## What is counted

- A core and its outer contour are **one** particle. This also applies to `generic`, which does not
  pair them: a core inside an outer contour is reported as `nested_cores_not_counted`.
- A core or an outer contour found alone counts as one particle and is marked for review.
- In `decorated`, the carriers are the particles. Decorations are reported apart.
- Particles cut by the border are left out by default, which slightly favours small particles.
- Detections outside the limits are not reported.

Every count is **preliminary**: it comes from automatic detections. `ready` means that no automatic
check failed. `needs_review` means that a person should look at the particle, and all the
proposals of the model are in that group. The review itself is done in the desktop application.

## Limits of the evidence

- Agreement with blind expert measurements on real TEM images **has not been established**.
- The published metrics of the model compare it with model-assisted labels, in pixels. They do not
  prove accuracy in nanometres or on other materials.
- Low contrast can hide cores completely from the classical method.
- Particles of one image are not independent. Compare samples with the means by image or sample
  (`between_images`, `between_samples`), not with the pooled SD.

## Citing

Cite the software ([10.5281/zenodo.25651732](https://doi.org/10.5281/zenodo.25651732)) with its
version and, if you used them, the model
([10.5281/zenodo.25651702](https://doi.org/10.5281/zenodo.25651702)) and the dataset
([10.5281/zenodo.25651650](https://doi.org/10.5281/zenodo.25651650)). Report the calibration, the
method, the limits and the share of detections accepted in review.
