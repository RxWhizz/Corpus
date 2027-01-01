# Command line

`corpus` gives every function of Corpus in a terminal. It never asks questions, so scripts and AI
agents can use it. `corpus-measure` and `corpus-validate` still work as before.

```bash
python -m pip install corpus-tem
corpus --help
```

The PyPI package contains the Python core only. Install the Electron desktop app separately
from [Releases](https://github.com/RxWhizz/Corpus/releases). From a clone, `python -m corpus` does the same.

| Command | Does |
|---|---|
| `corpus info` | Version, methods, limits of use, citation |
| `corpus inspect` | Describes an image and proposes scale bars |
| `corpus analyze` | Measures one image |
| `corpus batch` | Measures several images in one run |
| `corpus count` | Counts particles of a run, or of an image without saving anything |
| `corpus stats` | Statistics of a run |
| `corpus results` | Summary, files and measurements of a run |
| `corpus export` | Writes more formats from a run, without measuring again |
| `corpus validate` | Compares a run with reference measurements |
| `corpus models list`, `corpus models download` | Official models |
| `corpus mcp` | Starts the [MCP server](mcp.md) |

## Examples

Measure one image. The bar represents 100 nm and is 100 px long:

```bash
corpus analyze --image Examples/demo_dataset/images/demo_001_core_shell_spheres.png \
  --scale 100 --manual-scale-px 100 \
  --shape-preset spheres --mode both \
  --core-radius-nm 5 40 --outer-radius-nm 30 90 \
  --output-dir results --format json,csv,jpg,png
```

```text
Run 20261226T234154Z_a8dd9fa6: completed
Images: 1 analysed, 0 failed, 0 skipped
Particles: 4 (automatic checks passed: 4, to review: 0)
Calibration: provided
  core_diameter: mean 39.5 nm, SD 7, n = 4
  diameter: mean 105 nm, SD 14.28, n = 4
  outer_diameter: mean 105 nm, SD 14.28, n = 4
  shell_thickness: mean 32.75 nm, SD 3.775, n = 4
Warning: Nobody confirmed the given calibration (calibration_confirmed is off). [image_001]
Results: results/run_20261226T234154Z_a8dd9fa6
```

Other ways to give the scale: `--scale-line X1 Y1 X2 Y2` instead of `--manual-scale-px`,
`--nm-per-px 0.47` instead of both, or `--scale` alone to use the detected bar, which stays
unconfirmed. Add `--calibration-confirmed` if a person checked it.

Count without a scale. The limits are then in pixels:

```bash
corpus count --image sample.png --pixel-units --core-radius-px 5 40
```

Measure a folder, with a calibration for each image:

```bash
corpus batch --input-dir images --manifest calibration.csv --output-dir results
```

```csv
image,sample_id,scale_nm,scale_px,calibration_confirmed,core_radius_nm
grid1_a.tif,batch-07,100,212,true,5;40
grid1_b.tif,batch-07,50,265,true,5;40
```

Valid columns are `image`, `sample_id`, `notes`, `scale_nm`, `scale_px`, `scale_line`, `nm_per_px`,
`calibration_confirmed`, `shape_preset`, `mode`, `core_radius_nm`, `outer_radius_nm`,
`core_radius_px`, `outer_radius_px` and `watershed`. Empty cells use the options of the command.
Paths start at `--input-dir` or, without it, at the folder of the CSV. Two identical images are
measured once.

Use the model. Its licence is AGPL-3.0, separate from Corpus:

```bash
python -m pip install "corpus-tem[ai]"
corpus models download corpus-v10 --accept-license AGPL-3.0
corpus analyze --image sample.png --backend ai --scale 100 --manual-scale-px 212 --mode both
```

Compare with your own measurements. The CSV needs `image_id` (file name), `center_x` and `center_y`
in pixels, and any of `reference_diameter_nm`, `reference_core_nm`, `reference_outer_nm` and
`reference_shell_nm`. If two images of the run have the same file name, write their id instead, such
as `image_002`; `manifest.json` says which file each one is:

```bash
corpus validate --run results/run_<id> --reference manual.csv
```

## Output for programs

`--json` prints one JSON document on stdout, also for errors:
`{"ok": false, "error": {"code": ..., "message": ..., "hint": ...}}`. Progress and logs go to
stderr; `--quiet` turns progress off.

| Exit code | Meaning |
|---|---|
| 0 | Done |
| 1 | Failed |
| 2 | Wrong command line |
| 3 | The calibration is missing or not valid |
| 4 | Batch finished, but some images failed |
| 5 | The model or the AI runtime is missing or not valid |
| 130 | Cancelled. The finished images are kept |

The files of a run are described in the [API guide](api.md#files-of-a-run).

## `corpus` or `corpus-measure`

`corpus-measure` has the options of the desktop application and always writes the same three files
in the current folder. For new work, use `corpus`: it keeps every run, takes several images and
states the calibration. With the same settings, the measurements are identical.
