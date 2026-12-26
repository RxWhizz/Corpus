# README images

| File | What it shows |
|---|---|
| `docs/images/ai-segmentation.png` | The published v10 model on a test image: original panel, and proposed cores and outer contours |
| `docs/images/review-basket.png` | Review table of the application for the same image |
| `docs/images/distribution-summary.png` | Histogram of the core major axis from the same run |

All three use panel `au_sio2_v4_011` of the
[published dataset](https://doi.org/10.5281/zenodo.25651650), cropped from Fig. 1a of
Candreva et al., *Nanomaterials* 2024,
[10.3390/nano14191543](https://doi.org/10.3390/nano14191543), CC BY 4.0. It is in the
test split, so the model was not trained on it.

Settings of the run: *Advanced* workflow, rods, 100 nm scale marked by hand (267 px),
radius limits 1–500 nm and minimum elongation 1.

## Replacing them

- Use the demo dataset, or an image whose licence allows it, and credit it in the README.
- Never use private TEM data: these images are published.
- Aim for about 1400 px wide, PNG, light theme, and only the window.
