# Battery XCT Particle Analyser

Segmentation and morphometry of active-material particles in nano-computed
tomography (nano-XCT) slices of battery electrodes.

> Part of [`nfto-neural-nets`](../README.md), the code and data repository for
> the NFTO nano-XCT segmentation manuscript. This folder holds the Streamlit
> application described in manuscript Section 2.8 and Figures 7–10. The model
> weights live in the repository's top-level [`models/`](../models/) folder.

Upload one slice or a whole stack; a U-Net with an EfficientNet-B0 encoder
predicts the particle phase, and the app reports calibrated size, shape and
orientation statistics for every particle in the field of view — with the
figures, tables and a method paragraph ready to export.

<!-- Add a screenshot here once you have one:
![Interface](docs/screenshot.png)
-->

---

## Contents

- [What it does](#what-it-does)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Using the app](#using-the-app)
- [Measured quantities](#measured-quantities)
- [Model performance](#model-performance)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Using the library without Streamlit](#using-the-library-without-streamlit)
- [Notes for contributors](#notes-for-contributors)
- [Licence and citation](#licence-and-citation)

---

## What it does

| Stage | Detail |
| --- | --- |
| **Input** | PNG, TIFF, JPEG or BMP, 8- or 16-bit, greyscale or colour. Multiple files at once. Decoded with `cv2.IMREAD_UNCHANGED`, so the source bit depth is preserved. |
| **Intensity conversion** | Explicit, user-selectable mapping to 8-bit. The legacy 16-bit-to-8-bit conversion the current weights were trained on is the default; min–max, percentile window and CLAHE are available as alternatives. |
| **Inference** | U-Net / EfficientNet-B0, sigmoid output. Reflect padding to a valid input size, optional flip-averaged inference (TTA) and optional overlapping-tile processing. |
| **Labelling** | Connected components with 4- or 8-connectivity, hole filling, minimum-area filter, optional watershed separation of touching particles, optional exclusion of edge-truncated particles. |
| **Morphometry** | 17 descriptors per particle via `scikit-image` `regionprops`, in pixels or micrometres. |
| **Output** | Interactive figures, particle table, descriptive statistics, size distributions, correlation plots, CSV/PNG/Markdown export. |

---

## Requirements

- **Python 3.11 – 3.13**  (developed and tested on 3.13)
- **~4 GB RAM** free (CPU inference on a 512 × 512 slice peaks around 2 GB)
- **~2 GB disk** for the virtual environment, plus 122 MB for the model weights
- **Git LFS** — the weights file is stored with LFS and a plain `git clone`
  fetches only a small text pointer in its place

A GPU is optional. On CPU a 512 × 512 slice takes roughly 3–10 s depending on
the machine; TTA is about 4× that.

> **Windows note:** TensorFlow ≥ 2.11 has no native Windows GPU support. On
> Windows the app runs on CPU regardless of the card fitted. For GPU
> acceleration use Linux, or WSL2 with the CUDA toolchain.

---

## Installation

### 1. Install Git LFS

The model weights (`models/best_battery_unet_1.keras` at the repository root,
122 MB) are tracked with Git LFS. Install it **before** cloning.

<details>
<summary><b>Windows</b></summary>

Download and run the installer from <https://git-lfs.com>, or:

```powershell
winget install GitHub.GitLFS
```
</details>

<details>
<summary><b>macOS</b></summary>

```bash
brew install git-lfs
```
</details>

<details>
<summary><b>Debian / Ubuntu</b></summary>

```bash
sudo apt-get install git-lfs
```
</details>

Then, once per machine:

```bash
git lfs install
```

### 2. Clone the repository

```bash
git clone https://github.com/qsarlab/nfto-neural-nets.git
cd nfto-neural-nets/app
```

If you cloned before installing LFS, fetch the real weights now:

```bash
git lfs pull
```

Check that it worked — the file should be ~122 MB, not ~130 bytes:

```bash
# macOS / Linux
ls -lh ../models/best_battery_unet_1.keras
# Windows PowerShell
Get-Item ..\models\best_battery_unet_1.keras | Select-Object Length
```

All remaining commands in this README are run from the `app/` folder.

### 3. Create a virtual environment

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
```

If activation is blocked by the execution policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
</details>

<details open>
<summary><b>macOS / Linux</b></summary>

```bash
python3 -m venv venv
source venv/bin/activate
```
</details>

### 4. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This pulls in TensorFlow and takes a few minutes.

---

## Running the app

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. The first run loads the 122 MB model
into memory, which takes 10–30 s; afterwards it is cached for the life of the
process.

To use weights stored elsewhere:

```bash
# macOS / Linux
BATSEG_MODEL=/path/to/weights.keras streamlit run app.py
# Windows PowerShell
$env:BATSEG_MODEL = "C:\path\to\weights.keras"; streamlit run app.py
```

Sample slices to try are under `sample_data/*/images/`, with the corresponding
reference masks in `sample_data/*/masks/` — 20 pairs across two charge states.
This is a demonstration subset, not an evaluation set; see
[`sample_data/README.md`](sample_data/README.md). The complete annotated
datasets are in the repository's [`data/`](../data/) folder.

---

## Using the app

### Recommended first run

1. Upload a slice and press **Run segmentation**.
2. Set **Voxel size (µm/px)** in the sidebar to your reconstruction's value —
   every length then switches from pixels to micrometres and the scale bar
   turns on. Leave it at 0 to work in pixels.
3. Turn on **Exclude edge-truncated particles** for any quantitative work;
   particles clipped by the field of view have meaningless size and shape.
4. If particles are visibly merged, enable **Separate touching particles**.

Some controls stay greyed out until their prerequisite is set — **Draw scale
bar on figures** needs a voxel size, because without one the app has no idea
how long a pixel is. Where that happens the sidebar says so underneath the
control.

### What forces a re-run, and what doesn't

Sidebar settings split into two groups:

| Applied instantly to the stored prediction | Requires pressing **Run segmentation** again |
| --- | --- |
| Probability threshold | Intensity conversion mode |
| Minimum particle area | Contrast percentiles |
| Hole filling | Flip-averaged inference (TTA) |
| Edge exclusion | Tiled inference |
| Watershed separation | |
| Connectivity | |
| Voxel size, rendering, colour map | |

The probability map is kept in session state, so re-thresholding is immediate —
no second forward pass. The app tells you when the displayed prediction is
stale.

### Tabs

- **Segmentation** — micrograph, overlay, the source intensity histogram with
  the chosen window marked, the raw probability field, and a heat map colouring
  particles by any descriptor.
- **Morphometry** — the full particle table plus descriptive statistics. With a
  stack loaded you can pool all slices into one table.
- **Distributions** — histograms with linear or log-spaced bins, D10/D50/D90 and
  span, and a scatter plot of any two descriptors with Pearson *r*.
- **Method & export** — full provenance, per-slice summary, and downloads:
  particle CSV, summary CSV, binary mask PNG, a Markdown methods paragraph you
  can paste into a manuscript, and a run-metadata JSON record. The selected
  intensity conversion is carried in all of them, so results produced under
  different preprocessing can never be pooled by accident.

---

## Measured quantities

Descriptors come from `scikit-image`'s `regionprops`. Lengths are in pixels, or
micrometres once a voxel size is set; ratios are dimensionless.

| Column | Definition |
| --- | --- |
| Area | Pixel count of the particle (holes filled, if that option is on) |
| Eq. diameter | Diameter of the disc with the same area, `sqrt(4A/π)` |
| Perimeter | Crofton estimate — less biased than chain-code length |
| Major / minor axis | Axes of the ellipse with the same second moments |
| Feret max | Maximum caliper diameter |
| Aspect ratio | Major / minor axis; ≥ 1 and rotation-invariant |
| Eccentricity | `sqrt(1 − (b/a)²)`; **0 for a circle**, → 1 when elongated |
| Circularity | `4πA/P²`; 1 for a perfect disc, lower when rough or elongated |
| Solidity | Area / convex-hull area; < 1 indicates concavities |
| Convexity | Convex-hull perimeter / perimeter; < 1 indicates a rough outline |
| Extent | Area / bounding-box area |
| Orientation | Major-axis angle from the horizontal, in [0, 180), increasing anticlockwise as displayed |
| Holes | Number of enclosed holes, `1 − Euler number` |
| Centroid x / y | Centre of mass in image coordinates |
| Edge | True when the particle touches the field of view and is therefore truncated |

Circularity is reported uncapped; values slightly above 1 occur for small,
heavily pixelated particles where the discrete perimeter underestimates the
true one. It is not clipped, so you can see when that is happening.

---

## Model performance

### Current model, legacy 8-bit preprocessing, padding cropped before evaluation

These are the results for the shipped weights (`best_battery_unet_1.keras`)
under the default `legacy_8bit` preprocessing, with the reflect padding removed
from the probability map before IoU was computed — manuscript Table 2. They are
produced by [`unet/evaluate.py`](../unet/evaluate.py) on the data in
[`data/`](../data/).

**Validation set** — 244 images (`page244`–`page487` of the primary stack)

| Max IoU | Median IoU | Mean IoU | Min IoU |
| --- | --- | --- | --- |
| 96.68 % | 93.61 % | 91.49 % | 61.92 % |

**AFC set** — 50 images

| Max IoU | Median IoU | Mean IoU | Min IoU |
| --- | --- | --- | --- |
| 95.06 % | 87.22 % | 87.50 % | 76.65 % |

**AFD set** — 50 images

| Max IoU | Median IoU | Mean IoU | Min IoU |
| --- | --- | --- | --- |
| 95.52 % | 85.27 % | 85.70 % | 76.25 % |

The three sets are reported separately and **must not be averaged or compared as
though they were one distribution**. They differ in size (244 / 50 / 50) and in
acquisition, and no paired test has been run across them. The AFC and AFD medians
sit 6–8 points below the validation set; whether that reflects a genuine domain
shift or sampling has not been established.

### Choice of default preprocessing

`legacy_8bit` is the recommended default because it matches the preprocessing
recorded in this model's contract — the transformation the shipped weights were
trained under — and because it produced the validated results above, the best
obtained for this model to date. The recommendation lives in the model contract
(`config.MODEL_CONTRACTS["best_battery_unet_1.keras"].recommended_preprocessing`)
rather than in the interface, so a future set of weights can declare its own.

The other conversion modes (full-range min–max, percentile window, CLAHE) remain
available as **experimental options** for images whose intensity distribution
differs from this dataset. They change what the network sees, so validate them
against your own reference masks before reporting, and do not pool results
obtained under different modes. An exploratory sensitivity analysis of all four
modes is recorded in
[`docs/preprocessing_validation.md`](docs/preprocessing_validation.md).

---

## Project layout

```
app/
├── app.py                       Streamlit interface
├── batseg/
│   ├── config.py                paths, model contract, defaults, palette
│   ├── imaging.py               bit-depth-aware decoding and intensity conversion
│   ├── inference.py             model loading, preprocessing, padded/tiled prediction
│   ├── morphometry.py           labelling and shape descriptors
│   ├── provenance.py            preprocessing records, methods prose, run metadata
│   ├── visuals.py               overlays, label maps, heat maps, scale bar
│   └── theme.py                 stylesheet injection and HTML helpers
├── assets/styles.css            interface stylesheet
├── docs/preprocessing_validation.md   exploratory sensitivity analysis
├── scripts/validate.py          scores each conversion mode on the sample data
├── tests/                       pytest suite (200 tests)
├── .streamlit/config.toml       Streamlit theme tokens
├── requirements.txt
├── requirements-dev.txt
├── LICENSE                      PolyForm Noncommercial 1.0.0
├── CHANGES.txt                  what changed from the original version, and why
└── sample_data/                 20 demonstration slices and reference masks
```

The weights are read from `../models/best_battery_unet_1.keras` (Git LFS,
122 MB); CI is defined in `../.github/workflows/app-tests.yml`.

Everything scientific lives in `batseg/` and is importable without Streamlit,
so the same code can be driven from a notebook or a batch script.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

200 tests across eight files:

| File | Covers |
| --- | --- |
| `test_imaging.py` | Bit-depth detection and preservation, every conversion mode, the legacy right-shift regression vector, determinism, colour collapse, hot pixels, malformed uploads |
| `test_preprocessing_contract.py` | The default is `legacy_8bit`, it comes from the model contract, a future model can declare its own, and the selected mode reaches the provenance and methods text |
| `test_inference.py` | ImageNet preprocessing, reflect padding for awkward sizes, crop round-trip, cropping before thresholding, no particles from mirrored padding, model loading |
| `test_morphometry.py` | Every shape descriptor, labelling, filtering, watershed separation, calibration |
| `test_visuals.py` | All renderers, colour maps, PNG round-trip, scale bar, empty-input handling |
| `test_theme.py` | HTML escaping (the page renders with `unsafe_allow_html`), number formatting, guards on the stylesheet — notably that no selector may clobber Streamlit's Material Symbols icon font — WCAG AA contrast for every text pair in both themes, and that no descriptor header can break a chart axis |
| `test_config_toml.py` | Streamlit theme validity: the exactly-ten chart-colour rule, hex validity, luminance monotonicity |
| `test_app_controls.py` | Every sidebar control carries a substantial tooltip, any control that can be greyed out says what would enable it, and changing the intensity conversion marks the stored prediction stale |

Descriptor tests use synthetic shapes with closed-form answers — a disc's
eccentricity must be 0, a 2:1 ellipse's must be 0.866, a 30 × 50 rectangle's
area must be exactly 1500 px — so a regression fails here rather than quietly
shifting published numbers.

Tests that need the weights file skip themselves if it is missing, so the suite
still runs on a clone made without Git LFS.

CI (`../.github/workflows/app-tests.yml`) runs the suite on Python 3.11, 3.12 and 3.13
against a checkout with LFS **disabled** — which both keeps the run fast and
proves the app still starts, and explains itself, when the weights are absent.

---

## Troubleshooting

**`ModelLoadError: ... is a Git LFS pointer file, not the real weights`**
The clone fetched the pointer instead of the file. Run `git lfs install`, then
`git lfs pull`.

**`Could not locate function 'swish'`**
You are loading the weights outside this app. Two symbols from the original
`segmentation_models` build are baked into the saved graph; call
`batseg.inference.register_custom_objects()` before `keras.models.load_model`,
or just use `batseg.inference.load_segmenter()`.

**The app is slow**
CPU inference is the floor here. Turn off TTA (4× cost), and leave tiled
inference off for images that already fit in one pass. Model loading happens
once per process, not per image.

**`streamlit: command not found`**
The virtual environment is not active. Re-run the activation step, or invoke it
as `python -m streamlit run app.py`.

**Activation blocked on Windows**
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.

**Upload rejected as too large**
Raise `maxUploadSize` in `.streamlit/config.toml` (currently 400 MB).

**Out of memory on a large image**
Enable **Tiled inference** in the sidebar; the image is then processed in
overlapping 512 px windows and feathered back together.

---

## Using the library without Streamlit

```python
from batseg import imaging, inference, morphometry

model = inference.load_segmenter()

# mode defaults to the weights' recommended conversion ("legacy_8bit").
image = imaging.load(open("slice_0001.png", "rb").read(), mode="legacy_8bit")
probability = inference.predict_probability(model, image.rgb)   # already cropped
mask = inference.binarise(probability, threshold=0.5)

settings = morphometry.AnalysisSettings(
    min_area_px=25,
    exclude_border=True,
    pixel_size_um=0.0325,      # calibrate to your reconstruction
)
particles, labels = morphometry.analyse(mask, settings)

print(particles[["rank", "area", "equivalent_diameter", "circularity"]].head())
particles.to_csv("particles.csv", index=False)
```

For a whole stack, loop over files and reuse the one loaded `model`.

---

## Notes for contributors

**Dependencies deliberately removed.** Earlier versions needed
`segmentation-models`, `efficientnet`, `image-classifiers`, `Keras-Applications`
and `albumentations`. None of the first four receive updates, and they force a
`SM_FRAMEWORK` environment hack at import time. The saved graph only needs two
symbols from them — `swish` (identical to `keras.activations.silu`) and
`FixedDropout` (a `Dropout` subclass that differs only during training) — which
`batseg/inference.py` now registers directly against Keras 3. `albumentations`
was used for a single centred reflect pad, now a call to `cv2.copyMakeBorder`.
The substitution is verified numerically: identical layer and parameter counts,
and outputs matching the original load path to within float32 kernel jitter
(max |Δ| ≈ 1.5 × 10⁻⁶ on a 512 × 512 input).

**Padding must be removed before analysis.** The network needs a side length
that is a multiple of 32 and at least 512, so images are reflect-padded. Earlier
versions measured particles on the *padded* mask, so mirrored copies at the
border were counted as real particles. `inference.PadBox` carries the crop box
and the probability map is cropped back before anything is measured.

**Descriptor conventions.** Every descriptor is measured on the same binary
region — hole filling, if enabled, happens once before labelling, so area,
moments and perimeter always describe one consistent object. Orientation is
derived from second central moments rather than from `cv2.fitEllipse`, whose
axis ordering is not guaranteed.

**Styling.** Design tokens live in two places that must stay in step:
`.streamlit/config.toml` (Streamlit's own widgets) and `assets/styles.css`
(everything else). Both light and dark themes are defined; the stylesheet
handles the OS preference and Streamlit's explicit `data-theme` override.

---

## Licence and citation

Released under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**.

**Commercial use is not permitted.** Any noncommercial purpose is: academic and
public research, teaching, personal study, experiment and testing for the
benefit of public knowledge. Use by charitable organisations, educational
institutions, public research organisations, public safety, health and
environmental bodies, and government institutions is permitted regardless of how
that work is funded. You may modify the code and redistribute it, provided
recipients also get these terms and the `Required Notice:` line from the licence
file. For commercial licensing, contact the authors.

The sample tomography data in `sample_data/` and the trained weights in
`../models/` are not covered by this licence: they are released under
[CC BY 4.0](../LICENSE-DATA), like the rest of the repository's data. Reuse
them for any purpose, citing the article.

If this tool contributes to a publication, please cite the repository and state
the model architecture (U-Net with EfficientNet-B0 encoder), the probability
threshold, and the voxel size used. The **Method & export** tab generates a
paragraph containing all of it.
