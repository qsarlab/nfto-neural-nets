# nfto-neural-nets

Code, data, trained model and results for the manuscript

> **Nano-scale NFTO cathode microstructure based on AI-assisted segmentation of nano-XCT slices**<br>
> F. Stoliński, E. Zschech, K. Kutukova, M. Bednarski, J. Nurkiewicz, A. Mikołajczyk, R. Grochowski, M. Gromelski<br>
> *submitted, 2026*

Laboratory nano-XCT virtual slices of a sodium iron titanate oxide (NFTO)
cathode are segmented into active material and background in two ways:
zero-shot with the Segment Anything Model 2.1, and with a U-Net
(EfficientNet-B0 encoder) trained from scratch on 1–50 annotated slices. The
repository contains the annotated data, the scripts that produced every table
and figure in the manuscript, the trained U-Net, and the Battery XCT Particle
Analyser app that measures 2D cross-sections of the segmented particles.

## Contents

| Folder | What it holds |
| --- | --- |
| [`data/`](data/) | 588 annotated slices: primary stack (training pool + validation set), AFC and AFD test sets, split lists, checksums |
| [`unet/`](unet/) | U-Net learning-curve training, evaluation and plotting |
| [`sam2_baseline/`](sam2_baseline/) | SAM 2.1 installation, grid search and evaluation |
| [`models/`](models/) | the trained U-Net used in the manuscript and the app (Git LFS) |
| [`results/`](results/) | the published figures and scores, plus per-slice IoU |
| [`app/`](app/) | Battery XCT Particle Analyser (Streamlit) |
| [`envs/`](envs/) | exact package versions of the environments that produced the results |

## Manuscript → repository

| Manuscript | Content | Script | Output in [`results/`](results/) |
| --- | --- | --- | --- |
| Section 2.5 | SAM 2.1 grid search, 36 configurations | `sam2_baseline/param_sweep.py` | `sam2/param_sweep.csv` |
| Table 1 | SAM 2.1 IoU on validation, AFC, AFD | `sam2_baseline/evaluate.py` | `sam2/summary.csv`, `sam2/*_per_image_iou.csv` |
| Figures 2–3 | SAM 2.1 best and worst three slices | `sam2_baseline/evaluate.py` | `sam2/fig2_validation_best3.png`, `sam2/fig3_validation_worst3.png` |
| Figure 4 | U-Net learning curve, *n* = 1–50 | `unet/train_learning_curve.py`, `unet/plot_learning_curve.py` | `unet/learning_curve.csv`, `unet/fig4_learning_curve.png` |
| Table 2 | U-Net (*n* = 1) IoU on validation, AFC, AFD | `unet/evaluate.py` | `unet/summary.csv`, `unet/*_per_image_iou.csv` |
| Figures 5–6 | U-Net best and worst three slices | `unet/evaluate.py` | `unet/fig5_validation_best3.png`, `unet/fig6_validation_worst3.png` |
| Section 2.8, Figures 7–10 | morphometry application | [`app/`](app/) | — |

Best/worst figures for the AFC and AFD sets are in `results/` as well.

## Reproduction check

On 26 October 2026 the evaluation scripts were re-run from this repository, in
fresh environments built from [`envs/`](envs/), on an RTX 4090. The re-run
reproduces the manuscript:

| Manuscript item | Re-run result |
| --- | --- |
| Table 1 (SAM 2.1) | all 12 values identical |
| Figures 2–3 and the AFC/AFD SAM figures | byte-identical files |
| Figure 4 (50 published models re-scored) | 45 of 50 rows identical in all five metrics; all values within 0.0001 |
| Table 2 (U-Net, *n* = 1) | 10 of 12 values identical; 2 differ by 0.01 (rounding boundary) |
| Figures 5–6 | same slices; a few pixels differ |

**Table 1: SAM 2.1, per-slice IoU (%)**

| Set | Slices | Max | Median | Mean | Min |
| --- | ---: | --- | --- | --- | --- |
| Validation | 244 | 71.81 | 58.41 | 54.63 | 27.12 |
| AFC | 50 | 66.77 | 55.19 | 52.73 | 10.52 |
| AFD | 50 | 67.98 | 55.69 | 51.99 | 6.88 |

**Table 2: U-Net (*n* = 1), per-slice IoU (%)**

| Set | Slices | Max | Median | Mean | Min |
| --- | ---: | --- | --- | --- | --- |
| Validation | 244 | 96.68 | 93.61 | 91.49 | 61.92 |
| AFC | 50 | 95.06 | 87.22 | 87.50 | 76.65 (re-run 76.66) |
| AFD | 50 | 95.52 | 85.27 (re-run 85.28) | 85.70 | 76.25 |

The two values in brackets are 0.766557 and 0.852755 in the re-run: they sit
on a rounding boundary, and a few pixels of difference in one slice decide the
last digit. Differences of this size are expected from GPU floating-point
non-determinism.

The app's own pipeline (`app/scripts/validate.py`, `legacy_8bit`) gives the
same per-slice scores on the AFC and AFD sets as `unet/evaluate.py`.

## Getting started

Requirements: Linux, an NVIDIA GPU (developed on an RTX 4090 with 24 GB),
Python 3.12 and [Git LFS](https://git-lfs.com) for the model weights.

```bash
git lfs install
git clone https://github.com/qsarlab/nfto-neural-nets.git
cd nfto-neural-nets
(cd data && sha256sum --check --quiet SHA256SUMS && echo "data OK")
```

### U-Net: Table 2, Figures 4–6

```bash
python3.12 -m venv .venv-unet
. .venv-unet/bin/activate
pip install -r envs/unet.lock.txt
source envs/cuda_libs.sh          # lets TensorFlow find the pip-installed CUDA libraries

# Table 2 and Figures 5-6 from the released model (~2 min)
python unet/evaluate.py --out-dir runs/unet

# Figure 4 from the published learning-curve scores
python unet/plot_learning_curve.py --out runs/fig4_learning_curve.png

# Figure 4 from scratch: train and score one model per n = 1..50 (~31 h)
python unet/train_learning_curve.py --out-dir runs/learning_curve
```

The 50 learning-curve models are archived on Zenodo (DOI to be added). With
them, the learning curve can be re-scored without retraining:

```bash
python unet/evaluate_learning_curve.py --models-dir <downloaded models> --out runs/learning_curve.csv
```

### SAM 2.1: Table 1, Figures 2–3

```bash
python3.12 -m venv .venv-sam2
. .venv-sam2/bin/activate
pip install -r envs/sam2.lock.txt
bash sam2_baseline/setup_sam2.sh  # SAM 2 at the pinned commit + 900 MB checkpoint

# Table 1 and Figures 2-3 with the selected configuration (~15 min)
python sam2_baseline/evaluate.py --out-dir runs/sam2

# The 36-configuration grid search behind that selection (~3.3 h)
python sam2_baseline/param_sweep.py --out runs/sam2/param_sweep.csv
```

### App

See [`app/README.md`](app/README.md). In short:

```bash
cd app
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Method details that matter when reading the numbers

- **Split.** The primary stack has 488 annotated slices.
  In slice order, the first 244 form the training pool and the last 244
  (`page244`–`page487`) the validation set. The AFC and AFD test sets (50
  slices each) were used neither for training nor for any selection. The exact
  lists are in [`data/splits/`](data/splits/).
- **Training slices.** For *n* training slices, pool indices
  `round((i + 1) · N / (n + 1))` are used, where N is the size of the training
  pool. All 50 selections are listed in
  [`data/splits/learning_curve_training_slices.csv`](data/splits/learning_curve_training_slices.csv).
- **Training loop.** Adam (lr 0.001), batch 16, 625 steps per epoch, up to 25
  epochs. Every batch draws random augmented copies of the *n* slices.
  EarlyStopping (patience 5) and ModelCheckpoint both monitor the IoU on the
  training batches.
- **Two IoU definitions.** The learning curve (Figure 4, `learning_curve.csv`)
  pools true/false positives over all pixels of the 244 validation slices after
  reflect-padding them to 512 × 512, so the mirrored border is included.
  Tables 1 and 2 compute IoU per slice on the original, unpadded slice and then
  report max/median/mean/min over slices. For *n* = 1 these give 91.75 % and
  91.49 %, respectively.
- **Intensity.** The 16-bit slices are narrowed to 8 bit by `cv2.imread(...,
  cv2.IMREAD_COLOR)`, i.e. a right shift by 8 bits. The app calls this
  conversion `legacy_8bit` and uses it by default.
- **Randomness.** No random seed was set for the published learning-curve run,
  so retraining gives similar but not identical models and scores.
  `train_learning_curve.py --seed` makes new runs repeatable. Evaluating the
  released weights is deterministic up to GPU floating-point effects (see
  above).
- **SAM 2.1.** Hiera-Large checkpoint, bfloat16 autocast,
  `SAM2AutomaticMaskGenerator(points_per_side=64, pred_iou_thresh=0.5,
  stability_score_thresh=0.8, min_mask_region_area=50)`, chosen by the grid
  search on the validation set. Masks of 20–15 000 px are merged into one
  binary mask. SAM 2 is installed without its optional CUDA extension, as in
  the published run. With the extension, SAM 2 runs an extra hole-filling step
  and the masks may differ from the published ones.

## Runtimes (RTX 4090)

| Task | Time |
| --- | --- |
| `unet/evaluate.py`, all three sets with figures | ~2 min |
| `unet/evaluate_learning_curve.py`, 50 models | ~20 min |
| `unet/train_learning_curve.py`, one model | ~38 min |
| `unet/train_learning_curve.py`, *n* = 1–50 | ~31 h |
| `sam2_baseline/evaluate.py`, all three sets with figures | ~15 min |
| `sam2_baseline/param_sweep.py` | ~3.3 h |

## Third-party components

- [SAM 2](https://github.com/facebookresearch/sam2) (Meta, Apache 2.0) is
  downloaded by `sam2_baseline/setup_sam2.sh` at commit `2b90b9f`, not
  redistributed here.
- [segmentation_models](https://github.com/qubvel/segmentation_models) (MIT)
  provides the U-Net and EfficientNet-B0 definitions.

## License

| Part | License |
| --- | --- |
| Scripts: `unet/`, `sam2_baseline/`, `envs/` | [MIT](LICENSE) |
| Data, results and model weights: `data/`, `results/`, `models/`, `app/sample_data/` | [CC BY 4.0](LICENSE-DATA) |
| Battery XCT Particle Analyser: `app/` (except `app/sample_data/`) | [PolyForm Noncommercial 1.0.0](app/LICENSE) |

The scripts, data and model can be used for any purpose, including commercial,
as long as the article is cited. The app may be used and modified for
noncommercial purposes only; for commercial licensing of the app, contact the
authors.

## Citation

If you use the code, data or model, please cite the article (see
[`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button gives
BibTeX and APA).

## Contact

Maciej Gromelski, QSAR Lab Ltd., Gdańsk, Poland: m.gromelski@qsarlab.com
