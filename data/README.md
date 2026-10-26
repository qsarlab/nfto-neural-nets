# Data

Reconstructed laboratory nano-XCT virtual slices of a sodium iron titanate oxide
(NFTO) cathode, with manually annotated binary reference masks of the
active-material phase. These are the exact files used for every result in the
manuscript.

```
data/
├── primary/            primary stack: training pool + validation set
│   ├── images/         page0.png … page487.png   (488 slices)
│   └── masks/          488 reference masks
├── afc/                held-out test set, after the first charge (4.5 V)
│   ├── images/         slice_0001.png … slice_0491.png   (50 slices, every 10th)
│   └── masks/
├── afd/                held-out test set, after the first discharge (1.6 V)
│   ├── images/         slice_0001.png … slice_0481.png, slice_0488.png   (50 slices)
│   └── masks/
├── splits/             the split and per-n training slices, as plain lists
└── SHA256SUMS          checksums of every image and mask
```

| Set | Slices | Size (W × H) | Role |
| --- | ---: | --- | --- |
| Primary, training pool | 244 | 488 × 512 | slices available for training (`page0`–`page243`) |
| Primary, validation | 244 | 488 × 512 | learning curve, model selection, Table 1/2 "validation set" (`page244`–`page487`) |
| AFC | 50 | 488 × 512 | final held-out test, after the first charge |
| AFD | 50 | 496 × 512 | final held-out test, after the first discharge |

## File formats

- **Images**: 16-bit greyscale PNG, the reconstructed virtual slices. Intensities
  occupy only part of the 16-bit range. All scripts load them with
  `cv2.imread(path, cv2.IMREAD_COLOR)`, which narrows them to 8 bit by a right
  shift (`v >> 8`). This is the conversion the published model was trained and
  evaluated with.
- **Masks**: 8-bit greyscale PNG with the same file name as their image.
  Pixel value > 127 is active material, everything else is background. Three
  primary masks (`page185`, `page198`, `page214`) were saved with an alpha
  channel. They are read with `cv2.IMREAD_GRAYSCALE`, which handles this, and
  are left exactly as used.

## How the split is made

The split is deterministic and computed in code (`unet/common.py`):

1. Primary slices are sorted in natural order (`page0, page1, …, page487`), which
   is their position in the reconstructed volume.
2. Only slices with both an image and a mask are kept: 488 pairs.
3. The first half, 244 slices, is the training pool; the second half, 244
   slices, is the validation set.
4. For a learning-curve run with *n* training slices, slice indices
   `round((i + 1) · N / (n + 1))` for *i* = 0 … *n*−1 are taken from the pool,
   where N is the size of the pool.

`splits/` lists the result of every step, so it can be checked without running
code: `train_pool.txt`, `validation.txt`, `learning_curve_training_slices.csv`
(the training slices for every *n* = 1 … 50), `afc_test.txt` and `afd_test.txt`.
The lists were checked against the training folders of the published run: they
match for all 50 values of *n*.

## Provenance

- Imaging: full-field transmission X-ray microscope nanoXCT-100 (Xradia),
  limited-angle tomography, filtered back-projection in XMReconstructor 9.0.
  See manuscript Section 2.2.
- The primary, AFC and AFD sets come from three separate reconstructed stacks,
  one per electrochemical state, registered in Fiji (Fijiyama).
- Reference masks were delineated manually in GIMP by M. Bednarski and
  M. Gromelski and independently reviewed by F. Stoliński and K. Kutukova
  (manuscript Section 2.4). They were drawn without reference to any model
  prediction.
- All masks were finalised on 15–16 July 2026, before the learning-curve run
  (17–18 July 2026).

## Integrity check

```bash
cd data && sha256sum --check --quiet SHA256SUMS && echo OK
```

## License

[CC BY 4.0](../LICENSE-DATA). Use for any purpose, citing the article in
[`CITATION.cff`](../CITATION.cff).
