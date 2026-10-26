# Model weights

| File | Size | SHA-256 |
| --- | --- | --- |
| `best_battery_unet_1.keras` | 122 MB | `f39d61ed81398d08f48a5094d3d6426cca2f113572de95f49f508fe6e9209560` |

The U-Net evaluated in manuscript Table 2 and Figures 5–6, and used by the
Battery XCT Particle Analyser in `app/`. It is the *n* = 1 model of the
learning-curve run: U-Net with an EfficientNet-B0 encoder, trained from scratch
on the single slice `page123.png`.

- Input: 512 × 512 RGB, 8-bit intensities (16-bit slices narrowed by `v >> 8`),
  `segmentation_models` EfficientNet-B0 preprocessing. Smaller slices are
  reflect-padded to 512 × 512.
- Output: one-channel sigmoid probability of active material; threshold 0.5.
- Saved with TensorFlow 2.21.0 / Keras 3.14.1 / segmentation_models 1.0.1.

The file is stored with [Git LFS](https://git-lfs.com). Without LFS a clone
contains a ~130-byte pointer in its place; run `git lfs install && git lfs pull`.

## Loading

In the reproduction scripts (`unet/`):

```python
import os
os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models  # registers the custom objects the file needs
from tensorflow.keras.models import load_model
model = load_model("models/best_battery_unet_1.keras", compile=False)
```

The app loads the same file without `segmentation_models` (see
`app/batseg/inference.py`).

## The other 49 learning-curve models

The models for *n* = 2 … 50 (5.7 GB in total) are archived separately on
Zenodo: DOI to be added. They are only needed to re-score Figure 4 without
retraining (`unet/evaluate_learning_curve.py`).

## License

[CC BY 4.0](../LICENSE-DATA), as for the data the models were trained on. Use
for any purpose, citing the article in [`CITATION.cff`](../CITATION.cff).
