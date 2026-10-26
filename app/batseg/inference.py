"""Model loading and prediction.

The weights file is a U-Net with an EfficientNet-B0 encoder, originally built
with ``segmentation_models``. Two symbols from that (unmaintained) dependency
chain are baked into the serialised graph:

* ``swish``        -- identical to ``keras.activations.silu`` (x * sigmoid(x));
* ``FixedDropout`` -- a ``Dropout`` subclass that only differs from the stock
  layer in how it derives a dynamic ``noise_shape`` while *training*.

Registering equivalents for those two lets the model load under plain Keras 3,
which drops ``segmentation-models``, ``efficientnet``, ``image-classifiers``
and ``Keras-Applications`` from the install. The substitution is verified to be
numerically equivalent by ``tests/test_inference.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

_MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32)
_STD = np.array(config.IMAGENET_STD, dtype=np.float32)


class ModelLoadError(RuntimeError):
    """Raised when the segmentation weights cannot be located or loaded."""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def register_custom_objects() -> None:
    """Teach Keras about the two ``segmentation_models`` legacy symbols."""
    import keras
    from keras.saving import get_custom_objects

    class FixedDropout(keras.layers.Dropout):
        """Inference-equivalent stand-in for ``efficientnet.model.FixedDropout``."""

        def call(self, inputs, training=False):
            return super().call(inputs, training=training)

    get_custom_objects().update(
        {"swish": keras.activations.silu, "FixedDropout": FixedDropout}
    )


def resolve_model_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the weights path from an argument, ``$BATSEG_MODEL`` or default."""
    candidate = Path(path or os.environ.get("BATSEG_MODEL") or config.DEFAULT_MODEL_PATH)
    if not candidate.is_absolute():
        candidate = (config.PROJECT_ROOT / candidate).resolve()
    return candidate


def load_segmenter(path: str | os.PathLike[str] | None = None):
    """Load the segmentation network. Raises :class:`ModelLoadError` on failure."""
    weights = resolve_model_path(path)
    if not weights.exists():
        raise ModelLoadError(
            f"Model weights not found at '{weights}'.\n\n"
            "This repository stores the 122 MB weights file with Git LFS. If you "
            "cloned without LFS installed, run:\n"
            "    git lfs install && git lfs pull\n"
            "Alternatively set the BATSEG_MODEL environment variable to a local "
            "path holding the .keras file."
        )
    if weights.stat().st_size < 1_000_000:
        raise ModelLoadError(
            f"'{weights}' is only {weights.stat().st_size} bytes -- this is a Git LFS "
            "pointer file, not the real weights. Run 'git lfs install && git lfs pull'."
        )

    register_custom_objects()
    from keras.models import load_model

    try:
        return load_model(str(weights), compile=False)
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the user
        raise ModelLoadError(f"Keras could not deserialise '{weights}': {exc}") from exc


def describe_devices() -> dict[str, object]:
    """Summarise the compute devices TensorFlow will actually use."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # already initialised; growth cannot be changed afterwards
    return {
        "tensorflow": tf.__version__,
        "accelerator": "GPU" if gpus else "CPU",
        "devices": [g.name for g in gpus] or ["/physical_device:CPU:0"],
        "gpu_count": len(gpus),
    }


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def preprocess(rgb: np.ndarray) -> np.ndarray:
    """EfficientNet preprocessing: ImageNet "torch"-mode standardisation.

    Stage 3 of the pipeline. It expects an 8-bit RGB array, so the intensity
    conversion (stage 2, ``imaging.normalise``) has already happened by the
    time this runs -- which is why the choice of conversion mode changes what
    the network sees.
    """
    return ((rgb.astype(np.float32) / 255.0) - _MEAN) / _STD


@dataclass(frozen=True)
class PadBox:
    """Where the original image sits inside the padded canvas."""

    top: int
    left: int
    height: int
    width: int

    def crop(self, array: np.ndarray) -> np.ndarray:
        return array[self.top : self.top + self.height, self.left : self.left + self.width]


def pad_to_valid(
    image: np.ndarray,
    divisor: int = config.SIZE_DIVISOR,
    min_size: int = config.MIN_INPUT_SIZE,
) -> tuple[np.ndarray, PadBox]:
    """Reflect-pad so both sides are >= ``min_size`` and divisible by ``divisor``.

    The U-Net concatenates encoder and decoder feature maps across five
    pooling stages, so a side length that is not a multiple of 32 makes the
    shapes disagree and the forward pass fails. Padding is centred, matching
    the ``albumentations.PadIfNeeded`` default used during training.
    """
    height, width = image.shape[:2]
    target_h = max(min_size, int(np.ceil(height / divisor)) * divisor)
    target_w = max(min_size, int(np.ceil(width / divisor)) * divisor)

    top = (target_h - height) // 2
    bottom = target_h - height - top
    left = (target_w - width) // 2
    right = target_w - width - left

    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REFLECT)
    return padded, PadBox(top, left, height, width)


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def _forward(model, batch: np.ndarray) -> np.ndarray:
    return np.squeeze(model.predict(batch, verbose=0), axis=-1)


def _predict_plane(model, rgb: np.ndarray, tta: bool) -> np.ndarray:
    """Single reflect-padded forward pass over a whole plane, optional TTA.

    The returned map is cropped back to the input's own size, so callers never
    see the mirrored padding. Thresholding and morphometry therefore operate on
    real image content only -- do not move the crop after ``binarise``.
    """
    padded, box = pad_to_valid(rgb)
    tensor = preprocess(padded)[None, ...]
    accumulator = _forward(model, tensor)[0]

    if tta:
        # Horizontal, vertical and 180-degree flips. The network is not
        # rotation-equivariant, so averaging flipped views suppresses
        # orientation-dependent boundary jitter.
        views = [(0,), (1,), (0, 1)]
        stack = [accumulator]
        for axes in views:
            flipped = np.flip(padded, axis=axes)
            prediction = _forward(model, preprocess(flipped)[None, ...])[0]
            stack.append(np.flip(prediction, axis=axes))
        accumulator = np.mean(stack, axis=0)

    return box.crop(accumulator)


def _blend_window(height: int, width: int, taper: int) -> np.ndarray:
    """Separable raised-cosine ramp used to feather overlapping tiles."""
    def ramp(length: int) -> np.ndarray:
        weights = np.ones(length, dtype=np.float32)
        edge = min(taper, length // 2)
        if edge > 0:
            ascent = 0.5 * (1 - np.cos(np.linspace(0, np.pi, edge + 2)[1:-1]))
            weights[:edge] = ascent
            weights[-edge:] = ascent[::-1]
        return weights

    return np.outer(ramp(height), ramp(width)).astype(np.float32)


def predict_probability(
    model,
    rgb: np.ndarray,
    tta: bool = False,
    tile_size: int | None = None,
    overlap: int = 64,
    progress=None,
) -> np.ndarray:
    """Return a float32 probability map the same size as ``rgb``.

    With ``tile_size`` set, the image is processed in overlapping windows and
    feathered back together. This bounds peak memory for large fields of view
    and keeps each patch close to the 512 x 512 statistics the encoder was
    trained on.
    """
    height, width = rgb.shape[:2]

    if tile_size is None or (height <= tile_size and width <= tile_size):
        if progress is not None:
            progress(0.0, "Running inference")
        result = _predict_plane(model, rgb, tta)
        if progress is not None:
            progress(1.0, "Inference complete")
        return result

    tile_size = max(config.MIN_INPUT_SIZE, int(tile_size))
    overlap = int(np.clip(overlap, 0, tile_size // 2 - 1))
    stride = tile_size - overlap

    accumulator = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)

    ys = list(range(0, max(height - overlap, 1), stride))
    xs = list(range(0, max(width - overlap, 1), stride))
    total = len(ys) * len(xs)

    for index, (y, x) in enumerate([(y, x) for y in ys for x in xs]):
        y0, x0 = min(y, max(height - tile_size, 0)), min(x, max(width - tile_size, 0))
        y1, x1 = min(y0 + tile_size, height), min(x0 + tile_size, width)
        patch = rgb[y0:y1, x0:x1]

        prediction = _predict_plane(model, patch, tta)
        window = _blend_window(*prediction.shape[:2], taper=max(overlap // 2, 1))

        accumulator[y0:y1, x0:x1] += prediction * window
        weights[y0:y1, x0:x1] += window

        if progress is not None:
            progress((index + 1) / total, f"Tile {index + 1} of {total}")

    return accumulator / np.maximum(weights, 1e-6)


def binarise(probability: np.ndarray, threshold: float = config.DEFAULT_THRESHOLD) -> np.ndarray:
    """Threshold a probability map into a uint8 {0, 255} mask."""
    return ((probability > threshold).astype(np.uint8) * 255)
